"""Closed-loop paired rollouts with fixed per-start noise, a frozen episode route and restarts."""

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from benchmarks.sim import Pool, reset_msg
from models.pi05.bank import Router
from models.pi05.components import MODES as COMPONENT_MODES
from models.pi05.components import ComponentBank
from models.pi05.data import Norm, Task, dump, read
from models.pi05.head import sample_path
from models.pi05.parent_control import ParentControl, load_bank
from models.pi05.policy import Action, Language, N, Vision
from models.pi05.train import init_models, restore
from report import libero_starts, validate_resume


class Single:
    def __init__(self, path):
        self.path = Path(path)
        if (self.path / "eval_only.json").exists():
            spec = read(self.path / "eval_only.json")
            origin = read(self.path / "export.json")
            assert spec["checkpoint"] == "pi05_libero" and "pi05_libero/params" in origin["source"]["base"]
            assert origin["parameters"] == 3353433872
            self.meta = spec
            self.norm = Norm(**spec["norm"])
            self.lang = Language(self.path)
            self.vision = Vision(self.path)
            self.act = Action(self.path, cross_only=False)
            self.sources = []
            return
        self.meta = read(self.path / "meta.json")
        self.norm = Norm(**self.meta["norm"])
        self.lang, self.act = init_models(self.meta)
        self.vision = Vision("checkpoints/base")
        if self.meta.get("full_sft"):
            from baselines.full_checkpoint import restore_full

            restore_full(self.path, self.vision, self.lang, self.act)
        else:
            restore(self.path, self.act, self.lang)
        self.sources = self.meta["sources"]

    def activate(self, key):
        assert key == "single"


class Branches(Single):
    """Unmerged specialists, evaluated only on their own tasks."""

    def __init__(self, path, step, task):
        self.root = Path(path)
        self.step = step
        super().__init__(self.root / f"t{task}" / f"s{step}")
        assert self.meta["tasks"] == [task]
        self.resident = str(task)

    def activate(self, key):
        assert int(key) in self.sources
        if self.resident == key:
            return
        path = self.root / f"t{key}" / f"s{self.step}"
        m = read(path / "meta.json")
        assert m["norm"] == self.meta["norm"] and m["tasks"] == [int(key)]
        restore(path, self.act, self.lang)
        self.resident = key


class PreResize(torch.nn.Module):
    """Optional diagnostic on the same simulator images, before the usual 224 resize."""

    def __init__(self, vision, side):
        super().__init__()
        self.vision = vision
        self.side = side

    @torch.no_grad()
    def forward(self, rgb):
        if rgb.shape[-3:-1] != (self.side, self.side):
            batch, views = rgb.shape[:2]
            flat = rgb.flatten(0, 1).permute(0, 3, 1, 2).float()
            flat = torch.nn.functional.interpolate(
                flat, (self.side, self.side), mode="bilinear", antialias=True, align_corners=False
            )
            rgb = (
                flat.round()
                .clamp_(0, 255)
                .byte()
                .permute(0, 2, 3, 1)
                .reshape(batch, views, self.side, self.side, 3)
            )
        return self.vision(rgb)


class Inference:
    def __init__(self, model, batch, steps, graph=True):
        self.model = model
        self.batch = batch
        self.steps = steps
        self.graph = graph
        self.cache = None
        self.graph_shape = None
        self.stream = torch.cuda.Stream()

    def eager(self, rgb, text, noise):
        v = self.model.vision(rgb)
        p = self.model.lang(v, text)
        return self.model.norm.unscale(self.model.act.sample(p, noise, self.steps))

    @torch.no_grad()
    def __call__(self, rgb, text, noise):
        if not self.graph:
            return self.eager(rgb, text, noise)
        shape = tuple(rgb.shape[1:]), tuple(text.shape)
        if shape != self.graph_shape:
            self.cache = None
            self.rgb = rgb[:1].expand(self.batch, -1, -1, -1, -1).clone()
            self.text = text.clone()
            self.noise = noise[:1].expand(self.batch, -1, -1).clone()
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                for _ in range(2):
                    self.eager(self.rgb, self.text, self.noise)
            self.stream.synchronize()
            self.cache = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.cache, stream=self.stream):
                self.out = self.eager(self.rgb, self.text, self.noise)
            self.graph_shape = shape
        n = len(rgb)
        self.rgb[:n].copy_(rgb)
        self.text.copy_(text)
        self.noise[:n].copy_(noise)
        self.cache.replay()
        return self.out[:n].clone()


def read_rows(path):
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def noise_for(suite, tid, idx, seed, step):
    salt = 100000000 if suite == "libero_10" else 0
    return np.random.default_rng(salt + seed + tid * 1_000_000 + idx * 1000 + step).standard_normal(
        (10, 32), dtype=np.float32
    )


def reset_batch(pool, task, ids, cfg):
    suffix = (cfg.current_mode,) if getattr(cfg, "pair_modes", False) else ()
    return pool.call({i: reset_msg(task.meta, idx, cfg.seed) + suffix for i, idx in enumerate(ids)})


def resume_paired(pool, task, state_ids, remaining, cfg, rows):
    """Replay only the completed reset prefix after an interrupted mode."""
    completed = len(state_ids) - len(remaining)
    assert completed % cfg.workers == 0 and state_ids[completed:] == remaining
    expected = {
        r["index"]: r["initial_sha"] for r in rows if r["task"] == task.id and r["mode"] == cfg.current_mode
    }
    for j in range(0, completed, cfg.workers):
        batch = state_ids[j : j + cfg.workers]
        obs = reset_batch(pool, task, batch, cfg)
        assert all(
            hashlib.sha256(obs[i][0].tobytes()).hexdigest() == expected[idx] for i, idx in enumerate(batch)
        )


@torch.no_grad()
def run_batch(model, infer, pool, task, ids, router, key, cfg):
    t0 = time.perf_counter()
    res = reset_batch(pool, task, ids, cfg)
    text = task.text(model.lang)
    obs = np.stack([r[0] for r in res.values()])
    init = [hashlib.sha256(im.tobytes()).hexdigest() for im in obs]
    if getattr(cfg, "save_initial", False):
        prefix = cfg.out / "initial"
        prefix.mkdir(exist_ok=True, parents=True)
        for i, idx in enumerate(ids):
            name = prefix / f"t{task.id}-s{idx}.npy"
            if not name.exists():
                np.save(name, obs[i])
    trace_ids = set(task.meta["starts"][: getattr(cfg, "capture", 0)])
    traces = {i: [] for i, idx in enumerate(ids) if idx in trace_ids}
    if router is not None:
        v = model.vision(torch.from_numpy(obs).cuda())
        keys, scores = router.choose(v, text)
        raw_scores = scores.float().cpu().numpy()
    else:
        keys = [key] * len(ids)
        raw_scores = None
    records = []
    hashes = [hashlib.sha256() for _ in ids]
    replans = 0
    while res:
        actions = {}
        partitions = defaultdict(list)
        for i in res:
            partitions[keys[i]].append(i)
            if i in traces:
                traces[i].append(res[i][0])
        for head, indices in partitions.items():
            model.activate(head)
            rgb = torch.from_numpy(np.stack([res[i][0] for i in indices])).cuda()
            eps = torch.from_numpy(
                np.stack([noise_for(task.suite, task.id, ids[i], cfg.seed, res[i][1]) for i in indices])
            ).cuda()
            out = infer(rgb, text, eps).float().cpu().numpy()
            if not np.isfinite(out).all():
                raise FloatingPointError((head, ids))
            for i, plan in zip(indices, out):
                chunk = plan[: min(cfg.replan, cfg.horizon - res[i][1])]
                hashes[i].update(chunk.tobytes())
                actions[i] = ("step", chunk.tolist())
        res = pool.call(actions)
        replans += 1
        for i, (rgb, steps, success) in list(res.items()):
            if success or steps >= cfg.horizon:
                records.append(
                    dict(
                        suite=task.suite,
                        task=task.id,
                        index=int(ids[i]),
                        seed=cfg.seed,
                        initial_sha=init[i],
                        action_sha=hashes[i].hexdigest(),
                        success=bool(success),
                        steps=steps,
                        head=keys[i],
                        grasp=pool.tracks.get(i),
                        scores=None if raw_scores is None else dict(zip(router.keys, raw_scores[i].tolist())),
                    )
                )
                if i in getattr(pool, "motion", {}):
                    records[-1]["motion"] = pool.motion[i]
                del res[i]
    elapsed = time.perf_counter() - t0
    for i, frames in traces.items():
        target = cfg.out / "frames" / cfg.current_mode
        target.mkdir(exist_ok=True, parents=True)
        np.save(target / f"t{task.id}-s{ids[i]}.npy", np.stack(frames))
    return records, elapsed, replans


def share_donor(model, a):
    """Alias a source slot in this evaluation process. No checkpoint is changed."""
    assert a.modes == ["auto_new"] and a.method == "shared" and a.share_donor in a.expand
    assert a.suite == "libero_90" and a.first == 1
    key = f"auto_new_{a.share_donor}"
    owner = model.owner[key]
    assert owner in model.source_keys and model.owner[owner] == owner
    src, dst = model.heads[owner], model.heads[key]
    assert src.keys() == dst.keys()
    changed = {k for k in src if src[k] is not dst[k]}
    assert changed and all(k.startswith("blocks.17.") for k in changed)
    assert sum(dst[k].numel() for k in changed) == 23074816
    model.heads[owner] = dst
    model.resident = None
    print("in-memory sharing control", owner, key, len(changed))


def load_variants(model, a):
    requested = set(a.modes)
    if a.branches:
        assert requested == {"unmerged"}
        return {}
    if a.single:
        assert requested == {"single"}
        return {}
    if isinstance(model, ParentControl):
        assert requested <= {"copy", "s200", "b1"}
        return {}
    if "fixed" in requested:
        assert set(a.tasks) <= set(model.sources)
    routers = {}
    if any(k.startswith("auto") for k in requested):
        if getattr(a, "lora", False):
            from baselines.lora import fit_slots

            fit_slots(model)
        router = Router(model, a.method)
        router.fit_sources(cache=Path(a.bank) / f"prototypes-{a.method}.safetensors")
        routers["auto_old"] = router
        if getattr(a, "base_head", None):
            assert a.method == "shared" and not getattr(a, "lora", False)
            model.install_base_head(a.base_head)
            assert "shared" not in router.keys
        for mode, tag in (("auto_new", "b1"), ("auto_copy", "copy")):
            if mode not in requested:
                continue
            r = router.subset(router.keys)
            for tid in a.expand:
                task = Task(tid, getattr(a, "expand_suite", a.suite), root=getattr(a, "expand_root", "data"))
                key = mode + "_" + str(tid)
                depth = getattr(a, "depth", 1)
                folder = sample_path(a.adapt, tid, a.first, 1, depth if tag == "b1" else "copy")
                meta = model.add_file(key, folder)
                assert meta["task"] == tid and meta["suite"] == task.suite
                rgb, _ = task.batch(task.rows([a.first], 1))
                r.fit(key, model.vision(rgb), task.text(model.lang))
            if getattr(a, "base_head", None):
                assert set(r.keys) == set(model.source_keys) | {f"{mode}_{i}" for i in a.expand}
                assert all(model.owner[f"{mode}_{i}"] is None for i in a.expand)
            routers[mode] = r
    return routers


def trial_variant(model, routers, task, mode, a):
    if mode == "unmerged":
        return None, str(task.id)
    if mode == "single":
        return None, "single"
    if mode == "fixed" or mode in COMPONENT_MODES:
        return None, str(task.id)
    if mode.startswith("auto"):
        return routers[mode], None
    if mode.startswith("donor"):
        return None, str(int(mode.removeprefix("donor")))
    key = f"{task.id}_{mode}"
    location = a.adapt
    if mode == "copy":
        depth, n = "copy", 1
    elif mode.startswith("layer"):
        number = int(mode.removeprefix("layer"))
        assert 1 <= number <= N
        depth, n = N - number + 1, 1
    elif mode.startswith("s") and mode[1:].isdigit():
        depth, n = 1, 1
        location = location / mode
    elif mode.startswith("n"):
        depth, n = 1, int(mode[1:])
    elif mode.startswith("b"):
        depth, n = int(mode[1:]), 1
    else:
        raise ValueError(mode)
    path = sample_path(location, task.id, a.first, n, depth)
    meta = model.add_file(key, path)
    assert meta["task"] == task.id and meta["n"] == n and meta["suite"] == a.suite
    if mode.startswith("layer"):
        assert meta["isolated_block"] == number and meta["optimizer_steps"] == 200
    else:
        assert meta.get("isolated_block") is None
    if mode.startswith("s"):
        assert meta["optimizer_steps"] == int(mode[1:])
    return None, key


def run(a, variant_loader=load_variants, *, pool_factory=Pool):
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    random_env = a.suite in ("metaworld", "panda_gym")
    x_transfer = a.suite == "libero_x" and os.environ.get("SIM_BACKEND") == "libero_x"
    assert random_env or x_transfer or a.suite == "libero_90"
    if x_transfer:
        assert a.resolution == 256 and a.horizon == 1200 and a.pair_modes
    if random_env:
        from benchmarks.protocol import PANEL, PLAN, RESOLUTION, SEED, file_sha, require

        a.task_root = getattr(a, "task_root", Path("data"))
        config["task_root"] = str(a.task_root)
        require(
            os.environ.get("SIM_BACKEND") == a.suite
            and a.resolution == RESOLUTION
            and a.first == 1
            and getattr(a, "pair_modes", False)
            and a.seed == SEED
            and a.flow_steps == PLAN["flow_steps"]
            and a.replan == PLAN["replan"]
            and a.task_root == Path("data"),
            "Wrong simulator settings",
        )
        config["panel_sha"] = file_sha(PANEL)
        config["horizon_by_task"] = {
            str(t): read(a.task_root / f"{a.suite}-{t}" / "meta.json")["horizon"] for t in a.tasks
        }
        config.pop("horizon")
    if getattr(a, "pair_modes", False):
        assert random_env or x_transfer or (a.suite == "libero_90" and not os.environ.get("SIM_BACKEND"))
    config["wrist"] = os.environ.get("VLA_WRIST") == "1"
    if os.environ.get("VLA_POSE_ALL") == "1":
        config["pose_all"] = True
    assert a.offset >= 0 and a.trials > 0 and 1 <= a.replan <= 10 and a.flow_steps > 0
    assert a.single or a.bank or a.branches
    torch.manual_seed(a.seed)
    a.out.mkdir(exist_ok=True, parents=True)
    spec = a.out / "config.json"
    if spec.exists():
        assert read(spec) == config, "Evaluation config changed. Use a separate output directory."
    else:
        dump(spec, config)
    path = a.out / "trials.jsonl"
    rows = read_rows(path)
    if a.suite == "libero_90":
        starts = {t: libero_starts(getattr(a, "task_root", "data"), t, a.offset, a.trials) for t in a.tasks}
        done = validate_resume(rows, a.tasks, a.modes, starts, a.suite, a.seed)
    else:
        done = {(r["task"], r["mode"], r["index"]) for r in rows}
        assert len(done) == len(rows)
    start = time.perf_counter()
    expected = a.trials * len(a.tasks) * len(a.modes)
    if expected == len(done) and (a.out / "summary.json").exists():
        print("already complete", expected)
        return
    pool = pool_factory(a.workers, a.resolution, sparse=not a.dense)
    try:
        if a.branches:
            model = Branches(a.branches, a.branch_step, a.tasks[0])
        elif set(a.modes) & set(COMPONENT_MODES):
            assert a.bank and len(a.modes) == 1
            model = ComponentBank(a.bank, a.modes[0])
            assert set(a.tasks) <= set(model.sources)
        else:
            model = Single(a.single) if a.single else load_bank(a.bank)
        if hasattr(a, "pre_resize"):
            assert a.pre_resize < a.resolution
            model.vision = PreResize(model.vision, a.pre_resize)
        infer = Inference(model, a.workers, a.flow_steps, a.graph)
        routers = variant_loader(model, a)
        if hasattr(a, "share_donor"):
            share_donor(model, a)
        pool.ready()
        print("loaded", round(time.perf_counter() - start, 2), "s", torch.cuda.get_device_name())
        with path.open("a", buffering=1) as f:
            for tid in a.tasks:
                task = Task(tid, a.suite, root=getattr(a, "task_root", "data"))
                if random_env:
                    a.horizon = config["horizon_by_task"][str(tid)]
                state_ids = task.meta["starts"][a.offset : a.offset + a.trials]
                assert len(state_ids) == a.trials
                for mode in a.modes:
                    a.current_mode = mode
                    remaining = [i for i in state_ids if (tid, mode, i) not in done]
                    if not remaining:
                        continue
                    if getattr(a, "pair_modes", False) and len(remaining) != len(state_ids):
                        resume_paired(pool, task, state_ids, remaining, a, rows)
                    router, key = trial_variant(model, routers, task, mode, a)
                    for begin in range(0, len(remaining), a.workers):
                        ids = remaining[begin : begin + a.workers]
                        r, sec, plans = run_batch(model, infer, pool, task, ids, router, key, a)
                        assert len(r) == len(ids)
                        for record in r:
                            record.update(mode=mode, batch_s=sec, batch_len=len(r), batch_plans=plans)
                            f.write(json.dumps(record, allow_nan=False) + "\n")
                            rows.append(record)
                        total = [x for x in rows if x["task"] == tid and x["mode"] == mode]
                        print(
                            "result",
                            tid,
                            mode,
                            sum(x["success"] for x in total),
                            "/",
                            len(total),
                            "batch_s",
                            round(sec, 2),
                            "progress",
                            len(rows),
                            "/",
                            expected,
                            "elapsed",
                            round(time.perf_counter() - start, 1),
                        )
                    if key is not None and a.bank and key not in model.source_keys:
                        model.drop(key)
    finally:
        pool.close()
    assert len(rows) == expected
    summary = {}
    for task in a.tasks:
        for mode in a.modes:
            subset = [r for r in rows if r["mode"] == mode and r["task"] == task]
            assert len(subset) == a.trials
            summary[f"{task}-{mode}"] = dict(
                success=sum(r["success"] for r in subset),
                n=len(subset),
                mean_steps=float(np.mean([r["steps"] for r in subset])),
                total_s=sum(r["batch_s"] / r["batch_len"] for r in subset),
            )
    groups = defaultdict(set)
    for r in rows:
        groups[(r["task"], r["index"])].add(r["initial_sha"])
    assert all(len(v) == 1 for v in groups.values()), "Mismatched paired starts"
    dump(
        a.out / "summary.json",
        dict(
            cells=summary,
            runtime_s=time.perf_counter() - start,
            gpu=torch.cuda.get_device_name(),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )
    print("complete", len(rows), round(time.perf_counter() - start, 2))


def camera_resolution(suite, explicit):
    """Match the two raw 128px LIBERO-90 support cameras on new CLI runs."""
    if explicit is not None:
        return explicit
    return 128 if suite == "libero_90" else 256


def parse(argv=None):
    p = argparse.ArgumentParser()
    inp = p.add_mutually_exclusive_group(required=True)
    inp.add_argument("--single", type=Path)
    inp.add_argument("--bank", type=Path)
    inp.add_argument("--branches", type=Path)
    p.add_argument("--branch-step", type=int, default=500)
    p.add_argument("--adapt", type=Path)
    p.add_argument("--depth", type=int, choices=[1, 3, 6], default=1)
    p.add_argument("--lora", action="store_true")
    p.add_argument("--base-head", type=Path, default=argparse.SUPPRESS)
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--suite", default="libero_90")
    p.add_argument("--tasks", type=int, nargs="+", required=True)
    p.add_argument("--expand", type=int, nargs="+", default=[48, 49, 52])
    p.add_argument("--expand-suite", default=argparse.SUPPRESS)
    p.add_argument("--task-root", type=Path, default=argparse.SUPPRESS)
    p.add_argument(
        "--pair-modes",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Recreate LIBERO environments at mode boundaries for paired fixture placements.",
    )
    p.add_argument("--expand-root", type=Path, default=argparse.SUPPRESS)
    p.add_argument(
        "--share-donor",
        type=int,
        default=argparse.SUPPRESS,
        help="Give one donor route the same adapted weights as one new route in memory.",
    )
    p.add_argument("--modes", nargs="+", required=True)
    p.add_argument("--method", default="shared", choices=("shared", "head", "svd"))
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument("--flow-steps", type=int, default=10)
    p.add_argument("--replan", type=int, default=5)
    p.add_argument(
        "--resolution",
        type=int,
        default=None,
        help="LIBERO-90 defaults to demo-native 128. For historical controls pass 256 explicitly.",
    )
    p.add_argument("--pre-resize", type=int, choices=[128], default=argparse.SUPPRESS)
    p.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dense", action="store_true")
    p.add_argument("--save-initial", action="store_true")
    p.add_argument(
        "--capture", type=int, default=0, help="Record both cameras every replan for the first N starts."
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    args.resolution = camera_resolution(args.suite, args.resolution)
    if hasattr(args, "pre_resize") and args.resolution <= args.pre_resize:
        p.error("The pre-resize control requires an explicit --resolution 256")
    return args


if __name__ == "__main__":
    run(parse())
