"""Train only on the source cluster, then fork independent SFT branches for merging."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from models.pi05.data import Norm, Task, TrainData, dump, read, uniform_schedule
from models.pi05.meter import Energy, difference
from models.pi05.policy import BF, Action, Language, Vision, flow, velocity_loss


def save(path, action, language, meta, shadow=None):
    path.mkdir(exist_ok=True, parents=True)
    shadow = shadow or {}
    state = {
        "act." + k: shadow.get("act." + k, v).detach().to(device="cpu", dtype=BF, copy=True).contiguous()
        for k, v in action.state_dict().items()
    }
    state.update(
        {
            "lora." + k: shadow.get("lora." + k, v).detach().float().cpu().contiguous()
            for k, v in language.lora.state_dict().items()
        }
    )
    save_file(state, path / "weights.partial")
    (path / "weights.partial").replace(path / "weights.safetensors")
    dump(path / "meta.json", meta)


def restore(path, action, language):
    s = load_file(str(Path(path) / "weights.safetensors"))
    action.load_state_dict({k[4:]: v for k, v in s.items() if k.startswith("act.")})
    language.lora.load_state_dict({k[5:]: v for k, v in s.items() if k.startswith("lora.")})


def init_models(meta, base="checkpoints/base", device="cuda", lora=True):
    lang = Language(base, device)
    if meta["rank"] and lora:
        lang.add_lora(meta["rank"], meta["last"], meta["scale"])
    act = Action(base, device, cross_only=meta["cross_only"])
    return lang, act


def cosine_schedule(step, warmup, steps):
    if step <= warmup:
        return step / max(warmup, 1)
    return 0.25 + 0.75 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup))) / 2


def run(a):
    assert a.batch > 0 and a.steps > 0 and a.frames >= 0
    data_root = Path(getattr(a, "data_root", "data"))
    suite = getattr(a, "suite", "libero_90")
    augment = getattr(a, "augment", False)
    if a.use_cache and (a.frames == 0 or augment or data_root != Path("data")):
        raise ValueError("Vision cache requires the original fixed-frame data and no augmentation")
    micro = getattr(a, "micro", None) or a.batch
    assert 0 < micro <= a.batch and a.batch % micro == 0
    energy = Energy()
    ema = getattr(a, "ema", None)
    if ema is not None:
        assert 0 < ema < 1
        torch.set_num_threads(4)
    assert len(set(a.tasks)) == len(a.tasks)
    random_env = suite in ("metaworld", "panda_gym")
    if random_env:
        from benchmarks.protocol import PANEL, SOURCES, file_sha, require, stats

        require(tuple(a.tasks) == SOURCES[suite], "Only pretrain tasks can update the shared model")
        require(data_root == Path("data") and not a.use_cache, "Use isolated native training data")
    else:
        spec = read(os.environ["VLA_EXPERIMENT"])
        if suite != "libero_90" or suite != spec["suite"] or a.tasks != spec["pretrain"]:
            raise ValueError("Shared training requires the configured pretrain tasks")
    assert a.tasks
    start = time.perf_counter()
    if a.parent:
        par = read(a.parent / "meta.json")
        assert par.get("suite", "libero_90") == suite
        assert not par.get("targets_seen"), "Only a source-only parent may initialize a training branch"
        assert set(a.tasks) <= set(par["sources"])
        a.rank, a.last, a.scale = par["rank"], par["last"], par["scale"]
        a.cross_only = par["cross_only"]
        all_sources = par["sources"]
    else:
        all_sources = a.tasks
    tasks = {tid: Task(tid, suite=suite, root=data_root) for tid in a.tasks}
    for task in tasks.values():
        assert task.meta.get("split") == "pretrain", "Shared training requires a pretrain task"
        if a.frames == 0:
            assert task.meta["frames_per_demo"] == 0 and len(task.ids) == len(task.arrays["actions"])
    if random_env:
        panel_sha = file_sha(PANEL)
        require(
            all(t.meta["plan_sha"] == panel_sha and t.meta["setup_only"] == a.smoke for t in tasks.values()),
            "Do not mix test and production inputs",
        )
        if a.parent:
            require(par["panel_sha"] == panel_sha, "Mismatched source split")
        norm = Norm(**par["norm"]) if a.parent else Norm(*stats(tasks, suite))
    else:
        norm = Norm(**par["norm"]) if a.parent else Norm.from_sources(tasks.values())
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    meta = dict(
        sources=all_sources,
        rank=a.rank,
        last=a.last,
        scale=a.scale,
        cross_only=a.cross_only,
        batch=a.batch,
        micro=micro,
        frames=a.frames,
        lr=a.lr,
        lora_lr=a.lora_lr,
        warmup=a.warmup,
        total=a.steps,
        seed=a.seed,
        per_task=a.branches,
        norm=norm.json(),
        base=str(a.base),
        parent=str(a.parent) if a.parent else None,
        gpu=torch.cuda.get_device_name(),
        loss_dims=a.loss_dims,
        cached=a.use_cache,
        optimizer="AdamW(fused)",
        torch_version=str(torch.__version__),
        ema_decay=ema,
        weights="raw",
    )
    if augment or data_root != Path("data"):
        meta.update(augment=augment, data_root=str(data_root))
    if suite != "libero_90":
        meta["suite"] = suite
    if random_env:
        meta["panel_sha"] = panel_sha
        meta["source_data_sha"] = {str(t): file_sha(task.path / "meta.json") for t, task in tasks.items()}
        if a.parent:
            require(par["source_data_sha"] == meta["source_data_sha"], "Training dataset changed")
    print("config", json.dumps(meta))
    lang, act = init_models(meta, a.base)
    if augment:
        from models.pi05.augment import AugmentedVision

        vision = AugmentedVision(a.base, a.seed + 1211)
    else:
        vision = None if a.use_cache else Vision(a.base)
    print("loaded", round(time.perf_counter() - start, 1))
    candidates = act.select(18, train_all=True)
    dataset = {t: TrainData(ts, lang, norm, a.frames or None, a.use_cache) for t, ts in tasks.items()}
    for group in [[x] for x in a.tasks] if a.branches else [a.tasks]:
        tag = f"t{group[0]}" if a.branches else "shared"
        out = a.out / tag
        if (out / f"s{a.steps}" / "meta.json").exists():
            stored = read(out / f"s{a.steps}" / "meta.json")
            assert all(stored[k] == v for k, v in meta.items()), "Refusing to overwrite an unrelated run"
            print("already done", tag)
            continue
        if a.parent:
            restore(a.parent, act, lang)
        if augment:
            vision.generator.manual_seed(a.seed + 1211)
        torch.manual_seed(a.seed)
        rng = np.random.default_rng(a.seed)
        schedule = uniform_schedule(group, a.steps, a.seed)
        optim_groups = [{"params": list(candidates.values()), "lr": a.lr}]
        if a.rank:
            optim_groups.append({"params": list(lang.lora.parameters()), "lr": a.lora_lr})
        opt = torch.optim.AdamW(optim_groups, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0001, fused=True)
        params = [p for g in opt.param_groups for p in g["params"]]
        tracked = {"act." + k: p for k, p in candidates.items()}
        tracked.update({"lora." + k: p for k, p in lang.lora.named_parameters()})
        shadow = {}
        if ema is not None:
            shadow = {
                k: p.detach().to(a.ema_device, copy=True, dtype=torch.float32) for k, p in tracked.items()
            }
            print("EMA", ema, a.ema_device, len(shadow), "FP32 buffers")
        print(
            "train",
            tag,
            "params",
            sum(p.numel() for p in params),
            "lora",
            sum(p.numel() for p in lang.lora.parameters()),
        )
        resume_every = getattr(a, "resume_every", 0)
        resume_step = 0
        stats = []
        previous_s = 0.0
        previous_j = 0.0
        if resume_every:
            from models.pi05.recovery import restore as restore_training
            from models.pi05.recovery import save as save_training

            assert resume_every > 0 and not a.smoke and not a.branches and not a.parent
            resume_path = out / "training_state.pt"
            state = dict(
                meta=meta,
                tracked=tracked,
                shadow=shadow,
                tasks=group,
                optimizer=opt,
                rng=rng,
                augment_gen=vision.generator if augment else None,
            )
            if resume_path.exists():
                resume_step, stats = restore_training(resume_path, **state)
                assert 0 < resume_step < a.steps
                previous_s = stats[-1]["train_s"]
                previous_j = stats[-1]["gpu_j"]
                print("restored optimizer, FP32 parameters, EMA and random states", tag, resume_step)
        accum = []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        train_start = stamp = time.perf_counter()
        start_j = energy.read()
        save_s = 0
        for step, task_id in enumerate(schedule[resume_step:], resume_step + 1):
            dat = dataset[int(task_id)]
            opt.zero_grad(set_to_none=True)
            index = rng.integers(len(dat.rows), size=a.batch)
            vis, text, actions = dat.get(index, vision)
            xt, t, u = flow(actions)
            losses = []
            for j in range(0, a.batch, micro):
                sl = slice(j, j + micro)
                p = lang(vis[sl], text)
                v = act(p, xt[sl], t[sl])
                loss = velocity_loss(v, u[sl], a.loss_dims)
                l7 = velocity_loss(v.detach(), u[sl], 7)
                (loss * (micro / a.batch)).backward()
                losses.append(torch.stack([loss.detach(), l7]))
                del p, loss, l7, v
            grad = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
            mult = cosine_schedule(step, a.warmup, a.steps)
            for g, lr in zip(opt.param_groups, (a.lr, a.lora_lr)):
                g["lr"] = lr * mult
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    if a.ema_device == "cuda":
                        torch._foreach_lerp_(list(shadow.values()), list(tracked.values()), 1 - ema)
                    else:
                        for k, p in tracked.items():
                            shadow[k].lerp_(p.detach().cpu(), 1 - ema)
            accum.append(torch.cat([torch.stack(losses).mean(0), grad.view(1)]))
            del xt, t, u, vis, grad, losses
            checkpoint = resume_every and step % resume_every == 0 and step < a.steps
            if step <= 3 or step % a.log_every == 0 or step == a.steps or step in a.save_at or checkpoint:
                scores = torch.stack(accum).mean(0).tolist()
                if not all(math.isfinite(x) for x in scores):
                    raise FloatingPointError((tag, step, scores))
                elapsed = time.perf_counter() - stamp
                rec = dict(
                    step=step,
                    task=int(task_id),
                    loss=round(scores[0], 6),
                    loss7=round(scores[1], 6),
                    grad=round(scores[2], 4),
                    ms=round(1000 * elapsed / len(accum), 2),
                    fps=round(len(accum) * a.batch / elapsed, 2),
                    mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                    reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1),
                    train_s=round(previous_s + time.perf_counter() - train_start - save_s, 2),
                    gpu_j=difference(start_j, energy.read()),
                )
                if resume_step:
                    rec["resumed_from"] = resume_step
                    rec["gpu_j"] = (
                        None
                        if previous_j is None or rec["gpu_j"] is None
                        else round(previous_j + rec["gpu_j"], 4)
                    )
                print(tag, json.dumps(rec), flush=True)
                stats.append(rec)
                accum.clear()
                if step in a.save_at or step == a.steps:
                    if not a.smoke:
                        before = time.perf_counter()
                        save(
                            out / f"s{step}",
                            act,
                            lang,
                            {
                                **meta,
                                "tasks": group,
                                "step": step,
                                "history": stats,
                                "elapsed_s": round(time.perf_counter() - start, 2),
                            },
                        )
                        if ema is not None:
                            save(
                                out / f"ema{step}",
                                act,
                                lang,
                                {
                                    **meta,
                                    "tasks": group,
                                    "step": step,
                                    "history": stats,
                                    "weights": "ema",
                                    "elapsed_s": round(time.perf_counter() - start, 2),
                                },
                                shadow,
                            )
                        save_s += time.perf_counter() - before
                        print("saved", tag, step, round(time.perf_counter() - before, 1))
                if checkpoint:
                    before = time.perf_counter()
                    save_training(resume_path, step=step, history=stats, **state)
                    save_s += time.perf_counter() - before
                    print("saved training state", tag, step, round(time.perf_counter() - before, 1))
                stamp = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        del opt
    print("complete", round(time.perf_counter() - start, 2), "s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", type=int, nargs="+", required=True)
    p.add_argument("--suite", choices=["libero_90", "metaworld", "panda_gym"], default="libero_90")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path, default=Path("checkpoints/base"))
    p.add_argument("--parent", type=Path)
    p.add_argument("--branches", action="store_true")
    p.add_argument("--cross-only", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-cache", action="store_true")
    p.add_argument("--augment", action="store_true")
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--micro", type=int)
    p.add_argument("--ema", type=float)
    p.add_argument("--ema-device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--last", type=int, default=6)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument(
        "--resume-every", type=int, default=0, help="Save and resume full state of a single source pretrain"
    )
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lora-lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--loss-dims", type=int, default=32, choices=[7, 32])
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-at", type=int, nargs="*", default=[])
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.branches and not args.parent:
        p.error("--branches requires --parent")
    run(args)
