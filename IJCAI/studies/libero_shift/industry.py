"""Three-task test-only pilot at the official per-task boundaries, no Industry adaptation."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from benchmarks.sim import Pool, reset_msg
from models.pi05.bank import Bank, Router
from models.pi05.data import Task, dump, read
from models.pi05.evaluate import Inference, read_rows, run_batch
from models.pi05.head import sample_path
from studies.libero_shift.plus import View


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--adapt", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resolution", type=int, choices=(128, 256), default=128)
    parser.add_argument("--expand", type=int, nargs="+", default=[48, 49, 52, 74, 28, 44, 70, 6])
    parser.add_argument("--expand-root", type=Path, default=Path("data"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.replan, args.seed = 5, 7
    assert os.environ["SIM_BACKEND"] == "industry"
    args.out.mkdir(exist_ok=True, parents=True)
    manifest = read("data/industry-test.json")
    assert [r["task"] for r in manifest] == [0, 12, 24]
    assert all(
        r["suite"] == "libero_industry_test"
        and r["robot"] == "Panda"
        and r["starts"] == list(range(10))
        and r["horizon"] == h
        for r, h in zip(manifest, [384, 280, 387])
    )
    assert len(set(args.expand)) == len(args.expand) and 1 <= args.workers <= 10
    assert args.smoke or args.bank and args.adapt
    spec = dict(
        bank=str(args.bank),
        adapt=str(args.adapt),
        seed=args.seed,
        smoke=args.smoke,
        tasks=manifest,
        flow_steps=10,
        replan=args.replan,
        workers=args.workers,
        resolution=args.resolution,
        expand=args.expand,
        expand_root=str(args.expand_root),
        enrollment_suite="libero_90",
        industry_updates=0,
    )
    if not args.smoke:
        torch.manual_seed(args.seed)
        paths = [args.bank / "meta.json"] + [
            sample_path(args.adapt, t, 1, 1, 1) / "adapt.json" for t in args.expand
        ]
        spec["source_sha"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        assert read(paths[0])["sources"] == [46, 50, 51, 78, 81]
    if (args.out / "config.json").exists():
        assert read(args.out / "config.json") == spec
    dump(args.out / "config.json", spec)
    path = args.out / "trials.jsonl"
    trials = read_rows(path)
    done = {(r["task"], r["index"]) for r in trials}
    assert len(done) == len(trials)
    if not args.smoke:
        bank = Bank(args.bank)
        router = Router(bank, "shared")
        router.fit_sources(cache=bank.path / "prototypes-shared.safetensors")
        for t in args.expand:
            key = f"auto_new_{t}"
            cfg = bank.add_file(key, sample_path(args.adapt, t, 1, 1, 1))
            assert cfg["task"] == t and cfg["suite"] == "libero_90" and cfg["optimizer_steps"] == 200
            assert cfg["demo_ids"] == [1] and cfg["depth"] == 1 and cfg["bank"] == str(args.bank)
            clean = Task(t, root=args.expand_root)
            frames, _ = clean.batch(clean.rows([1], 1))
            router.fit(key, bank.vision(frames), clean.text(bank.lang))
        assert list(router.keys) == [str(t) for t in bank.sources] + [f"auto_new_{t}" for t in args.expand]
        infer = Inference(bank, args.workers, 10, True)
    with Pool(args.workers, res=args.resolution, sparse=True) as pool, path.open("a", buffering=1) as stream:
        for meta in manifest:
            tid = meta["task"]
            args.horizon = meta["horizon"]
            ids = [i for i in meta["starts"] if (tid, i) not in done]
            if args.smoke:
                rgb = pool.call({0: reset_msg(meta, 0, args.seed)})[0][0]
                print("init", tid, rgb.shape, round(float(rgb.mean()), 2), flush=True)
                first = pool.call({0: ("step", [[0.0] * 6 + [-1.0]] * 5)})[0]
                assert first[0].shape == rgb.shape and first[1] == 5 and not first[2]
                last = pool.call({0: ("step", [[0.0] * 6 + [-1.0]] * (args.horizon - 5))})[0]
                assert last[1] == args.horizon and pool.tracks[0] is not None
                print("boundary", tid, last[1], last[2], pool.tracks[0], flush=True)
                continue
            if ids:
                finished = [r for r in trials if r["task"] == tid]
                prior = {r["index"]: r for r in finished}
                n = len(finished)
                assert n % args.workers == 0 and set(prior) == set(meta["starts"][:n])
                for start in range(0, n, args.workers):
                    earlier = meta["starts"][start : start + args.workers]
                    obs = pool.call({j: reset_msg(meta, idx, args.seed) for j, idx in enumerate(earlier)})
                    assert all(
                        hashlib.sha256(obs[j][0].tobytes()).hexdigest() == prior[idx]["initial_sha"]
                        for j, idx in enumerate(earlier)
                    )
            for offset in range(0, len(ids), args.workers):
                selected = ids[offset : offset + args.workers]
                try:
                    batch, seconds, _ = run_batch(bank, infer, pool, View(meta), selected, router, None, args)
                    assert len(batch) == len(selected)
                    for r in batch:
                        assert r["steps"] == args.horizon
                        r.update(r.pop("grasp"))
                        r.update(mode="auto_new", batch_s=seconds, batch_len=len(batch))
                        stream.write(json.dumps(r, allow_nan=False) + "\n")
                        trials.append(r)
                    print(
                        "eval",
                        tid,
                        selected,
                        "success",
                        sum(r["success"] for r in batch),
                        round(seconds, 2),
                        flush=True,
                    )
                except Exception as error:
                    with (args.out / "infrastructure.jsonl").open("a") as log:
                        log.write(
                            json.dumps(dict(task=tid, ids=selected, error=repr(error), time=time.time()))
                            + "\n"
                        )
                    raise
    if not args.smoke:
        assert len(trials) == 30 and {(r["task"], r["index"]) for r in trials} == {
            (m["task"], idx) for m in manifest for idx in m["starts"]
        }
        assert all(
            r["steps"] == {0: 384, 12: 280, 24: 387}[r["task"]]
            and r["seed"] == args.seed
            and r["suite"] == "libero_industry_test"
            and r["mode"] == "auto_new"
            and list(r["scores"]) == list(router.keys)
            and all(np.isfinite(v) for v in r["scores"].values())
            and r["head"] == max(r["scores"], key=r["scores"].get)
            and all(0 <= r[k] <= 1 for k in ("pcr_transfer", "pcr_slotting"))
            for r in trials
        )
        result = {}
        for t in (0, 12, 24, None):
            subset = [r for r in trials if t is None or t == r["task"]]
            result["all" if t is None else str(t)] = dict(
                n=len(subset),
                success=sum(r["success"] for r in subset),
                **{k: float(np.mean([r[k] for r in subset])) for k in ("pcr_transfer", "pcr_slotting")},
            )
        dump(args.out / "summary.json", result)
        print(result)
    print("complete")


if __name__ == "__main__":
    main()
