"""Warm inference measurements on an idle GPU after python run.py libero85 all."""

import argparse
import gc
import hashlib
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from benchmarks.sim import Pool, reset_msg
from models.pi05.bank import Bank, Router
from models.pi05.data import Task, dump, read
from models.pi05.evaluate import Inference, noise_for
from models.pi05.head import sync
from run import environment, parse


def summary(samples):
    return {
        "median": float(np.median(samples)),
        "p10": float(np.percentile(samples, 10)),
        "p90": float(np.percentile(samples, 90)),
        "n": len(samples),
    }


def timed(op, n=20, warmup=3):
    for i in range(warmup):
        op(i)
    t = sync()
    ms = []
    for i in range(n):
        op(i)
        now = sync()
        ms.append((now - t) * 1000)
        t = now
    return summary(ms)


def digest(d):
    h = hashlib.sha256()
    for k in sorted(d):
        h.update(k.encode())
        h.update(d[k].contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def cpu_storage(bank):
    unique = {}
    for group in [*bank.heads.values(), *bank.masks.values()]:
        for w in group.values():
            assert w.device.type == "cpu" and w.is_pinned()
            mem = w.untyped_storage()
            unique[mem.data_ptr()] = mem.nbytes()
    return sum(unique.values())


@torch.no_grad()
def measure(spec, expected_frame=None):
    if not __debug__:
        raise RuntimeError("Enable validation with Python assertions")
    torch.manual_seed(7)
    torch.set_num_threads(1)
    if read("experiment.json") != spec or len(spec["unseen"]) != 85 or spec["resolution"] != 128:
        raise ValueError("This benchmark requires the original LIBERO-90 run with 85 additions")
    root = Path("checkpoints")
    example = Task(48)
    with Pool(1, res=128, sparse=True) as pool:
        frame = pool.call({0: reset_msg(example.meta, 0, 7) + ("b1",)})[0][0]
    assert frame.shape == (2, 128, 128, 3)
    sample_sha = hashlib.sha256(frame.tobytes()).hexdigest()
    if expected_frame is not None and sample_sha != expected_frame:
        raise ValueError(f"Different initial observation: {sample_sha}")
    bank = Bank(root / "bank")
    router = Router(bank)
    cache = bank.path / "prototypes-shared.safetensors"
    assert bank.sources == spec["pretrain"]
    router.fit_sources(cache=cache)
    obs = torch.from_numpy(frame[None]).cuda()
    words = example.text(bank.lang)
    eps = torch.from_numpy(noise_for(example.suite, 48, 0, 7, 0)[None]).cuda()
    bank.activate(bank.source_keys[0])
    infer = Inference(bank, 1, 10, True)
    y0 = infer(obs, words, eps)
    graph = infer.cache
    slots = {k: t.data_ptr() for k, t in bank.params.items()}
    gc.collect()
    sync()
    before = cpu_storage(bank)
    initial = torch.cuda.memory_allocated()
    private, versions, rows = [], set(), []
    for count in (0, 8, 85):
        while len(private) < count:
            tid = spec["unseen"][len(private)]
            task = Task(tid)
            key = f"auto_new_{tid}"
            folder = root / "head" / "s200" / f"t{tid}" / "d1-n1-b1"
            info = bank.add_file(key, folder)
            assert info["donor"] == bank.owner[key] and info["optimizer_steps"] == 200
            assert info["demo_ids"] == [1] and info["trainable"] == 23074816
            assert info["task"] == tid and info["bank"] == str(bank.path) and not info.get("sampling")
            versions.add(digest({s: bank.heads[key][s] for s in info["train_keys"]}))
            first = task.rows([1], 1)
            rgb, actions = task.batch(first)
            assert len(first) == 1 and task.arrays["steps"][first[0]] == 0
            router.fit(key, bank.vision(rgb), task.text(bank.lang))
            private.append(key)
            del rgb, actions, task
        gc.collect()
        sync()
        mem = torch.cuda.memory_allocated()
        pinned = cpu_storage(bank) - before
        assert pinned == count * 46149632 and len(versions) == count
        assert len(router.keys) == len(bank.heads) == 5 + count
        table = router.table
        features = router.activation(bank.vision(obs), words)
        assert not features.requires_grad

        def dispatch(i):
            key = router.choose(bank.vision(obs), words)[0][0]
            bank.activate(key)
            return key

        def first_chunk(i):
            dispatch(i)
            return infer(obs, words, eps)

        def switch(i):
            bank.activate(router.keys[i % len(router.keys)])

        def alternate(a, b):
            bank.activate(b)
            return timed(lambda i: bank.activate((a, b)[i % 2]), n=40, warmup=4)

        torch.cuda.reset_peak_memory_stats()
        chosen = dispatch(0)
        costs = dict(
            lookup=timed(lambda i, z=features, t=table: (z @ t.T).argmax(-1).item(), n=100, warmup=5),
            full_route=timed(dispatch, n=24, warmup=4),
            first_chunk_with_route=timed(first_chunk, n=24, warmup=4),
            later_chunk=timed(lambda i: infer(obs, words, eps), n=40, warmup=5),
            cyclic=timed(switch, n=len(router.keys) * 2, warmup=len(router.keys)),
        )
        if private:
            a = private[0]
            same = next(k for k in private[1:] if bank.owner[k] == bank.owner[a])
            other = next(k for k in private if bank.owner[k] != bank.owner[a])
            costs.update(same_mask=alternate(a, same), different_mask=alternate(a, other))
        peak = torch.cuda.max_memory_allocated()
        assert {k: t.data_ptr() for k, t in bank.params.items()} == slots
        bank.activate(bank.source_keys[0])
        assert torch.equal(infer(obs, words, eps), y0) and infer.cache is graph
        rows.append(
            dict(
                heads=len(router.keys),
                distinct_private_blocks=len(versions),
                owners=dict(Counter(bank.owner.values())),
                pinned_added_bytes=pinned,
                table_bytes=table.numel() * table.element_size(),
                cuda_added_bytes=mem - initial,
                peak_mib=peak / 2**20,
                chosen=chosen,
                timing_ms=costs,
            )
        )
        print(len(router.keys), pinned, mem - initial, {k: round(v["median"], 3) for k, v in costs.items()})
        del features, table
    for key in reversed(private):
        bank.drop(key)
    router = router.subset(bank.source_keys)
    gc.collect()
    sync()
    assert cpu_storage(bank) == before and torch.equal(infer(obs, words, eps), y0)
    assert graph is infer.cache
    return dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        bank=str(bank.path),
        resolution=int(frame.shape[1]),
        pre_resize=None,
        sample_sha=sample_sha,
        source_pinned_bytes=before,
        baseline_cuda_allocated=initial,
        final_cuda_allocated=torch.cuda.memory_allocated(),
        graph_reused=True,
        restored_source_output=True,
        levels=rows,
        scope="One raw frame pair of task 48, start 0. Batch 1. Synchronized warm timings in milliseconds. Routing at the beginning of each episode. Host memory counts unique pinned slot and mask tensors only. GPU memory is torch allocated. No simulator, disk load, camera transfer or enrollment in timings.",
    )


def main(argv=None):
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--runs", type=Path)
    args.add_argument("--sim-python", type=Path)
    args.add_argument("--expect-frame", help="Require a specific SHA-256 of both initial camera frames")
    opts = args.parse_args(argv)
    params = ["libero85", "plan"]
    if opts.runs:
        params.extend(["--runs", str(opts.runs)])
    if opts.sim_python:
        params.extend(["--sim-python", str(opts.sim_python)])
    a = parse(params)
    config = environment(a)
    os.environ.pop("SIM_BACKEND", None)
    os.environ.update(config)
    os.chdir(a.root)
    dump("results/inference.json", measure(a.spec, opts.expect_frame))


if __name__ == "__main__":
    main()
