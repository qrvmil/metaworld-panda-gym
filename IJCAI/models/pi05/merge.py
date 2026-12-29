"""Merge effective LoRA updates relative to a single parent, and split the action heads."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from models.pi05.data import dump, read
from models.pi05.policy import BF, N


def head_key(k):
    return k.startswith((f"blocks.{N - 1}.", "other.final", "other.action_out_proj"))


def pack_mask(x):
    assert x.numel() % 8 == 0
    return torch.from_numpy(np.packbits(x.numpy().reshape(-1), bitorder="little"))


def effective(state, key, scale):
    return (state["lora." + key + ".b"].float() @ state["lora." + key + ".a"].float()) * scale


def atomic_save(path, state):
    tmp = path.with_suffix(".partial")
    save_file({k: t.contiguous() for k, t in state.items()}, tmp)
    tmp.replace(path)


def merge(root, parent, step, dest, threshold=0.6):
    start = time.perf_counter()
    torch.set_num_threads(4)
    meta = read(parent / "meta.json")
    ids = meta["sources"]
    dest.mkdir(exist_ok=True, parents=True)
    branches = {}
    masks = {i: {} for i in ids}
    private = {i: {} for i in ids}
    for task in ids:
        path = root / f"t{task}" / f"s{step}"
        run = read(path / "meta.json")
        assert run["tasks"] == [task] and run["step"] == step
        assert Path(run["parent"]).resolve() == parent.resolve()
        assert all(
            run[k] == meta[k] for k in ("sources", "rank", "last", "scale", "cross_only", "norm", "base")
        )
        branches[task] = load_file(str(path / "weights.safetensors"))
    base = load_file(str(parent / "weights.safetensors"))
    shared = {}
    counts = {i: 0 for i in ids}
    total = 0
    motion = {i: {} for i in ids}
    for k in base:
        if k.startswith("act."):
            name = k[4:]
            ws = [branches[i][k] for i in ids]
            if head_key(name):
                for i, w in zip(ids, ws):
                    private[i][name] = w
            avg = torch.zeros_like(ws[0], dtype=torch.float32)
            for w in ws:
                avg.add_(w)
            avg /= len(ws)
            shared[name] = avg.to(BF)
            for i, w in zip(ids, ws):
                group = name.rsplit(".", 1)[0]
                motion[i][group] = motion[i].get(group, 0.0) + float((w.float() - avg).square().sum())
    atomic_save(dest / "shared.safetensors", shared)
    del shared
    for i, head in private.items():
        atomic_save(dest / f"head_{i}.safetensors", head)
    factors = {k[5:-2] for k in base if k.startswith("lora.") and k.endswith(".a")}
    vlm = {}
    for key in sorted(factors):
        d0 = effective(base, key, meta["scale"])
        ds = [effective(branches[i], key, meta["scale"]) - d0 for i in ids]
        total_delta = torch.stack(ds).sum(0)
        vlm[key + ".center"] = d0.to(BF)
        vlm[key + ".sum"] = total_delta.to(BF)
        total += d0.numel()
        for i, di in zip(ids, ds):
            keep = di.abs() > threshold * (total_delta - di).abs()
            counts[i] += int(keep.sum())
            masks[i][key] = pack_mask(keep)
    if factors:
        atomic_save(dest / "vlm.safetensors", vlm)
        for i, m in masks.items():
            atomic_save(dest / f"mask_{i}.safetensors", m)
    values = {
        **meta,
        "parent": str(parent),
        "branch_root": str(root),
        "branch_steps": step,
        "mask_threshold": threshold,
        "mask_bits": total,
        "density": {i: n / max(total, 1) for i, n in counts.items()},
        "method": "TA + TALL relative to shared; mean expert 0..16; private 17, final AdaRMS and output projection",
        "between_branch_squared_l2": motion,
        "merge_s": round(time.perf_counter() - start, 3),
    }
    dump(dest / "meta.json", values)
    print("merged", ids, "mask bits", total, "density", values["density"], "time", values["merge_s"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=0.6)
    a = p.parse_args()
    merge(a.root, a.parent, a.step, a.dest, a.threshold)
