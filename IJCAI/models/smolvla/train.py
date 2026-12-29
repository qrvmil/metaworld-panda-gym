"""Source-only training for the independent SmolVLA transfer test.

Only the original five tasks may reach this trainer. The frozen vision network
runs online on training augmentations. All optimizer storage is FP32.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

from models.smolvla.data import SOURCES, SmolTask, need, read, sha
from models.smolvla.policy import (
    FROZEN,
    LANG,
    MODULES,
    PROTOCOL,
    ROOT,
    backbone,
    prefix,
    texts,
    velocity,
    vision,
    visual_inputs,
)

OUT = Path("checkpoints/smol-transfer")
DATA = Path("data/smol")
PARENT = OUT / "parent9600"
BATCH = 8
SEED = 42
RANK = 16


def publish(path, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    save_file({k: v.detach().cpu().contiguous() for k, v in state.items()}, str(temp))
    temp.replace(path)
    return sha(path)


class LowRank(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(
            torch.empty(RANK, base.in_features, device=base.weight.device, dtype=torch.float32)
        )
        self.b = nn.Parameter(
            torch.zeros(base.out_features, RANK, device=base.weight.device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b)


def lora_targets():
    for index in range(10, 16):
        for name in MODULES:
            if index == 15 and name not in ("k_proj", "v_proj"):
                continue
            yield f"{LANG}{index}.self_attn.{name}"


def install(flow):
    flow.requires_grad_(False)
    for name, p in flow.named_parameters():
        if not name.startswith(FROZEN):
            p.data = p.data.float()
            p.requires_grad_(True)
    for path in lora_targets():
        parent, child = path.rsplit(".", 1)
        obj = flow.get_submodule(parent)
        module = getattr(obj, child)
        need(isinstance(module, nn.Linear), "LoRA target is not an unwrapped linear layer")
        setattr(obj, child, LowRank(module))
    trainable = {k: p for k, p in flow.named_parameters() if p.requires_grad}
    need(
        len([k for k in trainable if k.startswith(LANG)]) == 44
        and all(p.dtype == torch.float32 for p in trainable.values()),
        "LoRA or FP32 master parameters missing",
    )
    need(
        all(not k.startswith(FROZEN) or k.endswith((".a", ".b")) for k in trainable), "Unexpected VLM update"
    )
    return trainable


def schedule(ids, steps, seed=SEED):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(ids) for _ in range(math.ceil(steps / len(ids)))])[:steps]


def selected(task, branch):
    need(task.task in SOURCES and set(task.meta["train"]) == set(range(40)), "Training source leakage")
    if not branch:
        return np.arange(len(task), dtype=np.int64)
    parts = []
    for demo in task.meta["train"]:
        ix = np.flatnonzero(task.ids == demo)
        if ix.size > 64:
            ix = ix[np.linspace(0, ix.size - 1, 64).round().astype(int)]
        parts.append(ix)
    return np.concatenate(parts)


def lr_scale(step, warmup, steps):
    if step <= warmup:
        return step / max(warmup, 1)
    return 0.25 + 0.75 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup))) / 2


@torch.no_grad()
def feature_batch(flow, images, gen=None):
    if gen is None:
        return vision(flow, images)
    front, wrist = visual_inputs(images)
    b = len(front)

    def jitter(shape, span):
        return (torch.rand(shape, device=images.device, generator=gen) * 2 - 1) * span

    angles = jitter((b,), math.pi / 36)
    offset = jitter((b, 2), 0.05)
    cs, sn = angles.cos() * 0.95, angles.sin() * 0.95
    theta = torch.stack([cs, -sn, offset[:, 0], sn, cs, offset[:, 1]], dim=1).view(-1, 2, 3)
    grid = F.affine_grid(theta, front.shape, align_corners=False)
    front = F.grid_sample(front, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    x = (torch.stack([front, wrist], dim=1).flatten(0, 1) + 1) * 0.5
    shape = (2 * b, 1, 1, 1)
    x = x * (1 + jitter(shape, 0.3))
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * (1 + jitter(shape, 0.4)) + mean
    gray = x[:, 0:1] * 0.299 + x[:, 1:2] * 0.587 + x[:, 2:3] * 0.114
    x = (x - gray) * (1 + jitter(shape, 0.5)) + gray
    x = x.clamp_(0, 1).mul_(2).sub_(1)
    return torch.stack([flow.vlm_with_expert.embed_image(x[j::2]) for j in (0, 1)], dim=1)


def flow_batch(flow, batch):
    actions = F.pad(batch["actions"], (0, 25))
    t = flow.sample_time(len(actions), actions.device)
    noise = flow.sample_noise(actions.shape, actions.device)
    weight = t[:, None, None]
    return (weight * noise + (1.0 - weight) * actions, t, noise - actions)


def errors(pred, target, valid):
    loss = (pred.float() - target).square() * valid[..., None]
    return loss.mean(), loss.detach()[..., :7].mean()


def saved_weights(path):
    meta = read(path / "meta.json")
    need(
        meta["protocol"] == PROTOCOL and meta["sha256"] == sha(path / "trainable.safetensors"),
        f"Checkpoint contract mismatch {path}",
    )
    return load_file(str(path / "trainable.safetensors"))


def restore(weights, parameters):
    need(set(weights) == set(parameters), "Training checkpoint keys differ")
    with torch.no_grad():
        for k, tensor in weights.items():
            need(
                tensor.shape == parameters[k].shape and tensor.dtype == torch.float32, "Shape or dtype change"
            )
            parameters[k].copy_(tensor)


def checkpoint_resume(path, trainable, opt, rng, gen, spec, step, history):
    tmp = path.with_suffix(".partial")
    torch.save(
        dict(
            spec=spec,
            step=step,
            history=history,
            weights=trainable,
            optimizer=opt.state_dict(),
            numpy=rng.bit_generator.state,
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(),
            augmentation=gen.get_state(),
        ),
        tmp,
    )
    tmp.replace(path)


def train(flow, trainable, ids, path, steps, micro, branch, smoke=False):
    need(micro in (1, 2, 4, 8) and ids and set(ids) <= set(SOURCES), "Invalid source training plan")
    need((len(ids) == 1 if branch else tuple(ids) == SOURCES), "All five tasks required for the parent")
    stats = read(DATA / "source_stats.json")
    need(stats["sources"] == list(SOURCES), "Invalid normalization")
    warmup = min(25 if branch else 480, steps)
    lr = (2e-5, 1e-4) if branch else (5e-5, 2e-4)
    spec = dict(
        protocol=PROTOCOL,
        source_only=list(SOURCES),
        tasks=list(ids),
        batch=BATCH,
        micro=micro,
        augment=not branch,
        frames_per_demo=64 if branch else 0,
        seed=SEED,
        steps=steps,
        lora_rank=RANK,
        lora_layers=6,
        lora_scale=1.0,
        warmup=warmup,
        lr=list(lr),
        smoke=smoke,
        weights="raw",
        stat_sha=sha(DATA / "source_stats.json"),
        hf_sha=sha(ROOT / "weights.json"),
        parent=read(PARENT / "meta.json")["sha256"] if branch else None,
        optimizer="AdamW(fused)",
        betas=[0.9, 0.95],
        weight_decay=1e-4,
        clip=1.0,
        dtype="fp32 masters, bf16 autocast",
    )
    if (path / "meta.json").exists():
        m = read(path / "meta.json")
        need(
            all(m[k] == v for k, v in spec.items()) and m["sha256"] == sha(path / "trainable.safetensors"),
            "Refusing to overwrite an existing run",
        )
        print("verified completed", path)
        return
    path.mkdir(parents=True, exist_ok=True)
    if branch:
        restore(saved_weights(PARENT), trainable)
    tasks = {tid: SmolTask(DATA / f"libero_90-{tid}") for tid in ids}
    need(
        all(task.meta["archive_sha256"] == stats["archives"][str(t)] for t, task in tasks.items()),
        "Source archive not covered by training statistics",
    )
    indices = {tid: selected(task, branch) for tid, task in tasks.items()}
    text = {t: texts(flow, [task.prompt] * micro) for t, task in tasks.items()}
    groups = [
        dict(params=[p for k, p in trainable.items() if k.startswith(LANG) == flag], lr=rate)
        for flag, rate in zip((False, True), lr)
    ]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0001, fused=True)
    params = list(trainable.values())
    torch.manual_seed(SEED)
    gen = torch.Generator(device="cuda").manual_seed(SEED + 1211)
    rng = np.random.default_rng(SEED)
    todo = schedule(ids, steps)
    start = 0
    history = []
    resume = path / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        need(state["spec"] == spec and 0 < state["step"] < steps, "Invalid optimizer recovery")
        restore(state["weights"], trainable)
        opt.load_state_dict(state["optimizer"])
        gen.set_state(state["augmentation"])
        rng.bit_generator.state = state["numpy"]
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        start, history = state["step"], state["history"]
        del state
        print("restored", path, start)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    measured = []
    previous = history[-1]["elapsed_s"] if history else 0.0
    t0 = time.perf_counter()
    print("train", path, steps, "micro", micro, "params", sum(p.numel() for p in params), flush=True)
    for i, tid in enumerate(todo[start:], start + 1):
        pool = indices[tid]
        rows = pool[rng.integers(len(pool), size=BATCH)]
        opt.zero_grad(set_to_none=True)
        batch = tasks[tid].batch(rows, device="cuda", stats=stats)
        noisy, t, target = flow_batch(flow, batch)
        losses = []
        for j in range(0, BATCH, micro):
            sl = slice(j, j + micro)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vis = feature_batch(flow, batch["images"][sl], gen if not branch else None)
                cache = prefix(flow, vis, text[tid], batch["state"][sl])
                pred = velocity(flow, cache, noisy[sl], t[sl])
                loss, mse7 = errors(pred, target[sl], batch["mask"][sl])
            (loss * (micro / BATCH)).backward()
            losses.append(torch.stack([loss.detach(), mse7]))
            del cache, pred, loss, vis
        if i == start + 1:
            missing = [name for name, p in trainable.items() if p.grad is None]
            need(not missing, f"Unreachable trainable parameters {missing}")
            need(
                all(p.grad is None for p in flow.parameters() if not p.requires_grad),
                "Gradient escaped source set",
            )
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
        scale = lr_scale(i, warmup, steps)
        for group, rate in zip(opt.param_groups, lr):
            group["lr"] = rate * scale
        opt.step()
        measured.append(torch.cat([torch.stack(losses).mean(dim=0), grad.view(1)]))
        if i <= start + 3 or i % 100 == 0 or i == steps:
            scores = torch.stack(measured).mean(0).tolist()
            need(all(math.isfinite(x) for x in scores), "Nonfinite training result")
            measured.clear()
            row = dict(
                step=i,
                loss=scores[0],
                mse7=scores[1],
                grad_norm=scores[2],
                peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
                reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 2),
                elapsed_s=round(previous + time.perf_counter() - t0, 3),
            )
            history.append(row)
            print(
                path.name,
                i,
                "loss7",
                round(scores[1], 5),
                "peak",
                row["peak_mib"],
                "reserved",
                row["reserved_mib"],
                "elapsed",
                row["elapsed_s"],
                flush=True,
            )
            publish(path / "progress.json", dict(spec, history=history))
        if i % 1200 == 0 and i < steps and not branch and not smoke:
            checkpoint_resume(resume, trainable, opt, rng, gen, spec, i, history)
    wsha = save_state(path / "trainable.safetensors", trainable)
    publish(
        path / "meta.json",
        dict(
            spec,
            history=history,
            sha256=wsha,
            trainable=sum(p.numel() for p in params),
            gpu=torch.cuda.get_device_name(),
            torch_version=torch.__version__,
        ),
    )
    print("verified", path, wsha)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["smoke", "parent", "branches"])
    parser.add_argument("--micro", type=int, default=8, choices=(1, 2, 4, 8))
    parser.add_argument("--fraction", type=float, default=0.39)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.fraction)
    torch.manual_seed(SEED)
    flow = backbone(device="cuda")
    trainable = install(flow)
    if args.phase == "branches":
        for task in SOURCES:
            train(flow, trainable, [task], OUT / f"branch{task}", 500, args.micro, True)
    elif args.phase == "smoke":
        train(
            flow,
            trainable,
            SOURCES,
            OUT / ("test-source-m" + str(args.micro)),
            8,
            args.micro,
            False,
            smoke=True,
        )
    else:
        train(flow, trainable, SOURCES, PARENT, 9600, args.micro, False)


if __name__ == "__main__":
    main()
