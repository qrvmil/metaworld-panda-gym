import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.pi05.bank import Bank, Router, bytes_used, page
from models.pi05.data import Task
from models.pi05.finetune import PrefixCache, slot_meta, support_schedule
from models.pi05.head import reproducible_backward, route_support, sample_path, save_update, sync
from models.pi05.meter import Energy, difference
from models.pi05.policy import BF, Action, LoRA, N, attend, flow, linear, rms, velocity_loss


def need(ok, what):
    if not ok:
        raise ValueError(what)


RANK = 16
SCALE = 1.0
MATRICES = ("q", "o", "up", "down", "att", "mlp")
LORA_PARAMS = 458752
VERSION = "private-lora-r16-v1"


class FactorAction(nn.Module):
    """Reuse the original policy and the first 17 blocks. Only the six used
    linear maps in the head receive a parallel low-rank branch."""

    forward = Action.forward
    sample = Action.sample
    tail = Action.tail

    def __init__(self, base):
        super().__init__()
        need(base.cross_only and len(base.blocks) == N, "This control requires cross-only pi0.5")
        self.base = base
        self.private = nn.ModuleDict({k: LoRA(getattr(base.blocks[-1], k), RANK, SCALE) for k in MATRICES})
        need(sum(p.numel() for p in self.private.parameters()) == LORA_PARAMS, "Unexpected factor count")

    def factors(self):
        return {"private." + k: p for k, p in self.private.named_parameters()}

    def start(self, xt, t):
        return self.base.start(xt, t)

    def norm(self, x, cond):
        return self.base.norm(x, cond)

    def project(self, x):
        return self.base.project(x)

    def project_at(self, x, key, bias=None):
        w = getattr(self.base.blocks[-1], key)
        return linear(x, w, bias) + self.private[key](x)

    def modulation(self, x, cond, name):
        bias = getattr(self.base.blocks[-1], name + "_b")
        scale, shift, gate = self.project_at(cond, name, bias).unsqueeze(1).chunk(3, -1)
        return (rms(x) * (1 + scale.float()) + shift).to(x.dtype), gate

    def advance(self, x, cond, kv, cs, i):
        if i != N - 1:
            return self.base.advance(x, cond, kv, cs, i)
        z, gate = self.modulation(x, cond, "att")
        out = attend(self.project_at(z, "q"), kv[0], kv[1], cs)
        x = x + gate * self.project_at(out, "o")
        z, gate = self.modulation(x, cond, "mlp")
        a, b = self.project_at(z, "up").chunk(2, -1)
        return x + gate * self.project_at(F.gelu(a, approximate="tanh") * b, "down")


def array_hash(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def fit_lora(bank, task, route, a):
    donor = str(route["donor"])
    dest = sample_path(a.out / f"s{a.steps}", task.id, 1, 1, 1)
    need(not (dest / "adapt.json").exists(), "Already fitted adapter")
    demos, rows, schedule = support_schedule(task, 1, 1, a.steps, a.batch, a.seed)
    base = slot_meta(task, donor, 1, 1, 1)
    base.update(
        bank=str(a.bank),
        lr=a.lr,
        seed=a.seed,
        batch=a.batch,
        demo_ids=demos,
        frames=len(rows),
        rows_sha=array_hash(rows),
        data_root=str(a.data_root),
        mode="frozen_prefix",
        cache_requested=a.cache,
        requested_steps=a.steps,
        optimizer="AdamW(fused)",
        betas=[0.9, 0.95],
        weight_decay=0.0001,
        clip=1.0,
        warmup=a.warmup,
        loss_dims=32,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        rank=RANK,
        scale=SCALE,
        matrices=list(MATRICES),
        version=VERSION,
        init_seed=a.seed,
    )
    need(a.save_at == [a.steps] and a.backward == "cut", "Wrong training schedule")
    torch.manual_seed(a.seed)
    energy = Energy()
    meter = energy.read()
    bank.activate(donor)
    begin = sync()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    action = FactorAction(bank.act)
    params = action.factors()
    need(all(p.dtype == torch.float32 and p.requires_grad for p in params.values()), "Wrong precision")
    optimizer = torch.optim.AdamW(
        list(params.values()), lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0001, fused=True
    )
    cache_start = sync()
    cache = PrefixCache(bank, task, schedule, a.cache, a.batch)
    actions = bank.norm.scale(torch.from_numpy(task.arrays["chunks"][schedule]).cuda())
    gen = torch.Generator(device="cuda").manual_seed(a.seed + 1)
    start = sync()
    base.update(
        trainable=LORA_PARAMS,
        backward_params=LORA_PARAMS,
        train_keys=list(params),
        optimizer_init_ms=1000 * (cache_start - begin),
        prefix_cache_ms=1000 * (start - cache_start),
        cache=cache.mode,
        cache_bytes=cache.bytes,
        gpu=torch.cuda.get_device_name(),
    )
    history, measurements = [], []
    for i in range(a.steps):
        step = i + 1
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            p = cache.get(i)
            xt, t, target = flow(actions[i], gen)
        inp = bank.act.detach_before(p, xt, t, 1)
        del p, xt, t
        if i == 0:
            need(
                not inp.x.requires_grad
                and not inp.cond.requires_grad
                and all(not k.requires_grad and not v.requires_grad for k, v in inp.prefix.kv),
                "Gradient through the frozen prefix",
            )
        pred = action.tail(inp)
        del inp
        loss = velocity_loss(pred, target, 32)
        loss.backward()
        if i == 0 or step == a.steps:
            need(
                all(v.grad is not None for v in params.values())
                and all(
                    not p.requires_grad and p.grad is None
                    for m in (bank.act, bank.lang, bank.vision)
                    for p in m.parameters()
                ),
                "Unexpected gradient path",
            )
        norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, foreach=True)
        if step <= a.warmup:
            optimizer.param_groups[0]["lr"] = a.lr * step / a.warmup
        optimizer.step()
        measurements.append(torch.stack([loss.detach(), velocity_loss(pred.detach(), target, 7), norm]))
        del pred, loss, target
        if step % 50 == 0 or step == a.steps:
            stats = torch.stack(measurements).mean(0).tolist()
            measurements.clear()
            need(all(math.isfinite(x) for x in stats), "Nonfinite LoRA loss or gradient")
            history.append(dict(step=step, mse=stats[0], mse7=stats[1], grad=stats[2]))
            now = sync()
            print(
                "step lora",
                task.id,
                step,
                "loss7",
                round(stats[1], 5),
                "ms/step",
                round(1000 * (now - start) / step, 2),
            )
    peak = torch.cuda.max_memory_allocated()
    joules = difference(meter, energy.read())
    update = {k: p.detach().to(device="cpu", dtype=BF, copy=True) for k, p in params.items()}
    exported = sync()
    base.update(
        optimizer_steps=a.steps,
        examples=a.steps * a.batch,
        unique_frames=len(np.unique(schedule)),
        schedule_sha=array_hash(schedule),
        total_ms=1000 * (now - begin),
        train_ms=1000 * (now - start),
        export_ms=1000 * (exported - now),
        peak_mib=peak / 2**20,
        increment_mib=(peak - resident) / 2**20,
        gpu_j_including_previous_saves=joules,
        update_bytes=bytes_used(update),
        history=history,
    )
    save_update(dest, base, update, route)
    del action, cache, optimizer, actions, params
    sync()


@torch.no_grad()
def fit_slots(bank):
    """Use one persistent set of factor buffers, including a zero slot for source routes."""
    need(bank.resident is None and set(bank.heads) == set(bank.source_keys), "Install before activation")
    bank.act = FactorAction(bank.act)
    bank.act.private.requires_grad_(False).to(dtype=BF)
    factors = bank.act.factors()
    for p in factors.values():
        p.zero_()
    need(not set(factors) & set(bank.params), "Adapter key collision")
    bank.params.update(factors)
    blank = page({k: torch.zeros_like(p, device="cpu") for k, p in factors.items()}, bank.pin)
    for name in bank.source_keys:
        bank.heads[name] = {**bank.heads[name], **blank}


def main():
    parser = argparse.ArgumentParser(description="Adapt rank-16 factors in the action head.")
    parser.add_argument("--tasks", type=int, nargs="+", required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=828)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--cache", choices=["auto", "cpu", "gpu", "stream"], default="auto")
    cfg = parser.parse_args()
    cfg.save_at = [cfg.steps]
    cfg.backward = "cut"
    reproducible_backward()
    bank = Bank(cfg.bank)
    need(cfg.suite == bank.meta.get("suite", "libero_90"), "Mismatched bank")
    router = Router(bank, "shared")
    router.fit_sources(cache=cfg.bank / "prototypes-shared.safetensors")
    for tid in cfg.tasks:
        task = Task(tid, cfg.suite, root=cfg.data_root)
        need(task.train == [1] and task.meta["split"] == "unseen" and tid not in bank.sources, "Unseen only")
        route = route_support(bank, router, task, 1)
        fit_lora(bank, task, route, cfg)


if __name__ == "__main__":
    main()
