"""Full-model AdamW controls for the five-source pi0.5 policy.

Start each new task from the previous policy, with fresh moments and one demo.
With --reset-task, load the original shared policy for just one target and exit.
All weights on the image/text-to-action path receive gradients. The forward
path and quantized inter-task checkpoint precision match Single inference.
"""

import argparse
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from baselines.full_checkpoint import restore_full, save_full, sha256
from models.pi05.data import Norm, Task, dump, prompt_ids, read
from models.pi05.finetune import support_schedule
from models.pi05.head import reproducible_backward, sync
from models.pi05.meter import Energy, difference
from models.pi05.policy import BF, N, Vision, flow, velocity_loss
from models.pi05.train import init_models, restore


class TrainVision(nn.Module):
    """The original inference vision buffers become FP32 master parameters."""

    def __init__(self, encoder):
        super().__init__()
        self.storage = {k: v.dtype for k, v in encoder.named_buffers()}
        self.params = nn.ParameterDict(
            {
                k: nn.Parameter(
                    v.detach().float().clone() if v.dtype == torch.float32 else v.detach().float()
                )
                for k, v in encoder.named_buffers()
            }
        )

    def forward(self, rgb):
        data = {}
        for k, w in self.params.items():
            value = w.to(self.storage[k])
            data[k] = value.unbind(0) if value.shape[0] == 27 else value
        return Vision._features(SimpleNamespace(**data), rgb)


def language_active(name):
    if not name.startswith(f"blocks.{N - 1}."):
        return True
    return name.rsplit(".", 1)[-1] in ("att", "kv")


def prepare(vision, language, action):
    encoder = TrainVision(vision)
    device = next(language.parameters()).device
    embedding = language.embedding
    del language.embedding
    language.register_parameter("embedding", nn.Parameter(embedding.to(device=device, dtype=torch.float32)))
    groups = {
        "vision": list(encoder.parameters()),
        "language": [],
        "embedding": [],
        "lora": [],
        "action": list(action.select(N, train_all=True).values()),
    }
    excluded = []
    for name, p in language.named_parameters():
        if language_active(name):
            p.data = p.data.float()
            p.requires_grad_(True)
            family = (
                "lora" if name.startswith("lora.") else "embedding" if name == "embedding" else "language"
            )
            groups[family].append(p)
        else:
            assert not p.requires_grad
            excluded.append("language." + name)
    for name, p in action.named_parameters():
        if not p.requires_grad:
            assert action.cross_only and name.endswith(".kv")
            excluded.append("action." + name)
    all_params = [p for values in groups.values() for p in values]
    assert len({id(p) for p in all_params}) == len(all_params)
    assert all(p.dtype == torch.float32 and p.requires_grad for p in all_params)
    assert all(groups.values()) and len(excluded) == 5 + N * int(action.cross_only)
    return encoder, groups, excluded


def train_text(language, ids):
    table = torch.nn.functional.embedding(ids, language.embedding)
    return (table.to(BF) * math.sqrt(2048)).unsqueeze(0)


@torch.no_grad()
def inference_tensors(vision, language, action):
    """Yield names, master parameters and exact storage dtypes of Single."""
    for k, p in vision.params.items():
        yield "vision." + k, p, vision.storage[k]
    for k, p in language.named_parameters():
        yield "language." + k, p, torch.float32 if k.startswith("lora.") else BF
    for k, p in action.named_parameters():
        yield "action." + k, p, BF


@torch.no_grad()
def quantize(vision, language, action):
    for _, value, dtype in inference_tensors(vision, language, action):
        if value.dtype != dtype:
            value.copy_(value.to(dtype))


@torch.no_grad()
def pack(vision, language, action):
    states = {"vision": {}, "language": {}, "action": {}}
    for key, value, dtype in inference_tensors(vision, language, action):
        side, name = key.split(".", 1)
        states[side][name] = value.detach().to(dtype=dtype)
    return states


@torch.no_grad()
def witness(vision, language, action, ids):
    return {
        "vision": vision.params["head"].to(BF).clone(),
        "language": language.blocks[0].kv.to(BF).clone(),
        "embedding": language.embedding[ids.unique()].to(BF).clone(),
        "lora": torch.cat([x.b.detach().reshape(-1) for x in language.lora.values()]),
        "action": action.blocks[-1].q.to(BF).clone(),
    }


def gradient_audit(groups):
    out = {}
    for family_name, values in groups.items():
        if any(p.grad is None for p in values):
            raise RuntimeError(f"No gradient in {family_name}")
        norm = torch.linalg.vector_norm(
            torch.stack([x.float() for x in torch._foreach_norm([p.grad for p in values])])
        ).item()
        if not math.isfinite(norm) or norm <= 0.0:
            raise FloatingPointError((family_name, norm))
        out[family_name] = norm
    return out


@torch.no_grad()
def probe(vision, lang, act, sample, ids, train=False):
    rgb, xt, t = sample
    text = train_text(lang, ids) if train else lang.text(ids.cpu())
    return act(lang(vision(rgb), text), xt, t).float().cpu()


def probe_sample(task, norm):
    rgb, y = task.batch([0])
    generator = torch.Generator(device="cuda").manual_seed(938)
    xt, t, _ = flow(norm.scale(y), generator)
    ids = torch.tensor(prompt_ids(task.prompt), dtype=torch.long, device="cuda")
    return (rgb, xt, t), ids


@torch.no_grad()
def verify_reload(folder, sample, token_ids, expected):
    meta = read(folder / "meta.json")
    lang, act = init_models(meta, base=meta["base"])
    vision = Vision(meta["base"])
    restore_full(folder, vision, lang, act)
    result = probe(vision, lang, act, sample, token_ids)
    torch.testing.assert_close(result, expected, rtol=0.0, atol=0.0)
    return hashlib.sha256(result.numpy().tobytes()).hexdigest()


def train_one(args, task, norm, vision, lang, act, groups, meter):
    demos, rows, schedule = support_schedule(task, 1, 1, args.steps, args.batch, args.seed)
    assert demos == [1] and task.train == [1] and task.rgb.shape[1:] == (2, 128, 128, 3)
    assert np.array_equal(rows, np.arange(len(task.ids))) and len(np.unique(task.ids)) == 1
    ids = torch.tensor(prompt_ids(task.prompt), dtype=torch.long, device="cuda")
    before = witness(vision, lang, act, ids)
    rates = {
        k: (args.action_lr if k == "action" else args.lora_lr if k == "lora" else args.vlm_lr) for k in groups
    }
    selected = [p for values in groups.values() for p in values]
    gen = torch.Generator(device="cuda").manual_seed(args.seed + 1)
    torch.cuda.reset_peak_memory_stats()
    initial_j = meter.read()
    begin = sync()
    obs = torch.from_numpy(np.array(task.rgb)).cuda()
    actions = norm.scale(torch.from_numpy(task.arrays["chunks"][schedule]).cuda())
    draws = torch.from_numpy(schedule).cuda()
    opt = torch.optim.AdamW(
        [{"params": values, "lr": rates[k], "family": k} for k, values in groups.items()],
        betas=(0.9, 0.95),
        eps=1.0e-8,
        weight_decay=0.0001,
        fused=True,
    )
    records, checks, losses = [], [], []
    for i in range(args.steps):
        step = i + 1
        opt.zero_grad(set_to_none=True)
        xt, t, target = flow(actions[i], gen)
        rgb = torch.index_select(obs, 0, draws[i])
        for offset in range(0, args.batch, args.micro):
            sl = slice(offset, offset + args.micro)
            prefix = lang(vision(rgb[sl]), train_text(lang, ids))
            pred = act(prefix, xt[sl], t[sl])
            loss = velocity_loss(pred, target[sl])
            (loss * (args.micro / args.batch)).backward()
            losses.append(velocity_loss(pred.detach(), target[sl], 7))
            del pred, loss, prefix
        if step in (1, args.steps):
            checks.append(dict(step=step, gradients=gradient_audit(groups)))
        grad = torch.nn.utils.clip_grad_norm_(selected, 1.0, foreach=True)
        for group in opt.param_groups:
            group["lr"] = rates[group["family"]] * min(step / args.warmup, 1.0)
        opt.step()
        if step in (1, 5, args.steps) or step % 25 == 0:
            mse = torch.stack(losses).mean().item()
            losses.clear()
            if not math.isfinite(mse) or not math.isfinite(grad.item()):
                raise FloatingPointError((task.id, step, mse))
            records.append(
                dict(
                    step=step,
                    mse7=mse,
                    grad_norm=grad.item(),
                    train_s=sync() - begin,
                    peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                    reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                    gpu_j=difference(initial_j, meter.read()),
                )
            )
            print("full", task.id, records[-1], flush=True)
    opt.zero_grad(set_to_none=True)
    del opt
    quantize(vision, lang, act)
    after = witness(vision, lang, act, ids)
    changed = {k: int((after[k] != v).sum()) for k, v in before.items()}
    if not args.smoke and min(changed.values()) == 0:
        raise RuntimeError(f"No stored update on an active probe in {changed}")
    print("changed probe entries", task.id, changed, flush=True)
    return dict(
        task=task.id,
        demo_ids=demos,
        frames=len(rows),
        examples=schedule.size,
        schedule_sha=hashlib.sha256(schedule.tobytes()).hexdigest(),
        images_sha=sha256(task.path / "images.npy"),
        arrays_sha=sha256(task.path / "arrays.npz"),
        history=records,
        checks=checks,
        changed_probe_entries=changed,
    )


def run(args):
    reproducible_backward()
    torch.manual_seed(args.seed)
    meta = read(args.parent / "meta.json")
    assert meta["sources"] == meta["tasks"]
    assert meta.get("suite", "libero_90") == "libero_90"
    if not args.tasks or len(set(args.tasks)) != len(args.tasks) or set(meta["sources"]) & set(args.tasks):
        raise ValueError("Full SFT requires distinct held-out tasks")
    for tid in args.tasks:
        m = read(args.data_root / f"libero_90-{tid}" / "meta.json")
        if m["split"] != "unseen" or m["train"] != [1]:
            raise ValueError("Expected one demonstration per target")
    assert meta["cross_only"] and not meta["per_task"] and not meta.get("targets_seen")
    assert args.batch % args.micro == 0 and args.steps > 0 and args.warmup > 0
    assert args.steps >= args.warmup or args.smoke
    reset = getattr(args, "reset_task", False)
    if reset and len(args.tasks) != 1:
        raise ValueError("An independent SFT run must start from the parent for each task")
    if not args.smoke:
        assert args.steps == 200 and args.batch == 8 and args.seed == 828 and args.warmup == 10
    if args.out.resolve() == args.parent.resolve() or (args.out / "run.json").exists():
        raise FileExistsError(args.out)
    args.out.mkdir(exist_ok=True, parents=True)
    norm = Norm(**meta["norm"])
    lang, act = init_models(meta, base=meta["base"])
    source = Vision(meta["base"])
    restore(args.parent, act, lang)
    sample, ids = probe_sample(Task(args.tasks[0], root=args.data_root), norm)
    ref = probe(source, lang, act, sample, ids)
    vision, groups, excluded = prepare(source, lang, act)
    del source
    restored = probe(vision, lang, act, sample, ids, train=True)
    torch.testing.assert_close(restored, ref, rtol=0.0, atol=0.0)
    counts = {k: sum(p.numel() for p in values) for k, values in groups.items()}
    control = "independent full SFT, reset to shared" if reset else "sequential full SFT, no replay"
    cfg = dict(
        control=control,
        parameters=sum(counts.values()),
        groups=counts,
        excluded=excluded,
        not_loaded=["embedding.final"],
        optimizer="AdamW(fused)",
        betas=[0.9, 0.95],
        weight_decay=1.0e-4,
        clip=1.0,
        loss_dims=32,
        settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        parent_sha=sha256(args.parent / "weights.safetensors"),
        parent_parity=True,
        parent_probe=hashlib.sha256(ref.numpy().tobytes()).hexdigest(),
        device=torch.cuda.get_device_name(),
        runtime=str(torch.__version__),
    )
    print("full SFT", cfg, flush=True)
    dump(args.out / "run.json", cfg)
    meter = Energy()
    history = []
    for index, tid in enumerate(args.tasks, start=1):
        info = train_one(args, Task(tid, root=args.data_root), norm, vision, lang, act, groups, meter)
        history.append(info)
        dump(args.out / "history.json", history)
        if index != len(args.tasks) and index not in args.save_after:
            continue
        folder = args.out / f"after_{tid}"
        expected = probe(vision, lang, act, sample, ids, train=True)
        start = sync()
        manifest = save_full(
            folder,
            pack(vision, lang, act),
            {
                **meta,
                "sft": cfg,
                "sft_parent": str(args.parent),
                "targets_seen": args.tasks[:index],
                "sft_history": history,
                "sft_demo_ids": [1],
                "sft_steps_per_task": args.steps,
                "sft_probe_sha": hashlib.sha256(expected.numpy().tobytes()).hexdigest(),
            },
        )
        export_s = sync() - start
        actual = verify_reload(folder, sample, ids, expected)
        dump(
            folder / "verified.json",
            dict(
                task=tid,
                reload_equal=True,
                action_sha=actual,
                export_s=export_s,
                bytes=sum(v["bytes"] for v in manifest.values()),
            ),
        )
        print("verified full checkpoint", folder, "save s", round(export_s, 2), flush=True)
    dump(
        args.out / "complete.json",
        dict(
            tasks=args.tasks,
            smoke=args.smoke,
            total_train_s=sum(t["history"][-1]["train_s"] for t in history),
            max_peak_mib=max(t["history"][-1]["peak_mib"] for t in history),
        ),
    )


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--parent", type=Path, default=Path("checkpoints/pretrain/shared/s9600"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--tasks", type=int, nargs="+", required=True)
    p.add_argument("--save-after", type=int, nargs="*", default=[])
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--action-lr", type=float, default=2.0e-5)
    p.add_argument("--vlm-lr", type=float, default=2.0e-6)
    p.add_argument("--lora-lr", type=float, default=1.0e-4)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--seed", type=int, default=828)
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--reset-task",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Train one pilot or held-out task independently from shared/s9600.",
    )
    return p.parse_args()


if __name__ == "__main__":
    run(parse())
