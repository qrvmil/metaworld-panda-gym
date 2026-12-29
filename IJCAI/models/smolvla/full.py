"""Sequential all-active SmolVLA SFT. No replay or gradient truncation.

Keep the trained five-source shared checkpoint, factorized LoRA and its storage
dtypes at task boundaries. FP32 master parameters receive the gradients from
the same mixed-precision forward used by the source model. The action mask
leaves some modules structurally unused. Audits below explicitly list them.
"""

import argparse
import gc
import hashlib
import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint

from models.smolvla.bank import HEADS, SEED, now, planned_rows, verify_head
from models.smolvla.data import SOURCES, TARGETS, SmolTask, need, read, sha
from models.smolvla.optimizer import OffloadAdamW
from models.smolvla.policy import (
    EXPERT,
    FROZEN,
    LANG,
    PROTOCOL,
    backbone,
    prefix,
    texts,
    velocity,
    vision,
    visual_inputs,
)
from models.smolvla.train import (
    DATA,
    OUT,
    PARENT,
    errors,
    flow_batch,
    install,
    publish,
    restore,
    save_state,
    saved_weights,
)

FULL = OUT / "sequential-full"
RATES = {"vision": 2e-6, "language": 2e-6, "embedding": 2e-6, "lora": 1e-4, "action": 2e-5}
VERSION = "smol-all-active-v1"
VISION = FROZEN + "model.vision_model."
CONNECTOR = FROZEN + "model.connector."


def group(name):
    if name.startswith((FROZEN + "lm_head.", FROZEN + "model.text_model.norm.")):
        return None
    if name.startswith(LANG + "15.") and not name.startswith(
        (LANG + "15.input_layernorm.", LANG + "15.self_attn.k_proj.", LANG + "15.self_attn.v_proj.")
    ):
        return None
    if name.startswith(EXPERT + "layers."):
        suffix = name.removeprefix(EXPERT + "layers.")
        if int(suffix.split(".", 1)[0]) % 2 == 0 and (
            ".self_attn.k_proj." in name or ".self_attn.v_proj." in name
        ):
            return None
    if name.startswith((VISION, CONNECTOR)):
        return "vision"
    if name.startswith(FROZEN + "model.text_model.embed_tokens."):
        return "embedding"
    if name.startswith(LANG):
        return "lora" if name.endswith((".a", ".b")) else "language"
    need(not name.startswith(FROZEN), "Unclassified VLM weight " + name)
    return "action"


def shared():
    parent = read(PARENT / "meta.json")
    need(
        parent["tasks"] == list(SOURCES)
        and parent["protocol"] == PROTOCOL
        and parent["steps"] == 9600
        and not parent["smoke"]
        and parent["stat_sha"] == sha(DATA / "source_stats.json"),
        "Incorrect shared source",
    )
    flow = backbone(device="cuda")
    restore(saved_weights(PARENT), install(flow))
    flow.requires_grad_(False)
    flow.eval()
    return flow


def active(flow):
    return {k: p for k, p in flow.named_parameters() if group(k) is not None}


class Forward(nn.Module):
    def __init__(self, flow):
        super().__init__()
        self.flow = flow

    def forward(self, part, *xs):
        if part == "vision":
            return self.flow.vlm_with_expert.embed_image(xs[0])
        features, token_ids, token_valid, states, xt, t = xs
        cache = prefix(self.flow, features, (token_ids, token_valid), states)
        return velocity(self.flow, cache, xt, t)


class Masters:
    """Expose the published BF16 tensors as differentiable views of FP32 masters."""

    def __init__(self, flow):
        self.flow = flow
        self.module = Forward(flow)
        self.params = active(flow)
        self.unused = [k for k, p in flow.named_parameters() if k not in self.params]
        self.storage = {k: p.dtype for k, p in self.params.items()}
        self.groups = {name: [] for name in RATES}
        self.overrides = {"vision": {}, "body": {}}
        for name, p in self.params.items():
            family = group(name)
            need(p.dtype in (torch.float32, torch.bfloat16), "Unsupported storage")
            if p.dtype != torch.float32:
                self.overrides["vision" if family == "vision" else "body"]["flow." + name] = p
                p.data = p.data.float()
            p.requires_grad_(True)
            self.groups[family].append(p)
        need(
            all(self.groups.values())
            and len(self.groups["lora"]) == 44
            and len(self.groups["embedding"]) == 1,
            "Unexpected storage or source layers",
        )
        need(
            all(not p.requires_grad for k, p in flow.named_parameters() if k in self.unused),
            "Gradient in excluded group",
        )
        self.sizes = {k: sum(p.numel() for p in v) for k, v in self.groups.items()}

    def call(self, part, *xs):
        tensors = {k: p.to(torch.bfloat16) for k, p in self.overrides[part].items()}
        return functional_call(self.module, tensors, (part, *xs), strict=False, tie_weights=False)

    def predict(self, images, tokens, state, x, t):
        views = visual_inputs(images)
        visuals = [
            checkpoint(self.call, "vision", v, use_reentrant=False, preserve_rng_state=False) for v in views
        ]
        return self.call("body", torch.stack(visuals, dim=1), *tokens, state, x, t)

    def audit(self):
        missing = [k for k, p in self.params.items() if p.grad is None]
        unexpected = [k for k, p in self.flow.named_parameters() if k in self.unused and p.grad is not None]
        need(not missing and not unexpected, f"Inactive or leaking gradients {missing} {unexpected}")
        norms = {}
        zero = []
        for g, params in self.groups.items():
            values = torch.stack(torch._foreach_norm([p.grad for p in params])).tolist()
            need(all(math.isfinite(v) for v in values) and max(values) > 0, "Invalid gradients " + g)
            norms[g] = math.sqrt(sum(v * v for v in values))
            if min(values) == 0:
                zeros = {id(p) for p, v in zip(params, values) if not v}
                zero.extend(k for k, p in self.params.items() if id(p) in zeros)
        return dict(group_l2=norms, zero_tensors=zero)

    @torch.no_grad()
    def commit(self, path):
        for k, p in self.params.items():
            if self.storage[k] != p.dtype:
                p.copy_(p.to(self.storage[k]))
        return save_state(
            path, {k: p.detach().to(device="cpu", dtype=self.storage[k]) for k, p in self.params.items()}
        )


def spec_for(task, micro, all_offload):
    meta = read(HEADS / f"t{task.id}" / "meta.json")
    verify_head(meta, task.id)
    rows = planned_rows(len(task))
    need(
        meta["schedule_sha"] == hashlib.sha256(rows.tobytes()).hexdigest() and task.meta["train"] == [1],
        "Support or batch draws differ from private head",
    )
    return dict(
        version=VERSION,
        protocol=PROTOCOL,
        seed=SEED,
        steps=200,
        batch=8,
        micro=micro,
        warmup=10,
        rates=RATES,
        all_offload=all_offload,
        task=task.id,
        demo_ids=[1],
        archive=meta["archive"],
        schedule_sha=meta["schedule_sha"],
        source=sha(PARENT / "meta.json"),
        normalization=sha(DATA / "source_stats.json"),
        order=list(TARGETS),
        weight_decay=0.0001,
        beta=[0.9, 0.95],
        eps=1e-8,
        gradient_clip=1.0,
        ema=False,
        rehearsal=False,
        optimizer="FP32 fused AdamW with moment offload",
        reset_optimizer_each_task=True,
    )


def reload_into(params, path, meta, training=False):
    file = path / "active.safetensors"
    need(meta["version"] == VERSION and meta["sha256"] == sha(file), "SFT checkpoint checksum")
    tensors = load_file(str(file))
    need(tensors.keys() == params.keys(), "SFT keys changed")
    with torch.no_grad():
        for k, p in params.items():
            value = tensors[k]
            need(value.shape == p.shape and (training or p.dtype == value.dtype), "Wrong active storage " + k)
            p.copy_(value)


def train(model, task, spec, steps, reference=None):
    micro = spec["micro"]
    stats = read(DATA / "source_stats.json")
    sample_rows = planned_rows(len(task))
    token = texts(model.flow, [task.prompt] * micro)
    offload = tuple(RATES) if spec["all_offload"] else ("vision", "language", "embedding")
    opt = OffloadAdamW(model.groups, RATES, offload=offload)
    parameters = list(model.params.values())
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    start = now()
    metrics = []
    audits = {}
    accum = []
    for i, rows in enumerate(sample_rows[:steps], 1):
        batch = task.batch(rows, device="cuda", stats=stats)
        xt, t, u = flow_batch(model.flow, batch)
        opt.zero_grad(set_to_none=True)
        for a in range(0, 8, micro):
            sl = slice(a, a + micro)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                pred = model.predict(batch["images"][sl], token, batch["state"][sl], xt[sl], t[sl])
                loss, mse7 = errors(pred, u[sl], batch["mask"][sl])
            if reference is not None and i == 1 and a == 0:
                torch.testing.assert_close(pred.detach(), reference, rtol=0, atol=0)
                print("bitwise forward check passed", flush=True)
            (loss * (micro / 8)).backward()
            accum.append(torch.stack([loss.detach(), mse7]))
            del pred, loss
        if i in (1, steps):
            audits[str(i)] = model.audit()
        grad = torch.nn.utils.clip_grad_norm_(parameters, 1.0, foreach=True)
        opt.step(min(i / 10.0, 1.0))
        if i in (1, 2, steps) or i % 25 == 0:
            flow32, flow7 = torch.stack(accum).mean(0).tolist()
            accum.clear()
            row = dict(
                step=i,
                flow32=flow32,
                mse7=flow7,
                grad_norm=grad.item(),
                peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
                reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 2),
                elapsed_s=round(now() - start, 3),
            )
            need(all(math.isfinite(v) for v in row.values()), "Nonfinite SFT measurement")
            print("full", task.id, row, flush=True)
            metrics.append(row)
    opt.zero_grad(set_to_none=True)
    return dict(
        metrics=metrics,
        audit=audits,
        optimizer_stats=opt.stats(),
        active_groups=model.sizes,
        active_parameters=sum(model.sizes.values()),
        excluded=model.unused,
        gpu=torch.cuda.get_device_name(),
        torch_version=str(torch.__version__),
    )


@torch.no_grad()
def direct(flow, task, micro):
    token = texts(flow, [task.prompt] * micro)
    torch.manual_seed(SEED)
    rows = planned_rows(len(task))[0]
    batch = task.batch(rows, device="cuda", stats=read(DATA / "source_stats.json"))
    xt, t, u = flow_batch(flow, batch)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        features = vision(flow, batch["images"][:micro])
        prefix_cache = prefix(flow, features, token, batch["state"][:micro])
        return velocity(flow, prefix_cache, xt[:micro], t[:micro]).detach()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["smoke", "fit"])
    parser.add_argument("--micro", type=int, choices=[1, 2, 4], default=2)
    parser.add_argument("--all-offload", action="store_true")
    parser.add_argument("--fraction", type=float, default=0.38)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.fraction)
    torch.use_deterministic_algorithms(True)
    flow = shared()
    previous = sha(PARENT / "meta.json")
    history = []
    model = None
    for tid in TARGETS:
        task = SmolTask(DATA / f"libero_90-{tid}")
        spec = spec_for(task, args.micro, args.all_offload)
        folder = FULL / f"after_{tid}"
        meta = folder / "meta.json"
        if model is None:
            oracle = direct(flow, task, args.micro)
            model = Masters(flow)
            print("active", model.sizes, sum(model.sizes.values()), "excluded", model.unused, flush=True)
        else:
            oracle = None
        if args.phase == "smoke":
            summary = train(model, task, spec, 3, oracle)
            publish(
                Path("results/article") / f"smol-sft-smoke-m{args.micro}-a{int(args.all_offload)}.json",
                dict(spec=spec, steps_executed=3, forward_equal=True, **summary),
            )
            print("smoke verified", summary["optimizer_stats"], flush=True)
            return
        if meta.exists():
            state = read(meta)
            need(
                state["spec"] == spec
                and state["previous"] == previous
                and state["metrics"][-1]["step"] == 200,
                "Cannot resume a different SFT sequence",
            )
            reload_into(model.params, folder, state, training=True)
        else:
            summary = train(model, task, spec, 200, oracle)
            value = model.commit(folder / "active.safetensors")
            state = dict(version=VERSION, previous=previous, spec=spec, sha256=value, **summary)
            publish(meta, state)
            print("verified full sequential", tid, value, flush=True)
        previous = sha(meta)
        history.append(previous)
        gc.collect()
        torch.cuda.empty_cache()
    publish(
        FULL / "complete.json",
        dict(version=VERSION, source=sha(PARENT / "meta.json"), targets=list(TARGETS), history=history),
    )
    print("verified full sequence", history[-1])


if __name__ == "__main__":
    main()
