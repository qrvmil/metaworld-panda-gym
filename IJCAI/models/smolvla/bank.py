"""One resident SmolVLA, five task masks, CPU-resident private final blocks."""

import argparse
import hashlib
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from models.smolvla.data import SOURCES, TARGETS, SmolTask, need, read, sha
from models.smolvla.policy import (
    EXPERT,
    FROZEN,
    LAST,
    PROTOCOL,
    ROOT,
    backbone,
    prefix,
    routing_features,
    texts,
    velocity,
    vision,
)
from models.smolvla.train import (
    DATA,
    OUT,
    PARENT,
    errors,
    flow_batch,
    lora_targets,
    publish,
    save_state,
    saved_weights,
)

BANK = OUT / "bank500"
HEADS = OUT / "additions"
PLAIN = OUT / "private-parent"
THRESHOLD = 0.6
SEED = 828
HEAD_PARAMS = 6012320


def is_private(name):
    return name.startswith((LAST, EXPERT + "norm.", "action_out_proj."))


def pack(tensor):
    return torch.from_numpy(np.packbits(tensor.cpu().numpy().reshape(-1), bitorder="little"))


def unpack(tensor, shape, device):
    bits = torch.arange(8, dtype=torch.uint8, device=device)
    return (
        ((tensor.to(device, non_blocking=True)[:, None] >> bits) & 1)
        .flatten()[: math.prod(shape)]
        .reshape(shape)
        .bool()
    )


def center_and_masks(center, updates, threshold=THRESHOLD):
    diffs = [v - center for v in updates]
    total = torch.stack(diffs).sum(0)
    return total, [pack(d.abs() > threshold * (total - d).abs()) for d in diffs]


def effective(source, layer):
    return source[layer + ".b"] @ source[layer + ".a"]


def source_meta():
    manifest = {}
    for task in (None, *SOURCES):
        path = PARENT if task is None else OUT / f"branch{task}"
        m = read(path / "meta.json")
        need(
            m["protocol"] == PROTOCOL and not m["smoke"] and m["source_only"] == list(SOURCES),
            "Unexpected source corpus",
        )
        need(
            m["tasks"] == (list(SOURCES) if task is None else [task])
            and m["steps"] == (9600 if task is None else 500)
            and m["augment"] == (task is None),
            "Unexpected specialist task or budget",
        )
        need(
            (m["batch"], m["micro"], m["seed"], m["lora_rank"], m["lora_layers"]) == (8, 8, 42, 16, 6),
            "Unexpected source optimizer or low rank",
        )
        need(m["parent"] == (None if task is None else manifest["shared"]), "Not branches of one parent")
        need(
            m["stat_sha"] == sha(DATA / "source_stats.json") and m["hf_sha"] == sha(ROOT / "weights.json"),
            "Training inputs changed",
        )
        manifest["shared" if task is None else str(task)] = m["sha256"]
    return manifest


def merge():
    inputs = source_meta()
    if (BANK / "meta.json").exists():
        m = read(BANK / "meta.json")
        need(
            m["inputs"] == inputs and all(sha(BANK / k) == v for k, v in m["files"].items()),
            "Different previously merged bank",
        )
        return
    parent = saved_weights(PARENT)
    branches = [saved_weights(OUT / f"branch{t}") for t in SOURCES]
    common = {}
    files = {}
    for t, b in zip(SOURCES, branches):
        need(b.keys() == parent.keys(), "Changed source tensors")
        private = {k: v for k, v in b.items() if is_private(k)}
        need(
            sum(v.numel() for k, v in private.items() if k.startswith(LAST)) == HEAD_PARAMS,
            "Unexpected private block dimension",
        )
        name = f"private-{t}.safetensors"
        files[name] = save_state(BANK / name, private)
    for k in parent:
        if not k.startswith(FROZEN) and not is_private(k):
            common[k] = torch.stack([b[k].float() for b in branches]).mean(0)
    files["common.safetensors"] = save_state(BANK / "common.safetensors", common)
    del common
    lora = {}
    counts = {t: 0 for t in SOURCES}
    elements = 0
    for target in lora_targets():
        center = effective(parent, target)
        total, masks = center_and_masks(center, [effective(b, target) for b in branches])
        lora[target + ".center"] = center
        lora[target + ".delta"] = total
        elements += center.numel()
        for t, mask in zip(SOURCES, masks):
            lora[target + f".mask{t}"] = mask
            counts[t] += int(unpack(mask, center.shape, "cpu").sum())
    files["lora.safetensors"] = save_state(BANK / "lora.safetensors", lora)
    publish(
        BANK / "meta.json",
        dict(
            protocol=PROTOCOL,
            inputs=inputs,
            files=files,
            sources=list(SOURCES),
            threshold=THRESHOLD,
            mask_bits=elements,
            density={t: counts[t] / elements for t in SOURCES},
            scope="Mean expert blocks 1..15 and shared projections including state. Private block 16, norm and output.",
        ),
    )
    print("verified source bank", BANK, flush=True)


def safe_load(folder, name, expected):
    need(sha(folder / name) == expected, "Modified tensors in " + str(folder / name))
    return load_file(str(folder / name))


def pinned(values):
    return {k: v.pin_memory() for k, v in values.items()}


def load_into(parameters, weights):
    with torch.no_grad():
        for name, value in weights.items():
            dest = parameters[name]
            need(dest.shape == value.shape and dest.dtype == value.dtype, "Unexpected weight " + name)
            dest.copy_(value, non_blocking=True)


class Bank:
    def __init__(self):
        self.stats = read(DATA / "source_stats.json")
        self.flow = backbone(device="cuda")
        self.params = dict(self.flow.named_parameters())
        for name, p in self.params.items():
            if not name.startswith(FROZEN):
                p.data = p.data.float()
        m = read(BANK / "meta.json")
        need(m["protocol"] == PROTOCOL and m["inputs"] == source_meta(), "Bank provenance mismatch")

        def get(name):
            return safe_load(BANK, name, m["files"][name])

        common = get("common.safetensors")
        need(
            set(common) == {k for k in self.params if not is_private(k) and not k.startswith(FROZEN)},
            "Incomplete shared expert",
        )
        load_into(self.params, common)
        del common
        self.slots = {}
        self.owner = {}
        for t in SOURCES:
            weights = get(f"private-{t}.safetensors")
            need(set(weights) == {k for k in self.params if is_private(k)}, "Invalid private tensor set")
            self.slots[t] = pinned(weights)
            self.owner[t] = t
        self.matrices = {}
        self.mask = {t: {} for t in SOURCES}
        source = get("lora.safetensors")
        with torch.no_grad():
            for key in lora_targets():
                tensor = self.params[key + ".weight"]
                center = tensor.float() + source[key + ".center"].cuda()
                alternate = center + source[key + ".delta"].cuda()
                off, on = center.to(tensor.dtype), alternate.to(tensor.dtype)
                tensor.copy_(off)
                self.matrices[key] = (tensor, off, on)
                for t in SOURCES:
                    self.mask[t][key] = source[key + f".mask{t}"].pin_memory()
        self.current_mask, self.current_slot = None, None
        self.prototypes = {}

    @torch.no_grad()
    def choose_mask(self, owner):
        if self.current_mask == owner:
            return
        for key, (tensor, off, on) in self.matrices.items():
            if owner is None:
                tensor.copy_(off)
            else:
                mask = unpack(self.mask[owner][key], off.shape, tensor.device)
                torch.where(mask, on, off, out=tensor)
        self.current_mask = owner

    @torch.no_grad()
    def activate(self, key, force=False):
        self.choose_mask(self.owner[key])
        if force or self.current_slot != key:
            load_into(self.params, self.slots[key])
            self.current_slot = key

    @torch.no_grad()
    def add(self, task):
        need(
            task in TARGETS and task not in self.slots and task not in self.owner,
            "Unknown or already installed task",
        )
        path = HEADS / f"t{task}"
        meta = read(path / "meta.json")
        verify_head(meta, task)
        weights = safe_load(path, "block16.safetensors", meta["sha256"])
        need(set(weights) == {k for k in self.params if k.startswith(LAST)}, "Update outside the last block")
        source = meta["donor"]
        self.slots[task] = {**self.slots[source], **pinned(weights)}
        self.owner[task] = source

    @torch.no_grad()
    def activation(self, vis, tokens, state):
        self.choose_mask(None)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = prefix(self.flow, vis, tokens, state)
        return routing_features(p, vis.shape[1] * vis.shape[2], tokens[1])

    @torch.no_grad()
    def fit(self, task, batch_size=6):
        indices = [int(np.flatnonzero(task.ids == d)[0]) for d in task.meta["train"]]
        need(len(indices) == (40 if task.id in SOURCES else 1), "Wrong prototype examples")
        features = []
        for i in range(0, len(indices), batch_size):
            batch = task.batch(indices[i : i + batch_size], device="cuda", stats=self.stats)
            token = texts(self.flow, [task.prompt] * len(batch["state"]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vis = vision(self.flow, batch["images"])
            features.append(self.activation(vis, token, batch["state"]))
        self.prototypes[task.id] = F.normalize(torch.cat(features).mean(0), dim=0)

    @torch.no_grad()
    def fit_sources(self):
        path = BANK / "source-prototypes.safetensors"
        if path.exists() and path.with_suffix(".json").exists():
            m = read(path.with_suffix(".json"))
            need(m["bank"] == sha(BANK / "meta.json") and m["sha256"] == sha(path), "Wrong prototype source")
            self.prototypes = {int(k): v.cuda() for k, v in load_file(str(path)).items()}
            need(set(self.prototypes) == set(SOURCES), "Unexpected source prototypes")
            return
        for tid in SOURCES:
            self.fit(SmolTask(DATA / f"libero_90-{tid}"))
        values = {str(t): self.prototypes[t] for t in SOURCES}
        digest = save_state(path, values)
        publish(path.with_suffix(".json"), dict(bank=sha(BANK / "meta.json"), sha256=digest))

    @torch.no_grad()
    def scores(self, vis, tokens, state, keys):
        return self.activation(vis, tokens, state) @ torch.stack([self.prototypes[k] for k in keys]).T


def verify_head(m, t, *, plain=False):
    need(t in TARGETS and m["task"] == t and m["protocol"] == PROTOCOL, "Unknown adaptation")
    need(
        m["bank"] == sha((PARENT if plain else BANK) / "meta.json")
        and m["archive"] == read(DATA / f"libero_90-{t}/meta.json")["archive_sha256"],
        "Changed support or bank",
    )
    need(
        (m["block"], m["demo_ids"], m["steps"], m["seed"], m["batch"], m["lr"], m["warmup"])
        == (16, [1], 200, SEED, 8, 1e-4, 10),
        "Changed one-shot budget",
    )
    need(m["trainable"] == HEAD_PARAMS and m["gradients_limited_to_head"], "Wrong gradient scope")
    if plain:
        need(m["donor"] == "shared" and m["scores"] == {}, "Private control must start from the parent")
    else:
        need(
            m["donor"] in SOURCES
            and set(map(int, m["scores"])) == set(SOURCES)
            and int(max(m["scores"], key=m["scores"].get)) == m["donor"],
            "Wrong donor routing",
        )


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def planned_rows(n):
    draws = np.random.default_rng(SEED).random((200, 8, 2))
    return (draws[..., 1] * n).astype(np.int64)


def adapt(bank, task, *, plain=False):
    need(task.id in TARGETS and task.meta["train"] == [1], "Expected exactly one demonstration on a new task")
    folder = (PLAIN if plain else HEADS) / f"t{task.id}"
    if (folder / "meta.json").exists():
        meta = read(folder / "meta.json")
        verify_head(meta, task.id, plain=plain)
        need(meta["sha256"] == sha(folder / "block16.safetensors"), "Corrupt private block")
        print("verified completed", task.id)
        return
    flow = bank.flow
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    start = now()
    with torch.no_grad():
        if plain:
            donor = "shared"
        else:
            selected = task.batch([0], device="cuda", stats=bank.stats)
            tokens = texts(flow, [task.prompt])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                first = vision(flow, selected["images"])
            scores = bank.scores(first, tokens, selected["state"], SOURCES)[0]
            donor = SOURCES[int(scores.argmax())]
        bank.activate(donor, force=True)
        routed = now()
        features = []
        for j in range(0, len(task), 8):
            batch = task.batch(np.arange(j, min(j + 8, len(task))), device="cuda", stats=bank.stats)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                features.append(vision(flow, batch["images"]))
        visual = torch.cat(features)
        del features
        tokens = texts(flow, [task.prompt] * 8)
    schedule = planned_rows(len(task))
    prepared = now()
    params = {k: p for k, p in bank.params.items() if k.startswith(LAST)}
    need(sum(p.numel() for p in params.values()) == HEAD_PARAMS, "Unexpected head size")
    need(not any(p.requires_grad or p.grad is not None for p in flow.parameters()), "Dirty gradient state")
    for p in params.values():
        p.requires_grad_(True)
    optim = torch.optim.AdamW(
        params.values(), lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0001, fused=True
    )
    records = []
    track = []

    def guard(module, inputs):
        need(not inputs[0].requires_grad and inputs[0].grad_fn is None, "Gradient leaked into expert trunk")

    handle = flow.vlm_with_expert.lm_expert.layers[15].input_layernorm.register_forward_pre_hook(guard)
    try:
        for i, rows in enumerate(schedule, 1):
            batch = task.batch(rows, device="cuda", stats=bank.stats)
            x, t, u = flow_batch(flow, batch)
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    p = prefix(flow, visual[torch.as_tensor(rows, device="cuda")], tokens, batch["state"])
                pred = velocity(flow, p, x, t)
                loss, loss7 = errors(pred, u, batch["mask"])
            loss.backward()
            if i in (1, 200):
                actual = {k for k, p in bank.params.items() if p.grad is not None}
                need(actual == set(params), "Gradients outside head")
            grad = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, foreach=True)
            optim.param_groups[0]["lr"] = 1e-4 * min(i / 10, 1.0)
            optim.step()
            masked = (pred.detach()[..., :7].float() - u[..., :7]).square() * batch["mask"][..., None]
            track.append(torch.stack([loss.detach(), loss7, grad, masked.sum() / (7 * batch["mask"].sum())]))
            if i % 50 == 0:
                v = torch.stack(track).mean(0).tolist()
                need(all(math.isfinite(x) for x in v), "Nonfinite head loss")
                track.clear()
                records.append(dict(step=i, flow32=v[0], flow7=v[1], grad_norm=v[2], valid7=v[3]))
        end = now()
        changed = sum(
            int(torch.count_nonzero(v.detach().cpu() != bank.slots[donor][k])) for k, v in params.items()
        )
        need(changed > 0, "No actual update to the donor copy")
        digest = save_state(folder / "block16.safetensors", params)
        meta = dict(
            protocol=PROTOCOL,
            task=task.id,
            bank=sha((PARENT if plain else BANK) / "meta.json"),
            donor=donor,
            archive=task.meta["archive_sha256"],
            demo_ids=[1],
            block=16,
            batch=8,
            steps=200,
            lr=1e-4,
            warmup=10,
            seed=SEED,
            trainable=HEAD_PARAMS,
            gradients_limited_to_head=True,
            changed_values=changed,
            frames=len(task),
            unique_frames=int(np.unique(schedule).size),
            schedule_sha=hashlib.sha256(schedule.tobytes()).hexdigest(),
            scores={} if plain else dict(zip(map(str, SOURCES), scores.tolist())),
            gpu=torch.cuda.get_device_name(),
            seconds=end - start,
            train_s=end - prepared,
            route_s=routed - start,
            cache_s=prepared - routed,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            history=records,
            sha256=digest,
        )
        verify_head(meta, task.id, plain=plain)
        publish(folder / "meta.json", meta)
        print(
            "fitted",
            task.id,
            "donor",
            donor,
            "last",
            records[-1],
            "seconds",
            round(end - start, 2),
            flush=True,
        )
    finally:
        handle.remove()
        for p in params.values():
            p.requires_grad_(False)
            p.grad = None
        bank.activate(donor, force=True)
        need(all(torch.equal(v.cpu(), bank.slots[donor][k]) for k, v in params.items()), "Donor mutated")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["merge", "adapt"])
    args = parser.parse_args()
    if args.phase == "merge":
        merge()
        return
    torch.cuda.set_per_process_memory_fraction(0.39)
    torch.use_deterministic_algorithms(True)
    bank = Bank()
    bank.fit_sources()
    for t in TARGETS:
        adapt(bank, SmolTask(DATA / f"libero_90-{t}"))
    publish(
        HEADS / "complete.json",
        dict(
            tasks=list(TARGETS),
            sources=list(SOURCES),
            bank=sha(BANK / "meta.json"),
            heads={t: sha(HEADS / f"t{t}/meta.json") for t in TARGETS},
        ),
    )
    print("completed", HEADS)


if __name__ == "__main__":
    main()
