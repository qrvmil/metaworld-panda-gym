"""One resident model, CPU head slots, bit-packed TALL masks and activation routing."""

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn import functional as F

from models.pi05.data import Norm, Task, read
from models.pi05.merge import atomic_save, head_key
from models.pi05.policy import BF, Action, Language, N, Vision, modulate


def bytes_used(d):
    return sum(t.numel() * t.element_size() for t in d.values())


def page(d, pin=True):
    return {k: v.pin_memory() if pin and not v.is_pinned() else v for k, v in d.items()}


def load_cpu(path, pin=True):
    return page(load_file(str(path)), pin)


def expand_bits(packed, shape, bits):
    return ((packed[:, None] >> bits) & 1).view(shape).bool()


def normalized(features):
    return torch.cat([F.normalize(x.float(), dim=-1) for x in features.chunk(2, -1)], -1) / math.sqrt(2)


class Bank:
    def __init__(self, path, base="checkpoints/base", pin=True):
        self.path = Path(path)
        self.meta = read(self.path / "meta.json")
        self.sources = self.meta["sources"]
        self.pin = pin
        self.norm = Norm(**self.meta["norm"])
        self.vision = Vision(base)
        self.lang = Language(base)
        self.act = Action(base, cross_only=self.meta["cross_only"])
        shared = load_file(str(self.path / "shared.safetensors"))
        self.act.load_state_dict(shared)
        self.fallback = {
            k: v for k, v in shared.items() if k.startswith("blocks.") and int(k.split(".")[1]) >= N - 6
        }
        self.params = dict(self.act.named_parameters())
        self.bits = torch.arange(8, dtype=torch.uint8, device="cuda")
        self.matrices = {}
        self.masks = {}
        self.heads = {}
        self.owner = {}
        self.resident = None
        self.mask = None
        self.stats = {"switches": 0, "mask_switches": 0}
        if self.meta["mask_bits"]:
            vlm = load_file(str(self.path / "vlm.safetensors"))
            for k, center in vlm.items():
                if not k.endswith(".center"):
                    continue
                key = k.split(".")[0]
                i, name = key.split("_")
                slot = getattr(self.lang.blocks[int(i)], name)
                origin = slot.detach().clone()
                delta = vlm[key + ".sum"].cuda()
                ref = origin.float() + center.cuda().float()
                unchanged = ref.to(BF)
                changed = (ref + delta.float()).to(BF)
                self.matrices[key] = (slot, unchanged, changed)
                slot.data.copy_(unchanged)
        for t in self.sources:
            key = str(t)
            self.heads[key] = load_cpu(self.path / f"head_{t}.safetensors", pin)
            self.masks[key] = load_cpu(self.path / f"mask_{t}.safetensors", pin) if self.matrices else {}
            self.owner[key] = key
        self.source_keys = list(self.heads)

    @torch.no_grad()
    def switch_mask(self, owner):
        if self.mask == owner:
            return
        for key, (slot, off, on) in self.matrices.items():
            if owner is None:
                slot.copy_(off)
            else:
                packed = self.masks[owner][key].cuda(non_blocking=True)
                mask = expand_bits(packed, off.shape, self.bits)
                torch.where(mask, on, off, out=slot)
        self.mask = owner
        self.stats["mask_switches"] += 1

    @torch.no_grad()
    def activate(self, key, force=False):
        key = str(key)
        self.switch_mask(self.owner[key])
        if self.resident == key and not force:
            return
        prev = self.heads.get(self.resident, {})
        cur = self.heads[key]
        for name in prev.keys() - cur.keys():
            self.params[name].copy_(self.fallback[name], non_blocking=True)
        for name, w in cur.items():
            if force or prev.get(name) is not w:
                self.params[name].copy_(w, non_blocking=True)
        self.resident = key
        self.stats["switches"] += 1

    def install_base_head(self, parent):
        """Use the pre-specialization weights for new heads. Exclude the initializer from routing."""
        parent = Path(parent)
        config = read(parent / "meta.json")
        for field in (
            "sources",
            "step",
            "base",
            "suite",
            "rank",
            "scale",
            "last",
            "norm",
            "seed",
            "cross_only",
        ):
            if self.meta.get(field) != config.get(field):
                raise ValueError(f"Bank and base disagree on {field}")
        if config["tasks"] != self.sources or config.get("targets_seen") or config.get("per_task"):
            raise ValueError("Expected the shared checkpoint trained only on source tasks")
        if Path(self.meta["parent"]).resolve() != parent.resolve() or "shared" in self.heads:
            raise ValueError("Wrong or duplicate shared initializer")
        with safe_open(str(parent / "weights.safetensors"), framework="pt", device="cpu") as source:
            weights = {
                k[4:]: source.get_tensor(k) for k in source.keys() if k.startswith("act.") and head_key(k[4:])
            }
        if not weights or not all(weights.keys() == self.heads[k].keys() for k in self.source_keys):
            raise ValueError("Shared head does not match all source heads")
        check = hashlib.sha256()
        for k, w in sorted(weights.items()):
            if w.dtype != BF or w.shape != self.params[k].shape or not torch.isfinite(w).all():
                raise ValueError(f"Invalid initializer tensor {k}")
            check.update(str((k, tuple(w.shape), str(w.dtype))).encode())
            check.update(w.contiguous().view(torch.uint8).numpy().tobytes())
        self.base_head_sha = check.hexdigest()
        self.heads["shared"] = page(weights, self.pin)
        self.owner["shared"] = None

    def add(self, key, donor, update):
        key, donor = str(key), str(donor)
        assert (
            donor in self.source_keys or (donor == "shared" and donor in self.heads)
        ) and key not in self.heads
        assert all(k in self.heads[donor] or k in self.fallback for k in update)
        assert all(v.shape == self.params[k].shape and v.dtype == BF for k, v in update.items())
        self.heads[key] = {**self.heads[donor], **page(update, self.pin)}
        self.owner[key] = self.owner[donor]

    def add_file(self, key, folder):
        folder = Path(folder)
        meta = read(folder / "adapt.json")
        steps = meta["optimizer_steps"]
        assert isinstance(steps, int) and steps >= 0
        if steps > 1:
            assert meta["mode"] == "frozen_prefix" and meta["backward_params"] == meta["trainable"]
        update = load_file(str(folder / "update.safetensors")) if meta["optimizer_steps"] else {}
        if steps:
            assert update and sum(v.numel() for v in update.values()) == meta["trainable"]
        number = meta.get("isolated_block")
        if number is not None:
            assert 1 <= number <= N and meta["depth"] == N - number + 1
            assert all(k.startswith(f"blocks.{number - 1}.") for k in update)
            if number <= N - 6:
                with safe_open(str(self.path / "shared.safetensors"), framework="pt", device="cpu") as f:
                    for name in update:
                        if name not in self.fallback:
                            self.fallback[name] = f.get_tensor(name)
        if (
            getattr(self, "base_head_sha", None) is not None
            or meta.get("route", {}).get("method") == "no_surrogate"
        ):
            route = meta["route"]
            if not (
                meta["donor"] == "shared"
                and route["method"] == "no_surrogate"
                and route["init_sha"] == self.base_head_sha
            ):
                raise ValueError("New head and shared initializer do not match")
        self.add(key, meta["donor"], update)
        return meta

    def drop(self, key):
        key = str(key)
        assert key not in self.source_keys
        if self.resident == key:
            self.activate(self.owner[key] or self.source_keys[0])
        del self.heads[key], self.owner[key]

    def footprint(self):
        return dict(
            head_bytes={k: bytes_used(v) for k, v in self.heads.items()},
            packed_mask_bytes={k: bytes_used(v) for k, v in self.masks.items()},
            static_gpu_mask_options=sum(
                (off.numel() + on.numel()) * off.element_size() for _, off, on in self.matrices.values()
            ),
            active_slots=1,
        )


class Router:
    """One shared VLM pass for the main router. Candidate scans are separate controls."""

    def __init__(self, bank, method="shared"):
        assert method in ("shared", "head", "svd")
        self.bank = bank
        self.method = method
        self.protos = {}
        self.qbasis = {}
        self.keys = []
        self.table = None
        self.probe_noise = torch.randn(
            (1, 10, 32), device="cuda", generator=torch.Generator(device="cuda").manual_seed(938)
        )
        self.probe_t = torch.ones((1,), device="cuda")

    @torch.no_grad()
    def activation(self, v, text, key=None):
        b = self.bank
        if self.method == "shared":
            b.switch_mask(None)
            _, z = b.lang(v, text, features=True)
            return normalized(z)
        b.activate(key)
        p = b.lang(v, text)
        xt = self.probe_noise.expand(len(v), -1, -1)
        t = self.probe_t.expand(len(v))
        tail = b.act.detach_before(p, xt, t, 1)
        if self.method == "head":
            x = b.act.advance(tail.x, tail.cond, tail.prefix.kv[0], tail.prefix.cs, N - 1)
            return F.normalize(x.float().mean(1), dim=-1)
        block = b.act.blocks[-1]
        z, _ = modulate(tail.x, tail.cond, block.att, block.att_b)
        return z.float()

    @torch.no_grad()
    def fit(self, key, v=None, text=None):
        key = str(key)
        if self.method == "svd":
            self.bank.activate(key)
            w = self.bank.act.blocks[-1].q.float()
            _, eig = torch.linalg.eigh(w.T @ w)
            self.qbasis[key] = eig[:, -8:].contiguous()
        else:
            assert v is not None
            self.protos[key] = F.normalize(self.activation(v, text, key).mean(0), dim=-1)
        if key not in self.keys:
            self.keys.append(key)
        if self.method == "shared":
            self.table = torch.stack([self.protos[k] for k in self.keys])

    @torch.no_grad()
    def fit_sources(self, root="data", n=40, cache=None):
        if cache is not None and Path(cache).exists():
            stored = load_file(str(cache), device="cuda")
            assert set(stored) == set(self.bank.source_keys)
            self.keys = list(self.bank.source_keys)
            if self.method == "svd":
                self.qbasis = stored
            else:
                self.protos = stored
                self.table = torch.stack([self.protos[k] for k in self.keys])
            return
        for key in self.bank.source_keys:
            if self.method == "svd":
                self.fit(key)
                continue
            suite = self.bank.meta.get("suite", "libero_90")
            source_root = root
            task = Task(int(key), suite=suite, root=source_root)
            if suite in ("metaworld", "panda_gym"):
                from benchmarks.protocol import DEMO_COUNT

                assert len(task.train) == DEMO_COUNT
                rows = task.rows(task.train, 1)
            else:
                rows = task.rows(task.train[:n], 1)
            v = torch.cat(
                [self.bank.vision(task.batch(sl)[0]) for sl in np.array_split(rows, math.ceil(len(rows) / 8))]
            )
            self.fit(key, v, task.text(self.bank.lang))
        if cache is not None:
            Path(cache).parent.mkdir(exist_ok=True, parents=True)
            atomic_save(Path(cache), {k: v.cpu() for k, v in (self.qbasis or self.protos).items()})

    @torch.no_grad()
    def score(self, v, text):
        if self.method == "shared":
            return self.activation(v, text) @ self.table.T
        results = []
        for key in self.keys:
            z = self.activation(v, text, key)
            if self.method == "head":
                results.append(z @ self.protos[key])
            else:
                results.append((z @ self.qbasis[key]).norm(dim=-1).mean(1))
        return torch.stack(results, 1)

    @torch.no_grad()
    def choose(self, v, text):
        scores = self.score(v, text)
        return [self.keys[i] for i in scores.argmax(-1).tolist()], scores

    def subset(self, keys):
        router = Router(self.bank, self.method)
        router.keys = list(keys)
        router.protos = {k: self.protos[k] for k in keys} if self.method != "svd" else {}
        router.qbasis = {k: self.qbasis[k] for k in keys} if self.method == "svd" else {}
        if self.method == "shared":
            router.table = torch.stack([router.protos[k] for k in keys])
        return router
