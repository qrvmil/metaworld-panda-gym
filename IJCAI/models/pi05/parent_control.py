"""Adapt the head directly from the shared policy before branching.

The shared control keeps one donor with additive LoRA and skips routing and masks.
"""

from pathlib import Path

import torch
from safetensors.torch import load_file

from models.pi05.bank import Bank, page
from models.pi05.data import Norm, read
from models.pi05.merge import head_key
from models.pi05.policy import N, Vision
from models.pi05.train import init_models, restore


class ParentControl(Bank):
    def __init__(self, path, pin=True):
        self.path = Path(path)
        self.meta = read(self.path / "meta.json")
        self.sources = self.meta["sources"]
        assert not self.meta["per_task"] and self.meta["tasks"] == self.sources
        assert not self.meta.get("targets_seen") and len(self.sources) > 0
        self.norm = Norm(**self.meta["norm"])
        base = self.meta["base"]
        self.lang, self.act = init_models(self.meta, base)
        self.vision = Vision(base)
        restore(self.path, self.act, self.lang)
        self.lang.requires_grad_(False)
        self.act.requires_grad_(False)
        self.params = dict(self.act.named_parameters())
        self.pin = pin
        raw = load_file(str(self.path / "weights.safetensors"))
        head = {name: raw["act." + name] for name in self.params if head_key(name)}
        assert head and all(p.dtype == torch.bfloat16 for p in head.values())
        self.heads = {"shared": page(head, pin)}
        self.fallback = {
            name: raw["act." + name]
            for name in self.params
            if name.startswith("blocks.") and int(name.split(".")[1]) >= N - 6
        }
        self.matrices = {}
        self.masks = {"shared": {}}
        self.mask = None
        self.owner = {"shared": "shared"}
        self.source_keys = ["shared"]
        self.stats = {"switches": 0, "mask_switches": 0}
        self.resident = None


def load_bank(path):
    if (Path(path) / "weights.safetensors").exists():
        assert not (Path(path) / "shared.safetensors").exists()
        return ParentControl(path)
    return Bank(path)
