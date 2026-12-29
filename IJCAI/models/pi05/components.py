"""Source-only controls to separate expert averaging from the VLM merge.

A run uses one fixed architecture for its entire life. Only the active task
changes and copies are in-place, including the native additive LoRA matrices.
"""

from pathlib import Path

import torch
from safetensors.torch import load_file

from models.pi05.bank import Bank
from models.pi05.data import read
from models.pi05.merge import head_key
from models.pi05.policy import Language

MODES = ("branch_vlm", "branch_expert", "mean_head", "mean_block", "native_both")


class ComponentBank(Bank):
    def __init__(self, path, mode):
        super().__init__(path)
        assert mode in MODES
        self.mode = mode
        self.native_language = mode in ("branch_vlm", "native_both")
        self.native_expert = mode in ("branch_expert", "native_both")
        if self.native_language:
            self.matrices.clear()
            del self.lang
            self.lang = Language(self.meta["base"])
            if self.meta["rank"]:
                self.lang.add_lora(self.meta["rank"], self.meta["last"], self.meta["scale"])
            self.lang.requires_grad_(False)
        if mode in ("mean_head", "mean_block"):
            for task, slot in self.heads.items():
                assert all(head_key(k) for k in slot)
                self.heads[task] = {
                    k: v for k, v in slot.items() if mode == "mean_block" and not k.startswith("blocks.")
                }

    @torch.no_grad()
    def activate(self, key, force=False):
        key = str(key)
        assert key in self.source_keys, "Component controls apply only to source tasks"
        if self.resident == key and not force:
            return
        super().activate(key, force)
        if not (self.native_language or self.native_expert):
            return
        target = Path(self.meta["branch_root"]) / f"t{key}" / f"s{self.meta['branch_steps']}"
        cfg = read(target / "meta.json")
        assert cfg["tasks"] == [int(key)]
        assert all(
            cfg[k] == self.meta[k] for k in ("base", "rank", "last", "scale", "norm", "cross_only", "sources")
        )
        assert Path(cfg["parent"]).resolve() == Path(self.meta["parent"]).resolve()
        state = load_file(str(target / "weights.safetensors"))
        if self.native_language:
            self.lang.lora.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("lora.")})
        if self.native_expert:
            self.act.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("act.")})
