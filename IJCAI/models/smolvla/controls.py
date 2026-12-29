"""Matched controls for SmolVLA, leaving merged-bank inference untouched."""

import argparse
from pathlib import Path

import torch

from models.smolvla.bank import (
    HEADS,
    PLAIN,
    Bank,
    adapt,
    pinned,
    safe_load,
    verify_head,
)
from models.smolvla.data import SOURCES, TARGETS, need, read, sha
from models.smolvla.eval import FULL, SEED, run_config, run_panel, support
from models.smolvla.full import FULL as SERIAL
from models.smolvla.full import VERSION, active, reload_into, shared, spec_for
from models.smolvla.policy import LAST
from models.smolvla.train import DATA, PARENT, publish


class Single:
    def __init__(self, mode):
        self.stats = read(DATA / "source_stats.json")
        self.flow = shared()
        self.owner = {"single": "shared" if mode == "parent" else "full"}
        if mode == "full":
            validate_serial()
            path = SERIAL / f"after_{TARGETS[-1]}"
            reload_into(active(self.flow), path, read(path / "meta.json"))
        else:
            need(mode == "parent", "Unknown shared control")

    def activate(self, key):
        need(key == "single", "Single model must not use a router")


class Private(Bank):
    """The five registered source IDs all point to exactly the same parent policy."""

    def __init__(self):
        self.stats = read(DATA / "source_stats.json")
        self.flow = shared()
        self.params = dict(self.flow.named_parameters())
        initial = pinned({k: p.detach().cpu() for k, p in self.params.items() if k.startswith(LAST)})
        self.slots = {k: initial for k in ("shared", *SOURCES)}
        self.owner = {k: "shared" for k in self.slots}
        self.prototypes = {}
        self.current_slot = "shared"

    def choose_mask(self, owner):
        need(owner in (None, "shared"), "The unmerged parent has no task masks")

    @torch.no_grad()
    def fit_sources(self):
        for t in SOURCES:
            self.fit(support(t))

    @torch.no_grad()
    def add(self, t):
        need(t in TARGETS and t not in self.slots, "Duplicate private head")
        path = PLAIN / f"t{t}"
        meta = read(path / "meta.json")
        verify_head(meta, t, plain=True)
        weights = safe_load(path, "block16.safetensors", meta["sha256"])
        need(set(weights) == set(self.slots["shared"]), "Wrong block")
        self.slots[t] = pinned(weights)
        self.owner[t] = "shared"


def validate_serial():
    m = read(SERIAL / "complete.json")
    previous = sha(PARENT / "meta.json")
    need(
        m["source"] == previous
        and m["version"] == VERSION
        and m["targets"] == list(TARGETS)
        and len(m["history"]) == len(TARGETS),
        "Missing SFT updates",
    )
    for t, expected in zip(TARGETS, m["history"], strict=True):
        folder = SERIAL / f"after_{t}"
        state = read(folder / "meta.json")
        spec = state["spec"]
        need(
            state["previous"] == previous
            and sha(folder / "meta.json") == expected
            and spec == spec_for(support(t), spec["micro"], spec["all_offload"])
            and state["active_parameters"] == 390386016
            and state["metrics"][-1]["step"] == 200
            and set(state["audit"]) == {"1", "200"},
            "Inconsistent sequential SFT history",
        )
        previous = expected


def train_private():
    torch.use_deterministic_algorithms(True)
    bank = Private()
    records = {}
    for t in TARGETS:
        adapt(bank, support(t), plain=True)
        path = PLAIN / f"t{t}" / "meta.json"
        m = read(path)
        other = read(HEADS / f"t{t}" / "meta.json")
        verify_head(other, t)
        verify_head(m, t, plain=True)
        need(
            m["schedule_sha"] == other["schedule_sha"] and m["archive"] == other["archive"],
            "Different update schedules",
        )
        records[t] = sha(path)
    publish(
        PLAIN / "complete.json", dict(source=sha(PARENT / "meta.json"), targets=list(TARGETS), heads=records)
    )
    print("verified shared-parent heads", flush=True)


def private():
    meta = read(PLAIN / "complete.json")
    need(
        meta["source"] == sha(PARENT / "meta.json")
        and meta["targets"] == list(TARGETS)
        and meta["heads"] == {str(t): sha(PLAIN / f"t{t}" / "meta.json") for t in TARGETS},
        "Changed private heads",
    )
    bank = Private()
    bank.fit_sources()
    for t in TARGETS:
        bank.add(t)
        bank.fit(support(t))
    need(set(bank.prototypes) == set(FULL), "Incomplete parent router")
    return bank


def run(mode):
    torch.cuda.set_per_process_memory_fraction(0.36)
    torch.manual_seed(SEED)
    if mode == "adapt":
        train_private()
        return
    config = run_config("new", True, require_heads=False)
    identity = {
        "full": SERIAL / "complete.json",
        "parent": PARENT / "meta.json",
        "private": PLAIN / "complete.json",
    }[mode]
    config.update(
        group=mode,
        tasks=list(FULL),
        modes=["auto_new" if mode == "private" else "single"],
        source_parent=sha(PARENT / "meta.json"),
        control=sha(identity),
        base="shared_factorized_lora",
    )
    folder = Path("results") / f"smol-{mode}"
    run_panel(folder, config, private if mode == "private" else lambda: Single(mode))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("parent", "full", "private", "adapt"))
    run(parser.parse_args().mode)
