"""Lossless inference-state checkpoints for full sequential pi0.5 SFT.

The ordinary train.save format contains only the expert and LoRA. Never use it
to evaluate runs that changed the encoder, token embedding or language weights.
"""

import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from models.pi05.data import dump, read

PARTS = ("vision", "language", "action")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_manifest(folder, verify=True):
    folder = Path(folder)
    meta = read(folder / "meta.json")
    if meta.get("full_sft") != "pi05-all-active-v1" or set(meta["shards"]) != set(PARTS):
        raise ValueError(f"Incomplete full SFT manifest: {folder}")
    for name in PARTS:
        path = folder / (name + ".safetensors")
        info = meta["shards"][name]
        if path.stat().st_size != info["bytes"] or (verify and sha256(path) != info["sha256"]):
            raise ValueError(f"Corrupt full SFT checkpoint: {path}")
    return meta


@torch.no_grad()
def save_full(folder, states, meta):
    """Write one shard at a time. Only publish meta.json after all three exist."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "meta.json").exists():
        raise FileExistsError(folder)
    if set(states) != set(PARTS) or "embedding" not in states["language"]:
        raise ValueError("A full checkpoint must include the complete token table")
    manifest = {}
    for name in PARTS:
        dst = folder / (name + ".safetensors")
        tmp = dst.with_suffix(".partial")
        cpu = {k: t.detach().to(device="cpu", copy=True).contiguous() for k, t in states[name].items()}
        save_file(cpu, str(tmp))
        del cpu
        tmp.replace(dst)
        manifest[name] = dict(bytes=dst.stat().st_size, sha256=sha256(dst))
    dump(folder / "meta.json", {**meta, "full_sft": "pi05-all-active-v1", "shards": manifest})
    return manifest


@torch.no_grad()
def restore_full(folder, vision, language, action):
    folder = Path(folder)
    checkpoint_manifest(folder)
    for name, module in zip(PARTS, (vision, language, action)):
        state = load_file(str(folder / (name + ".safetensors")))
        if name == "language":
            table = state.pop("embedding")
            if language.embedding.shape != table.shape or table.dtype != language.embedding.dtype:
                raise ValueError("Invalid token embedding")
            language.embedding.copy_(table)
            del table
        for key, value in module.state_dict().items():
            if key not in state or state[key].dtype != value.dtype:
                raise ValueError(f"Missing or incorrectly typed tensor: {name}.{key}")
        module.load_state_dict(state, strict=True)
        del state
