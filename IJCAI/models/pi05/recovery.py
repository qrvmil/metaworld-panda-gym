"""Atomic continuation of this trainer's own FP32 state after a WSL restart.

Exported BF16 inference weights never serve as a substitute for optimizer state.
"""

import json
from pathlib import Path

import torch


def _signature(meta, tracked, shadow, tasks, augment_gen):
    layout = {key: [list(p.shape), str(p.dtype)] for key, p in tracked.items()}
    contract = dict(
        metadata=meta,
        parameter_layout=layout,
        task_order=list(tasks),
        shadow_keys=list(shadow),
        augmentation=augment_gen is not None,
    )
    return json.dumps(contract, sort_keys=True)


def save(path, *, step, history, meta, tracked, shadow, tasks, optimizer, rng, augment_gen):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.with_suffix(".partial")
    assert history[-1]["step"] == step
    payload = dict(
        signature=_signature(meta, tracked, shadow, tasks, augment_gen),
        step=step,
        history=history,
        weights={k: p.detach() for k, p in tracked.items()},
        shadow=shadow,
        optimizer=optimizer.state_dict(),
        numpy=rng.bit_generator.state,
        cpu_rng=torch.random.get_rng_state(),
        gpu_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        augment_rng=augment_gen.get_state() if augment_gen is not None else None,
    )
    torch.save(payload, target)
    target.replace(path)


@torch.no_grad()
def restore(path, *, meta, tracked, shadow, tasks, optimizer, rng, augment_gen):
    payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert payload["signature"] == _signature(meta, tracked, shadow, tasks, augment_gen), (
        "Resume file belongs to a different training configuration"
    )
    assert payload["history"][-1]["step"] == payload["step"]
    for current, name in [(tracked, "weights"), (shadow, "shadow")]:
        values = payload[name]
        assert set(values) == set(current)
        for key, param in current.items():
            src = values[key]
            assert src.shape == param.shape and src.dtype == param.dtype
            param.copy_(src)
    optimizer.load_state_dict(payload["optimizer"])
    rng.bit_generator.state = payload["numpy"]
    if augment_gen is not None:
        augment_gen.set_state(payload["augment_rng"])
    torch.random.set_rng_state(payload["cpu_rng"])
    if payload["gpu_rng"] is not None:
        torch.cuda.set_rng_state(payload["gpu_rng"])
    return payload["step"], payload["history"]
