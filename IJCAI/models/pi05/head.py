import os
import time
from pathlib import Path

import torch

from models.pi05.data import dump
from models.pi05.merge import atomic_save
from models.pi05.policy import N


def reproducible_backward():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def selected(k, depth):
    if depth == 0:
        return k.startswith("other.action_out_proj")
    return k.startswith("blocks.") and int(k.split(".")[1]) >= N - depth


@torch.no_grad()
def route_support(bank, router, task, demo):
    start = sync()
    rgb, _ = task.batch(task.rows([demo], 1))
    v = bank.vision(rgb)
    chosen, scores = router.choose(v, task.text(bank.lang))
    bank.activate(chosen[0])
    timing = sync() - start
    return dict(
        donor=chosen[0],
        source_demo=int(demo),
        method=router.method,
        scores=dict(zip(router.keys, scores[0].tolist())),
        route_ms=timing * 1000,
    )


def sample_path(root, task_id, first, n, depth):
    return Path(root) / f"t{task_id}" / f"d{first}-n{n}-b{depth}"


def save_update(folder, meta, update, route):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    if update:
        atomic_save(folder / "update.safetensors", update)
    dump(folder / "adapt.json", {**meta, "route": route})
