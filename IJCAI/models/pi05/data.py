"""Source-only quantile statistics and deterministic single-demo subsets."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

from models.pi05.policy import BF

TOKENIZER = None


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, values):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def prompt_ids(prompt):
    global TOKENIZER
    if TOKENIZER is None:
        TOKENIZER = spm.SentencePieceProcessor(model_file="data/paligemma_tokenizer.model")
    clean = prompt.strip().replace("_", " ").replace("\n", " ")
    return TOKENIZER.encode(clean, add_bos=True) + TOKENIZER.encode("\n")


class Norm:
    def __init__(self, lo, hi, device="cuda"):
        self.lo = torch.as_tensor(lo, device=device, dtype=torch.float32)
        self.hi = torch.as_tensor(hi, device=device, dtype=torch.float32)
        assert bool((self.hi > self.lo).all())

    @classmethod
    def from_sources(cls, tasks, device="cuda"):
        if not tasks or any(t.meta.get("split") != "pretrain" for t in tasks):
            raise ValueError("Estimate normalization only from pretrain tasks")
        actions = np.concatenate([t.arrays["actions"] for t in tasks])
        return cls(*np.quantile(actions, [0.01, 0.99], axis=0), device=device)

    def json(self):
        return dict(lo=self.lo.tolist(), hi=self.hi.tolist())

    def scale(self, actions):
        scaled = (actions - self.lo) / (self.hi - self.lo + 1e-6) * 2 - 1
        return torch.nn.functional.pad(scaled, (0, 25))

    def unscale(self, actions):
        return (actions[..., :7] + 1) * 0.5 * (self.hi - self.lo + 1e-6) + self.lo


class Task:
    def __init__(self, task, suite="libero_90", root="data"):
        self.id, self.suite = task, suite
        self.path = Path(root) / f"{suite}-{task}"
        self.meta = read(self.path / "meta.json")
        self.arrays = dict(np.load(self.path / "arrays.npz"))
        self.rgb = np.load(self.path / "images.npy", mmap_mode="r")
        self.ids = self.arrays["ids"]
        self.train = self.meta["train"]
        self.prompt = self.meta["prompt"]
        assert set(self.ids) == set(self.train)
        assert not set(self.train) & set(self.meta["validation"])
        assert len(self.rgb) == len(self.ids) == len(self.arrays["chunks"])

    def rows(self, demos, frames=None):
        demos = list(demos)
        assert len(set(demos)) == len(demos) and set(demos) <= set(self.train)
        parts = []
        for demo in demos:
            ids = np.flatnonzero(self.ids == demo)
            if frames is not None and len(ids) > frames:
                ids = ids[np.linspace(0, len(ids) - 1, frames).round().astype(int)]
            parts.append(ids)
        return np.concatenate(parts)

    def support(self, n=1, first=1, frames=64):
        order = [first] + [i for i in self.train if i != first]
        if n == "all":
            n = len(order)
        assert 0 < int(n) <= len(order)
        demos = order[: int(n)]
        return demos, self.rows(demos, frames)

    def text(self, lang):
        return lang.text(torch.tensor(prompt_ids(self.prompt), dtype=torch.long))

    def batch(self, indices, device="cuda"):
        rgb = torch.from_numpy(self.rgb[indices]).to(device)
        act = torch.from_numpy(self.arrays["chunks"][indices]).to(device)
        return rgb, act


def uniform_schedule(tasks, steps, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(tasks) for _ in range((steps + len(tasks) - 1) // len(tasks))])[
        :steps
    ]


def train_cache_path(task, n):
    return Path("cache") / f"vision-bf16-{task.suite}-{task.id}-f{n}"


@torch.no_grad()
def cache_vision(task, vision, n=32, batch=16):
    cache = train_cache_path(task, n)
    cache.parent.mkdir(parents=True, exist_ok=True)
    rows = task.rows(task.train, n)
    info = {
        "task": task.id,
        "suite": task.suite,
        "n": n,
        "count": len(rows),
        "rows_sha": hashlib.sha256(rows.tobytes()).hexdigest(),
        "weights": "pi05_base",
        "dtype": "bf16",
        "orientation": "rot180",
        "resize": "linear-AA-224",
    }
    if cache.with_suffix(".json").exists():
        assert read(cache.with_suffix(".json")) == info
        return
    t = time.perf_counter()
    a = np.lib.format.open_memmap(
        cache.with_suffix(".partial"), mode="w+", dtype=np.uint16, shape=(len(rows), 512, 2048)
    )
    for start in range(0, len(rows), batch):
        sl = slice(start, start + batch)
        rgb = torch.from_numpy(task.rgb[rows[sl]]).cuda()
        a[sl] = vision(rgb).view(torch.uint16).cpu().numpy()
        if start % 256 == 0:
            print("vision", task.id, start, "/", len(rows), round(time.perf_counter() - t, 1), "s")
    a.flush()
    del a
    cache.with_suffix(".partial").replace(cache.with_suffix(".npy"))
    dump(cache.with_suffix(".json"), info)
    print("cached", task.id, len(rows), round(time.perf_counter() - t, 2))


class TrainData:
    def __init__(self, task, lang, norm, n=32, use_cache=True):
        self.task = task
        self.text = task.text(lang)
        self.rows = task.rows(task.train, n)
        self.x = None
        if use_cache:
            cache = train_cache_path(task, n)
            assert (
                read(cache.with_suffix(".json"))["rows_sha"]
                == hashlib.sha256(self.rows.tobytes()).hexdigest()
            )
            self.x = np.load(cache.with_suffix(".npy"), mmap_mode="r")
        self.y = norm.scale(torch.from_numpy(task.arrays["chunks"][self.rows]).cuda())

    def get(self, idx, vision=None):
        if self.x is not None:
            v = torch.from_numpy(self.x[idx]).view(BF).cuda(non_blocking=True)
        else:
            assert vision is not None
            v = vision(torch.from_numpy(self.task.rgb[self.rows[idx]]).cuda(non_blocking=True))
        return v, self.text, self.y[idx]
