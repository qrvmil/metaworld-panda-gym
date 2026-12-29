"""Camera-only checks on Panda2 training scenes. Never used for held-out SR."""

import json
import sys
from pathlib import Path

import numpy as np

from benchmarks.protocol import (
    PROMPTS,
    SEED,
    SOURCES,
    UNSEEN,
    digest,
    file_sha,
    require,
)
from benchmarks.sim import serve
from benchmarks.worker import RandomWorker

SUITE = "panda_gym"
OLD = SOURCES[SUITE]
NEW = UNSEEN[SUITE]
TAG = "diagnostic_training_starts_only"


class TrainingWorker(RandomWorker):
    def start_record(self, index):
        examples = self.meta["demo_records"]
        require(self.suite == SUITE and OLD == (1, 3) and NEW == (0, 2, 4, 5), "Expected Panda2")
        require(len(examples) == (50 if self.tid in OLD else 1), "Unexpected support size")
        record = examples[index if self.tid in OLD else 0]
        require(record["success"] and not record["info"]["initial_success"], "Invalid demonstration")
        return record

    def reset(self, suite, task, index, seed, sha256, prompt, arm=None):
        require(arm in ("auto_old", "auto_new"), "Expected the routed policy")
        obs = super().reset(suite, task, index, seed, sha256, prompt, arm)
        self.start.update(diagnostic=TAG, demo_id=self.start_record(index)["id"], noise_index=index)
        return obs


def precheck():
    worker = TrainingWorker(256, True)
    sizes = {}
    manifest = json.loads(Path("data/panda_gym-manifest.json").read_text())
    try:
        for task in OLD + NEW:
            folder = Path("data") / f"{SUITE}-{task}"
            meta = json.loads((folder / "meta.json").read_text())
            require(file_sha(folder / "meta.json") == manifest["tasks"][str(task)], "Changed metadata")
            require(not meta["setup_only"] and meta["prompt"] == PROMPTS[task], "Invalid task")
            require(len(meta["eval_records"]) == 50 and meta["starts"] == list(range(50)), "Wrong panel")
            for key in ("seed", "condition", "rgb"):
                seen = {d[key] for d in meta["demo_records"]}
                require(seen.isdisjoint(d[key] for d in meta["eval_records"]), f"Split overlap in {key}")
            images = np.load(folder / "images.npy", mmap_mode="r")
            with np.load(folder / "arrays.npz") as arrays:
                ids, actions = arrays["ids"], arrays["actions"]
                require(len(images) == len(ids) == len(actions), "Unpaired frames")
                for i, d in enumerate(meta["demo_records"]):
                    obs, step, done = worker.reset(
                        SUITE, task, i, SEED, meta["states_sha256"], meta["prompt"], "auto_old"
                    )
                    indices = np.flatnonzero(ids == d["id"])
                    require(d["id"] == i + 1 and d["steps"] == len(indices), "Demo order or length changed")
                    require(
                        obs == images[indices[0]].tobytes() and not step and not done, "Wrong initial image"
                    )
                    require(digest(actions[indices].tobytes()) == d["actions_sha"], "Actions changed")
            sizes[task] = len(meta["demo_records"])
    finally:
        worker.close()
    require(sum(sizes.values()) == 104, sizes)
    print("VERIFIED-TRAINING-STARTS", sizes)


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        precheck()
    else:
        serve(*map(int, sys.argv[1:]), worker_type=TrainingWorker)
