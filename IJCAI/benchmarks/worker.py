"""Simulator side of the existing π0.5 policy pipe. No torch or expert calls."""

import hashlib
import json
import os
from pathlib import Path

from benchmarks.protocol import (
    PANEL,
    PROMPTS,
    RESOLUTION,
    SCENE_FILE,
    SEED,
    VERSION,
    canonical,
    check_images,
    condition_id,
    decode,
    digest,
    file_sha,
    require,
    scene,
    start_seed,
)


class RandomWorker:
    def __init__(self, resolution, sparse):
        require(resolution == RESOLUTION, "Mismatched native cameras")
        self.suite = os.environ["SIM_BACKEND"]
        self.env = None
        self.tid = None
        self.tracker = None
        self.motion = self
        self.trace = None
        self.steps = 0

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
        self.tid = None

    def reset(self, suite, task, index, seed, sha256, prompt, arm=None):
        require(
            self.suite == suite and seed == SEED and PROMPTS[task] == prompt,
            "Unexpected suite, rollout seed or instruction",
        )
        if self.tid != task:
            self.close()
            self.env = scene(suite, task)
            self.tid = task
            self.meta = json.loads((Path("data") / f"{suite}-{task}" / "meta.json").read_text())
            m = self.meta
            require(
                m["protocol"] == VERSION
                and m["plan_sha"] == file_sha(PANEL)
                and m["suite"] == suite
                and m["task"] == task
                and m["horizon"] == self.env.horizon
                and m["scene_sha"] == file_sha(Path(__file__).with_name(SCENE_FILE[suite]))
                and m["codec_sha"] == file_sha(Path(__file__).with_name("protocol.py")),
                "Dataset or simulator version drift",
            )
            require(digest(canonical(m["eval_records"])) == m["states_sha256"], "Changed starts")
            for f, h in m.get("qr_code", {}).items():
                require(file_sha(Path(__file__).with_name(f)) == h, "Changed simulator code")
        require(sha256 == self.meta["states_sha256"] and index in self.meta["starts"], "Wrong state bank")
        expected = self.start_record(index)
        s = expected["seed"]
        images, info = self.env.reset(s)
        check_images(images)
        require(
            info == expected["info"]
            and condition_id(info) == expected["condition"]
            and digest(images.tobytes()) == expected["rgb"],
            f"Reset mismatch in {suite}-{task} / {s}",
        )
        self.steps = 0
        self.success = False
        self.done = False
        self.actions = hashlib.sha256()
        self.trace = [] if suite == "metaworld" and task in (109, 110) else None
        self.action_dim = int(self.env.env.action_space.shape[0]) if suite == "panda_gym" else 4
        require(self.action_dim in (3, 4), "Unexpected robot action space")
        self.start = dict(
            episode_seed=s,
            condition=expected["condition"],
            initial_success=info["initial_success"],
            setup_only=self.meta["setup_only"],
            native_action_dim=self.action_dim,
        )
        return images.tobytes(), self.steps, self.success

    def start_record(self, index):
        expected = self.meta["eval_records"][index]
        s = start_seed(self.suite, self.tid, "check" if self.meta["setup_only"] else "eval", index)
        require(s == expected["seed"], "Wrong episode seed")
        return expected

    def step(self, chunk):
        require(self.env is not None and not self.done, "Reset required")
        actions = decode(self.suite, chunk)
        require(actions.ndim == 2 and 0 < len(actions) <= 10, "Invalid action chunk")
        for j, a in enumerate(actions):
            if hasattr(self.env, "advance"):
                rgb, self.success, done = self.env.advance(a, j + 1 == len(actions))
            else:
                rgb, self.success, done = self.env.step(a)
            if self.trace is not None:
                self.trace.append(self.env.env.tcp_center.tolist() + self.env.client.obs[4:7].tolist())
            self.actions.update(a[: self.action_dim].tobytes())
            self.steps += 1
            require(not done or self.success or self.steps == self.env.horizon, "Premature termination")
            self.done = self.success or self.steps == self.env.horizon
            if self.done:
                break
        check_images(rgb)
        return rgb.tobytes(), self.steps, self.success

    def result(self):
        if self.done and self.trace is not None:
            require(len(self.trace) == self.steps, "Incomplete Meta-World trace")
            self.start["tcp_object_m"] = self.trace
        return dict(
            self.start,
            steps=self.steps,
            success=self.success,
            stopped=self.done,
            native_action_sha=self.actions.hexdigest(),
        )
