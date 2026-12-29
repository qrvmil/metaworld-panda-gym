"""One pose controller for Panda-Gym. Each task retains its native gripper setting."""

import hashlib
import json
from pathlib import Path

import gymnasium
import numpy as np

from benchmarks.protocol import (
    PANEL,
    POSE_ALL,
    PROMPTS,
    SEED,
    SPECS,
    VERSION,
    canonical,
    condition_id,
    digest,
    file_sha,
    require,
    start_seed,
)
from benchmarks.scene import native, observe
from benchmarks.wrist import JointWorker, Scene, joint_command


class PoseScene(Scene):
    """Use the same IK, cameras and units as Flip on the other five environments."""

    def __init__(self, record):
        info = record["info"]
        self.task = info["task"]
        self.name = SPECS[self.task]["name"].replace("-v3", "Joints-v3")
        self.horizon = SPECS[self.task]["horizon"]
        self.env = gymnasium.make(self.name, render_mode="rgb_array", renderer="Tiny").unwrapped
        self.robot = self.env.robot
        self.dim = self.env.action_space.shape[0]
        self.blocked = self.task in (0, 1, 2)
        require(
            self.task in range(5)
            and self.robot.control_type == "joints"
            and self.robot.block_gripper == self.blocked
            and self.dim == (7 if self.blocked else 8),
            "Native joint controller and gripper required",
        )
        sim = self.env.sim
        self.p = sim.physics_client
        self.body = sim._bodies_idx["panda"]
        self.limits = np.array([self.p.getJointInfo(self.body, i)[8:10] for i in range(7)]).T
        for key, body in sim._bodies_idx.items():
            if key.startswith("target"):
                self.p.changeVisualShape(body, -1, rgbaColor=[1.0, 0.4, 0.03, 1.0])
        self.initial = self.env.save_state()
        state = native.Scene.reset(self, record["seed"])
        self.n = 0
        self.success = False
        self.initial_success = bool(
            self.env.task.is_success(self.obs["achieved_goal"], self.obs["desired_goal"])
        )
        objects = [sim.get_base_position(key).tolist() for key in sim._bodies_idx if key.startswith("object")]
        require(
            state == info["reference_state"]
            and objects == info["objects"]
            and self.hand().tolist() == info["ee"]
            and self.env.task.get_goal().tolist() == info["goal"]
            and self.initial_success == info["initial_success"]
            and self.horizon == info["horizon"],
            ("Changed initial state", self.name, record["seed"]),
        )
        self.origin = self.wrist()
        self.turn = 0.0

    def command(self, action):
        return joint_command(self, action)[: self.dim].copy()

    def step(self, action):
        require(
            not self.success and self.n < self.horizon and self.env.action_space.contains(action),
            "Native command",
        )
        self.obs, _, done, timeout, info = self.env.step(action)
        self.success = bool(info["is_success"])
        require(self.success == done and not timeout, "Stop rule")
        self.n += 1
        self.turn = max(self.turn, float((self.wrist() * self.origin.inv()).magnitude()))

    def trace(self):
        return np.concatenate(
            [
                self.q(),
                self.hand(),
                self.wrist().as_quat(),
                self.obs["observation"],
                self.obs["achieved_goal"],
            ]
        )


class PoseWorker(JointWorker):
    def reset(self, suite, task, index, seed, sha256, prompt, arm=None):
        require(
            POSE_ALL and suite == self.suite == "panda_gym" and seed == SEED and PROMPTS[task] == prompt,
            "Unexpected control protocol",
        )
        meta = json.loads(Path(f"data/panda_gym-{task}/meta.json").read_text())
        name = SPECS[task]["name"].replace("-v3", "Joints-v3")
        require(
            meta["protocol"] == VERSION
            and meta["task"] == task
            and meta["suite"] == suite
            and meta["plan_sha"] == file_sha(PANEL)
            and meta["controller"] == name
            and not meta["setup_only"]
            and meta["prompt"] == prompt
            and index in meta["starts"]
            and sha256 == meta["states_sha256"] == digest(canonical(meta["eval_records"])),
            "Mismatched pose experiment",
        )
        for f, h in meta["qr_code"].items():
            require(file_sha(Path(__file__).with_name(f)) == h, "Changed simulator code")
        if task == 5:
            return super().reset(suite, task, index, seed, sha256, prompt, arm)
        self.close()
        self.meta = meta
        rec = meta["eval_records"][index]
        require(
            start_seed(suite, task, "eval", index) == rec["seed"]
            and condition_id(rec["info"]) == rec["condition"],
            "Physical reset",
        )
        self.env = PoseScene(rec)
        self.tid = task
        rgb = observe(self.env)
        require(digest(rgb.tobytes()) == rec["rgb"], ("Camera reset", task, index))
        self.steps = 0
        self.success = self.done = False
        self.actions = hashlib.sha256()
        self.action_dim = self.env.dim
        self.start = dict(
            episode_seed=rec["seed"],
            condition=rec["condition"],
            setup_only=False,
            initial_success=self.env.initial_success,
            native_action_dim=self.action_dim,
            controller=name,
            max_wrist_rotation_rad=0.0,
        )
        return rgb.tobytes(), self.steps, self.success

    def step(self, chunk):
        if self.tid == 5:
            return super().step(chunk)
        arr = np.asarray(chunk, np.float32)
        require(
            not self.done
            and arr.ndim == 2
            and arr.shape[1] == 7
            and 0 < len(arr) <= 10
            and np.isfinite(arr).all(),
            "Invalid chunk",
        )
        for a in arr.clip(-1, 1):
            cmd = self.env.command(a)
            self.env.step(cmd)
            self.actions.update(cmd.tobytes())
            self.steps = self.env.n
            self.success = self.env.success
            self.done = self.success or self.steps == self.env.horizon
            if self.done:
                break
        self.start["max_wrist_rotation_rad"] = self.env.turn
        return observe(self.env).tobytes(), self.steps, self.success
