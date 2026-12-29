"""Evaluate the pose head on the exact held-out PandaFlip starts with a movable wrist."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import gymnasium
import numpy as np
import panda_gym.assets
from scipy.spatial.transform import Rotation

from benchmarks.protocol import (
    PANEL,
    SEED,
    canonical,
    check_images,
    condition_id,
    digest,
    file_sha,
    require,
    start_seed,
)
from benchmarks.scene import native, observe
from benchmarks.worker import RandomWorker

ENV = "PandaFlipJoints-v3"
HORIZON = 50
METERS = 0.05
RADIANS = 0.20
JOINT_SCALE = 0.05


class Scene:
    """Same textures, initial conditions, two cameras and success rule as in the paired Flip diagnostic."""

    name = ENV
    suite = "panda"
    mw = False
    observe = native.Scene.observe

    def __init__(self, record):
        seed = record["seed"]
        assets = native.HERE / "unseen_assets"
        require(file_sha(assets / "colored_cube.png") == native.TEXTURE, "Unexpected texture")
        with patch.object(panda_gym.assets, "get_data_path", return_value=str(assets)):
            self.env = gymnasium.make(ENV, render_mode="rgb_array", renderer="Tiny").unwrapped
        self.robot = self.env.robot
        require(
            self.robot.control_type == "joints" and self.env.action_space.shape == (8,), "Wrong controller"
        )
        sim = self.env.sim
        self.p = sim.physics_client
        self.body = sim._bodies_idx["panda"]
        self.obj = sim._bodies_idx["object"]
        self.p.changeVisualShape(self.obj, -1, rgbaColor=[1.0, 1.0, 1.0, 1.0])
        initial = self.env.save_state()
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            self.env.restore_state(initial)
            self.obs, _ = self.env.reset(seed=seed)
        finally:
            np.random.set_state(state)
        self.n = 0
        self.success = False
        self.limits = np.array([self.p.getJointInfo(self.body, i)[8:10] for i in range(7)]).T
        require(
            self.xyz().tolist() == record["info"]["objects"][0]
            and self.env.task.get_goal().tolist() == record["info"]["goal"],
            "Different scene",
        )
        self.initial_success = bool(
            self.env.task.is_success(self.obs["achieved_goal"], self.env.task.get_goal())
        )
        require(self.initial_success == record["info"]["initial_success"], "Initial orientation")

    def close(self):
        self.env.close()

    def step(self, action):
        require(
            not self.success and self.n < HORIZON and self.env.action_space.contains(action), "Native command"
        )
        self.obs, _, done, timeout, info = self.env.step(action)
        self.success = bool(info["is_success"])
        require(self.success == done and not timeout, "Stop rule")
        self.n += 1

    def hand(self):
        return self.robot.get_ee_position()

    def wrist(self):
        return Rotation.from_quat(
            self.p.getLinkState(self.body, self.robot.ee_link, computeForwardKinematics=True)[5]
        )

    def xyz(self):
        return self.env.sim.get_base_position("object")

    def q(self):
        return np.array([s[0] for s in self.p.getJointStates(self.body, list(range(7)))])

    def error(self):
        return (
            Rotation.from_quat(self.env.task.get_goal()) * Rotation.from_quat(self.obs["achieved_goal"]).inv()
        )

    def contact(self):
        hits = self.p.getContactPoints(bodyA=self.body, bodyB=self.obj)
        return len({q[3] for q in hits if q[3] in self.robot.fingers_indices and q[9] > 0})

    def ik(self, xyz, orientation):
        a = self.p.calculateInverseKinematics(
            self.body,
            self.robot.ee_link,
            targetPosition=xyz,
            targetOrientation=orientation.as_quat(),
            maxNumIterations=160,
            residualThreshold=1e-6,
        )
        return np.array(a[:7])

    def trace(self):
        return dict(
            step=self.n,
            q=self.q().tolist(),
            hand=self.hand().tolist(),
            wrist=self.wrist().as_quat().tolist(),
            fingers=self.contact(),
            gap=float(self.robot.get_fingers_width()),
            cube=self.xyz().tolist(),
            orientation=self.obs["achieved_goal"].tolist(),
            error_deg=float(np.degrees(self.error().magnitude())),
            success=self.success,
        )


def joint_command(scene, a):
    """Uses the robot state and the 7D command only. No object pose or goal reaches the adapter."""
    require(a.dtype == np.float32 and a.shape == (7,) and np.max(np.abs(a)) <= 1.0, "Pose action")
    target = scene.hand() + METERS * a[:3].astype(float)
    ori = Rotation.from_rotvec(RADIANS * a[3:6].astype(float)) * scene.wrist()
    q = scene.q()
    qgoal = np.clip(scene.ik(target, ori), *scene.limits)
    dq = np.clip((qgoal - q) / JOINT_SCALE, -1, 1)
    return np.r_[dq, a[-1]].astype(np.float32)


def expert(scene):
    """Training-only planner. The same parameters apply to every candidate start."""
    xy = scene.xyz()[:2]
    down = Rotation.from_quat([1, 0, 0, 0])
    for z, grip, count in ((0.072, 1, 16), (0.021, 1, 9), (0.021, -1, 2), (0.115, -1, 12)):
        target = np.r_[xy, z]
        for _ in range(count):
            if grip == 1 and np.linalg.norm(target - scene.hand()) < 0.003:
                break
            if grip == -1 and z > 0.10 and scene.hand()[2] > 0.043:
                break
            joint_gap = scene.ik(target, down) - scene.q()
            rate = min(1.0, 0.049 / max(abs(joint_gap).max(), 1e-8))
            turn = (down * scene.wrist().inv()).as_rotvec()
            yield np.clip(np.r_[(target - scene.hand()) * rate / METERS, turn / RADIANS, grip], -1, 1).astype(
                np.float32
            )
    for _ in range(HORIZON - scene.n):
        error = scene.error().as_rotvec()
        turn = error / np.linalg.norm(error) * 0.19
        displacement = np.clip(np.r_[xy, 0.20] - scene.hand(), -0.006, 0.006) + np.array(
            [0.0, 0.0, 0.033 - 0.006]
        )
        if scene.hand()[2] > 0.21:
            displacement[2] = -0.002
        yield np.clip(np.r_[displacement / METERS, turn / RADIANS, -1], -1, 1).astype(np.float32)


class JointWorker(RandomWorker):
    def reset(self, suite, task, index, seed, sha256, prompt, arm=None):
        if (suite, task) != ("panda_gym", 5):
            return super().reset(suite, task, index, seed, sha256, prompt, arm)
        self.close()
        self.meta = json.loads(Path("data/panda_gym-5/meta.json").read_text())
        m = self.meta
        require(
            m["plan_sha"] == file_sha(PANEL) and not m["setup_only"] and m["horizon"] == HORIZON,
            "Invalid protocol",
        )
        require(
            index in m["starts"] and m["prompt"] == prompt and seed == SEED and self.suite == suite,
            "Unexpected start or prompt",
        )
        require(sha256 == digest(canonical(m["eval_records"])) == m["states_sha256"], "Unexpected start bank")
        rec = m["eval_records"][index]
        require(
            start_seed(suite, task, "eval", index) == rec["seed"]
            and condition_id(rec["info"]) == rec["condition"],
            "Physical reset",
        )
        self.env = Scene(rec)
        self.tid = task
        self.frame = self.env.trace()
        rgb = observe(self.env)
        require(digest(rgb.tobytes()) == rec["rgb"], ("Camera reset", index))
        self.steps = 0
        self.success = self.done = False
        self.actions = hashlib.sha256()
        self.action_dim = 8
        self.start = dict(
            episode_seed=rec["seed"],
            condition=rec["condition"],
            setup_only=False,
            initial_success=self.env.initial_success,
            native_action_dim=8,
            controller=ENV,
            initial_z=float(self.env.xyz()[2]),
            any_contact=False,
            bilateral=False,
            lift_m=0.0,
            held_lift_m=0.0,
            start_angle_deg=self.frame["error_deg"],
        )
        return rgb.tobytes(), self.steps, self.success

    def step(self, chunk):
        if self.tid != 5:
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
            cmd = joint_command(self.env, a)
            self.env.step(cmd)
            self.actions.update(cmd.tobytes())
            self.steps = self.env.n
            self.success = self.env.success
            self.done = self.success or self.steps == HORIZON
            self.frame = self.env.trace()
            contact = self.frame["fingers"]
            self.start["any_contact"] |= contact > 0
            self.start["bilateral"] |= contact == 2
            lift = float(self.env.xyz()[2]) - self.start["initial_z"]
            self.start["lift_m"] = max(lift, self.start["lift_m"])
            if contact == 2:
                self.start["held_lift_m"] = max(lift, self.start["held_lift_m"])
            if self.done:
                break
        self.start["last_angle_deg"] = self.frame["error_deg"]
        rgb = observe(self.env)
        check_images(rgb)
        return rgb.tobytes(), self.steps, self.success
