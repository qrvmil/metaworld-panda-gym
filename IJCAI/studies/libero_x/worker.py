"""Pinned LIBERO-X simulator worker, for the external simulator.

The official init protocol creates an environment for each episode, seeds by
init index, restores the state and renders immediately, with no dummy actions.
"""

import hashlib
import os
from pathlib import Path

import numpy as np

from benchmarks.sim import Worker
from studies.libero_x.support import (
    CODE_REVISION,
    ID_OFFSET,
    SUITE,
    git_revision,
    need,
    orient,
    read,
    relative,
    sha,
)


def load_states(path):
    cache = Path(os.environ.get("X_INIT_CACHE", "x-transfer/states"))
    return np.load(cache / (sha(path) + ".npy"), allow_pickle=False)


def initial_proof(worker):
    from benchmarks.physics import bundle, snapshot

    components = {key: bundle(value) for key, value in snapshot(worker).items()}
    digest = hashlib.sha256()
    for key, value in sorted(components.items()):
        digest.update((key + "=" + value + "\n").encode())
    return dict(physics_sha=digest.hexdigest(), components=components)


class XWorker(Worker):
    def __init__(self, resolution, sparse):
        super().__init__(resolution, sparse)
        need(resolution == 256, "LIBERO-X uses native256 cameras")
        self.source = Path(os.environ.get("X_SOURCE_ROOT", "x-transfer/src")).resolve()
        self.support = Path(os.environ.get("X_SUPPORT_ROOT", "data/x-support")).resolve()
        need(git_revision(self.source) == CODE_REVISION, "LIBERO-X checkout revision differs")
        self.manifest = read(self.support / "manifest.json")
        need(
            self.manifest["suite"] == SUITE and self.manifest["code_revision"] == CODE_REVISION,
            "Wrong LIBERO-X support manifest",
        )
        self.proof = None

    def task_meta(self, task):
        need(type(task) is int and task >= ID_OFFSET, "Expected internal LIBERO-X task ID")
        entry = self.manifest["lookup"][str(task)]
        folder = self.support / relative(entry["folder"])
        need(
            folder.name == f"{SUITE}-{task}" and sha(folder / "meta.json") == entry["meta_sha256"],
            "Converted support metadata changed",
        )
        meta = read(folder / "meta.json")
        need(
            meta["task"] == task and meta["suite"] == SUITE and meta["native_resolution"] == 256,
            "Wrong support task",
        )
        need(meta["orientation"] == self.manifest["orientation"], "Different camera orientations")
        for key in ("bddl", "init"):
            name = relative(meta[key + "_relative"])
            need(
                entry[key + "_relative"] == name and sha(self.source / name) == meta[key + "_sha256"],
                "Changed BDDL or init file",
            )
        return meta

    def create_env(self, path):
        from libero.libero.envs import OffScreenRenderEnv

        return OffScreenRenderEnv(
            bddl_file_name=str(path),
            robots=["Panda"],
            controller="OSC_POSE",
            control_freq=20,
            camera_heights=256,
            camera_widths=256,
            camera_names=["agentview", "robot0_eye_in_hand"],
            horizon=1211,
            use_camera_obs=True,
            hard_reset=True,
        )

    def reset(self, suite, task, index, seed, sha256, prompt, arm=None):
        need(suite == SUITE and type(index) is int and index >= 0, "Invalid X reset")
        meta = self.task_meta(task)
        need(prompt == meta["prompt"] == meta["expected_language"], "Prompt differs from BDDL")
        need(sha256 == meta["states_sha256"], "Init witness differs")
        states = load_states(self.source / meta["init_relative"])
        need(
            hashlib.sha256(states.tobytes()).hexdigest() == sha256
            and list(states.shape) == meta["states_shape"]
            and str(states.dtype) == meta["states_dtype"],
            "Init tensor differs",
        )
        need(index in meta["starts"] and index < len(states), "Unknown init index")
        self.close()
        self.env = self.create_env(self.source / meta["bddl_relative"])
        self.env.seed(index)
        self.env.reset()
        obs = self.env.regenerate_obs_from_state(states[index])
        restored = self.env.get_sim_state()
        need(np.array_equal(restored, states[index]), "Simulator state was not restored exactly")
        self.key = (suite, task, index, arm)
        self.steps, self.success, self.motion = 0, False, None
        self.orientation = meta["orientation"]
        self.real = {key: self.env.env._observables[key]._sensor for key in self.names}
        self.blank = np.zeros((256, 256, 3), dtype=np.uint8)
        self.proof = dict(
            initial_proof(self),
            simulator_seed=index,
            policy_seed=seed,
            zero_warmup=True,
            reset="fresh environment, seed(init index), reset, regenerate_obs_from_state",
            orientation=self.orientation,
            render_to_dataset="vertical flip before the explicit support transform",
            bddl_sha256=meta["bddl_sha256"],
            init_sha256=meta["init_sha256"],
            states_sha256=sha256,
            full_state_exclusion_verified=False,
            source_task_index=meta["source_task_index"],
            control_freq=20,
            horizon=1200,
        )
        self.tracker = self
        return self.observe(obs)

    def observe(self, obs):
        if self.sparse:
            self.cameras(False)
        rgb = np.stack([orient(np.asarray(obs[key])[::-1, :], self.orientation) for key in self.names])
        need(rgb.dtype == np.uint8 and rgb.shape == (2, 256, 256, 3), "Invalid native X camera array")
        return rgb.tobytes(), self.steps, self.success

    def step(self, actions):
        need(
            len(actions) > 0 and not self.success and self.steps + len(actions) <= 1200,
            "Invalid X action batch or exceeded horizon",
        )
        for index, value in enumerate(actions):
            action = np.asarray(value, dtype=np.float32)
            need(action.shape == (7,) and np.isfinite(action).all(), "Invalid X action")
            if self.sparse and index == len(actions) - 1:
                self.cameras(True)
            obs, _, done, _ = self.env.step(action)
            self.steps += 1
            if done:
                self.success = True
                return None, self.steps, True
        return self.observe(obs)

    def result(self):
        return {"x": self.proof}

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
