"""LIBERO-Industry evaluates predicates at the task's own takt boundary."""

import hashlib
from pathlib import Path

import numpy as np

from benchmarks.sim import Worker


class IndustryWorker(Worker):
    def reset(self, suite, task, index, seed, sha256, prompt):
        assert suite == "libero_industry_test" and task in (0, 12, 24)
        if self.key != (suite, task):
            from libero.libero import get_libero_path
            from libero.libero.benchmark import get_benchmark
            from libero.libero.envs import OffScreenRenderEnv

            if self.env is not None:
                self.env.close()
            b = get_benchmark(suite)(0)
            item = b.get_task(task)
            self.states = np.asarray(b.get_task_init_states(task, embodiment="panda"))
            assert hashlib.sha256(self.states.tobytes()).hexdigest() == sha256
            assert prompt == item.language and len(self.states) >= 10 and 0 <= index < 10
            path = Path(get_libero_path("bddl_files")) / item.problem_folder / item.bddl_file
            self.env = OffScreenRenderEnv(
                bddl_file_name=str(path),
                camera_heights=self.resolution,
                camera_widths=self.resolution,
                camera_names=["agentview", "robot0_eye_in_hand"],
                use_camera_obs=True,
                control_freq=20,
                renderer="mujoco",
                robots=["Panda"],
                gripper_types="default",
                set_scene=None,
            )
            self.key = (suite, task)
        self.env.seed(seed)
        if self.sparse and getattr(self, "previous", None) is self.env:
            self.cameras(True)
        self.env.reset()
        obs = self.env.set_init_state(self.states[index])
        self.steps = 0
        self.success = False
        self.horizon = int(self.env.env.takt_steps)
        assert self.env.env.current_step == 0
        assert self.horizon == {0: 384, 12: 280, 24: 387}[task]
        self.tracker = self
        self.metrics = None
        if self.sparse:
            self.real = {k: self.env.env._observables[k]._sensor for k in self.names}
            self.blank = np.zeros((self.resolution, self.resolution, 3), dtype=np.uint8)
            self.previous = self.env
        return self.observe(obs)

    def step(self, actions):
        assert len(actions) and self.steps + len(actions) <= self.horizon
        for i, action in enumerate(actions):
            if self.sparse and i == len(actions) - 1:
                self.cameras(True)
            obs, _, _, info = self.env.step(np.asarray(action, dtype=np.float32))
            self.steps += 1
            terminal = self.steps == self.horizon
            assert self.steps == self.env.env.current_step
            assert bool(info["takt_limit_reached"]) == terminal
            if terminal:
                self.success = bool(info["success"])
                result = self.env.env.get_partial_success()
                self.metrics = {key: float(result[key]) for key in ("pcr_transfer", "pcr_slotting")}
                assert all(0 <= v <= 1 for v in self.metrics.values())
                return None, self.steps, self.success
        return self.observe(obs)

    def result(self):
        return self.metrics
