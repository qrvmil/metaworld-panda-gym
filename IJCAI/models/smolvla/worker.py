"""Original LIBERO simulator plus 8D state, with sim.Pool IPC (Python 3.8)."""

import multiprocessing as mp
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from benchmarks import sim


def state8(obs, orientation=None):
    """LIBERO ee_states convention: position, axis-angle orientation, gripper joints."""
    if orientation is None:
        from robosuite.utils.transform_utils import quat2axisangle

        orientation = quat2axisangle
    position = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
    quaternion = np.asarray(obs["robot0_eef_quat"])
    gripper = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
    if position.shape != (3,) or quaternion.shape != (4,) or gripper.shape != (2,):
        raise ValueError("Expected eef_pos3, xyzw quaternion4, gripper_qpos2")
    angle = np.asarray(orientation(quaternion.copy()), dtype=np.float32)
    result = np.concatenate((position, angle, gripper))
    if result.shape != (8,) or not np.isfinite(result).all():
        raise ValueError("Invalid LIBERO state8")
    return result


class StateTracker:
    def __init__(self):
        self.state = None
        self.step = None

    def update(self, observation, step):
        self.state = state8(observation)
        self.step = int(step)

    def result(self):
        if self.state is None:
            raise RuntimeError("State8 is unavailable before the first observation")
        return dict(
            state=self.state.copy(), state_step=self.step, state_fields="ee_states[:6],gripper_states[:2]"
        )


class SmolWorker(sim.Worker):
    def observe(self, obs):
        if not isinstance(self.tracker, StateTracker):
            self.tracker = StateTracker()
        self.tracker.update(obs, self.steps)
        return super().observe(obs)

    def step(self, actions):
        if not len(actions) or self.success:
            raise ValueError("Invalid simulator step")
        for index, value in enumerate(actions):
            action = np.asarray(value, dtype=np.float32)
            if action.shape != (7,) or not np.isfinite(action).all():
                raise ValueError("Expected a finite 7D action")
            if self.sparse and index == len(actions) - 1:
                self.cameras(True)
            obs, _, done, _ = self.env.step(action)
            self.steps += 1
            self.tracker.update(obs, self.steps)
            if self.motion is not None:
                self.motion.observe(self.steps, action)
            if done:
                self.success = True
                return None, self.steps, True
        return self.observe(obs)


class Pool(sim.Pool):
    """Same call/reset API; state8 is returned in pool.tracks[worker_id]['state']."""

    def __init__(self, n, res=128, sparse=True):
        if n <= 0 or res != 128:
            raise ValueError("SmolVLA uses positive worker count and native128 cameras")
        if os.environ.get("SIM_BACKEND", "") not in ("", "smolvla"):
            raise ValueError("SmolVLA requires the original LIBERO simulator backend")
        self.n, self.res = n, res
        self.tracks, self.motion = {}, {}
        self.pipe, child = mp.Pipe()
        fd = child.fileno()
        env = dict(os.environ)
        env["PYTHONPATH"] = os.environ.get("SIM_PYTHONPATH", os.environ.get("PYTHONPATH", ""))
        env["CUDA_VISIBLE_DEVICES"] = os.environ.get("SIM_CUDA_VISIBLE_DEVICES", "0")
        env["TRACK_GRASP"] = "0"
        env.pop("SIM_BACKEND", None)
        cmd = [os.environ["SIM"], str(Path(__file__).resolve()), str(fd), str(n), str(res), str(int(sparse))]
        try:
            self.proc = subprocess.Popen(cmd, pass_fds=(fd,), env=env)
        except Exception:
            self.pipe.close()
            raise
        finally:
            child.close()


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("Use models.smolvla.worker.Pool from the policy interpreter")
    sim.Worker = SmolWorker
    sim.serve(*map(int, sys.argv[1:]))
