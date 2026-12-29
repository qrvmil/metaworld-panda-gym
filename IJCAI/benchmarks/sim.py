"""Private inherited pipes between the policy interpreter and separate LIBERO workers."""

import hashlib
import multiprocessing as mp
import os
import subprocess
import sys
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np


class Worker:
    def __init__(self, resolution, sparse):
        self.env = None
        self.key = None
        self.resolution = resolution
        self.sparse = sparse
        self.names = ("agentview_image", "robot0_eye_in_hand_image")

    def cameras(self, enabled):
        for name in self.names:
            sensor = self.env.env._observables[name]
            sensor._sensor = self.real[name] if enabled else self.idle

    def idle(self, cache):
        return self.blank

    idle.__modality__ = "image"

    def observe(self, obs):
        if self.sparse:
            self.cameras(False)
        rgb = np.stack([obs[k][::-1, ::-1] for k in self.names])
        assert rgb.dtype == np.uint8 and rgb.any()
        return (rgb.tobytes(), self.steps, self.success)

    def reset(self, suite, task, index, seed, sha256, prompt, arm=None):
        if self.key != (suite, task, arm):
            from libero.libero import benchmark, get_libero_path
            from libero.libero.envs import OffScreenRenderEnv

            if self.env is not None:
                self.env.close()
            b = benchmark.get_benchmark_dict()[suite]()
            t = b.get_task(task)
            self.states = np.asarray(b.get_task_init_states(task))
            assert hashlib.sha256(self.states.tobytes()).hexdigest() == sha256
            assert prompt == t.language, (prompt, t.language)
            self.env = OffScreenRenderEnv(
                bddl_file_name=str(Path(get_libero_path("bddl_files")) / t.problem_folder / t.bddl_file),
                camera_heights=self.resolution,
                camera_widths=self.resolution,
                hard_reset=True,
            )
            self.key = (suite, task, arm)
        self.env.seed(seed)
        if self.sparse and getattr(self, "previous", None) is self.env:
            self.cameras(True)
        self.env.reset()
        if self.sparse:
            self.previous = self.env
            self.real = {k: self.env.env._observables[k]._sensor for k in self.names}
            self.blank = np.zeros((self.resolution, self.resolution, 3), dtype=np.uint8)
            self.cameras(False)
        self.env.set_init_state(self.states[index])
        for i in range(10):
            if self.sparse and i == 9:
                self.cameras(True)
            obs, _, _, _ = self.env.step([0.0] * 6 + [-1.0])
        self.steps = 0
        self.success = False
        self.tracker = None
        self.motion = None
        return self.observe(obs)

    def step(self, actions):
        assert len(actions) and not self.success
        for i, action in enumerate(actions):
            if self.sparse and i == len(actions) - 1:
                self.cameras(True)
            obs, _, done, _ = self.env.step(action)
            self.steps += 1
            if self.tracker is not None:
                self.tracker.observe(self.steps, bool(done))
            if self.motion is not None:
                self.motion.observe(self.steps, action)
            if done:
                self.success = True
                return None, self.steps, self.success
        return self.observe(obs)

    def close(self):
        if self.env is not None:
            self.env.close()


def worker(conn, res, sparse, worker_type=None):
    if worker_type is not None:
        env = worker_type(res, sparse)
    elif os.environ.get("SIM_BACKEND") == "industry":
        from studies.libero_shift.industry_worker import IndustryWorker

        env = IndustryWorker(res, sparse)
    elif os.environ.get("SIM_BACKEND") == "libero_x":
        from studies.libero_x.worker import XWorker

        env = XWorker(res, sparse)
    elif os.environ.get("SIM_BACKEND") in ("metaworld", "panda_gym"):
        if os.environ.get("VLA_POSE_ALL") == "1":
            from benchmarks.pose import PoseWorker

            env = PoseWorker(res, sparse)
        elif os.environ.get("VLA_WRIST") == "1":
            from benchmarks.wrist import JointWorker

            env = JointWorker(res, sparse)
        else:
            from benchmarks.worker import RandomWorker

            env = RandomWorker(res, sparse)
    else:
        env = Worker(res, sparse)
    try:
        while True:
            req = conn.recv()
            if req is None:
                break
            if req[0] == "reset":
                out = env.reset(*req[1:])
            elif req[0] == "step":
                out = env.step(req[1])
            else:
                raise ValueError(req[0])
            reply = (*out, env.tracker.result() if env.tracker is not None else None)
            if getattr(env, "motion", None) is not None:
                reply += (env.motion.result(),)
            conn.send(reply)
    except EOFError:
        pass
    except Exception:
        conn.send(traceback.format_exc())
    finally:
        env.close()
        conn.close()


def serve(fd, n, res, sparse, *, worker_type=None):
    if os.environ.get("SIM_BACKEND") not in ("metaworld", "panda_gym"):
        import importlib

        importlib.import_module("torch")
        importlib.import_module("scipy")
    ctx = mp.get_context(os.environ.get("SIM_CONTEXT", "fork"))
    control = Connection(fd)
    pipes = []
    procs = []
    try:
        for i in range(n):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=worker, args=(child, res, sparse, worker_type))
            p.start()
            child.close()
            pipes.append(parent)
            procs.append(p)
        control.send("ready")
        while True:
            reqs = control.recv()
            if reqs is None:
                break
            for i, req in reqs.items():
                pipes[i].send(req)
            results = {i: pipes[i].recv() for i in reqs}
            control.send(results)
    except EOFError:
        pass
    except Exception:
        control.send(traceback.format_exc())
    finally:
        for pipe in pipes:
            try:
                pipe.send(None)
            except (OSError, EOFError):
                pass
            pipe.close()
        for p in procs:
            p.join(15)
            if p.is_alive():
                p.terminate()
                p.join()
        control.close()


class Pool:
    def __init__(self, n, res=256, sparse=True, *, script=__file__):
        self.n, self.res = n, res
        self.tracks = {}
        self.motion = {}
        self.pipe, child = mp.Pipe()
        fd = child.fileno()
        env = dict(os.environ)
        env["PYTHONPATH"] = os.environ.get("SIM_PYTHONPATH", os.environ.get("PYTHONPATH", ""))
        env["CUDA_VISIBLE_DEVICES"] = os.environ.get("SIM_CUDA_VISIBLE_DEVICES", "0")
        cmd = [os.environ["SIM"], str(Path(script).resolve()), str(fd), str(n), str(res), str(int(sparse))]
        self.proc = subprocess.Popen(cmd, pass_fds=(fd,), env=env)
        child.close()

    def ready(self):
        if not self.pipe.poll(360):
            raise TimeoutError("LIBERO startup")
        result = self.pipe.recv()
        if result != "ready":
            raise RuntimeError(result)

    def call(self, reqs):
        self.pipe.send(reqs)
        if not self.pipe.poll(180):
            raise TimeoutError("LIBERO workers")
        results = self.pipe.recv()
        if isinstance(results, str):
            raise RuntimeError(results)
        out = {}
        for i, reply in results.items():
            if isinstance(reply, str):
                raise RuntimeError(reply)
            buf, steps, success, track = reply[:4]
            if len(reply) > 4:
                self.motion[i] = reply[4]
            self.tracks[i] = track
            rgb = (
                np.frombuffer(buf, np.uint8).reshape((2, self.res, self.res, 3)) if buf is not None else None
            )
            out[i] = (rgb, steps, success)
        return out

    def close(self):
        try:
            self.pipe.send(None)
        except (BrokenPipeError, OSError):
            pass
        self.pipe.close()
        try:
            self.proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait()

    def __enter__(self):
        self.ready()
        return self

    def __exit__(self, *args):
        self.close()


def reset_msg(meta, idx, seed):
    return (
        "reset",
        meta["suite"],
        meta["task"],
        idx,
        seed,
        meta["states_sha256"],
        meta.get("expected_language", meta["prompt"]),
    )


if __name__ == "__main__":
    serve(*map(int, sys.argv[1:]))
