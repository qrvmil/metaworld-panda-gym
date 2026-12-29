"""Recollect the original Panda training starts through the same IK bridge as the policy."""

import multiprocessing
import os
from contextlib import closing

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.pose import PoseScene
from benchmarks.prepare import capture
from benchmarks.protocol import canonical, digest, require
from benchmarks.scene import Scene, native, observe
from benchmarks.wrist import RADIANS


def expert(env, speed):
    """The scripted expert can request the downward orientation. The controller never enforces it."""
    down = Rotation.from_quat([1, 0, 0, 0])
    for action in native.Scene.panda_demo(env):
        action[:3] *= speed
        action[3:6] = (down * env.wrist().inv()).as_rotvec() / RADIANS
        yield action.clip(-1, 1)


def candidate(job):
    tid, part, index = job
    with closing(Scene("panda_gym", tid)) as source:
        _, rec = capture(source, "panda_gym", tid, part, index)
    require(not rec["info"]["initial_success"], ("Trivial training scene", rec["seed"]))
    attempts = []
    for speed in (1.0, 1.25):
        with closing(PoseScene(rec)) as env:
            states, poses, controls = [env.trace()], [], []
            for _, pose in zip(range(env.horizon), expert(env, speed)):
                poses.append(pose)
                controls.append(env.command(pose))
                env.step(controls[-1])
                states.append(env.trace())
                if env.success:
                    break
            ok = env.success and env.n >= 8
            attempts.append(
                dict(
                    seed=rec["seed"],
                    condition=rec["condition"],
                    speed=speed,
                    steps=env.n,
                    reason="accepted" if ok else "failed",
                )
            )
            if ok:
                turn = env.turn
                break
    else:
        raise ValueError(("Could not reproduce the requested training start", tid, rec["seed"]))
    actions, native_actions = np.stack(poses), np.stack(controls)
    require(
        actions.dtype == np.float32
        and actions.shape == (len(poses), 7)
        and np.isfinite(actions).all()
        and np.abs(actions).max() <= 1
        and np.any(actions[:, 3:6]),
        "Invalid pose demonstration",
    )
    if tid < 3:
        require(not actions[:, 6].any() and native_actions.shape[1] == 7, "Blocked gripper")
    else:
        require(
            native_actions.shape[1] == 8 and np.array_equal(actions[:, 6], native_actions[:, 7]), "Gripper"
        )
    with closing(PoseScene(rec)) as check:
        frames = []
        require(np.array_equal(check.trace(), states[0]), "Changed initial pose")
        for i, pose in enumerate(actions):
            frames.append(observe(check))
            cmd = check.command(pose)
            require(np.array_equal(cmd, controls[i]), ("Changed joint command", tid, rec["seed"], i))
            check.step(cmd)
            require(np.array_equal(check.trace(), states[i + 1]), ("Changed state", tid, rec["seed"], i))
            require(check.success == (i == len(actions) - 1), "Changed terminal step")
        require(digest(frames[0].tobytes()) == rec["rgb"] and check.turn == turn, "Changed rollout")
    rec.update(
        teacher="native_with_pose_feedback",
        speed=speed,
        raw_sha=digest(native_actions.tobytes()),
        clipped=0,
        wrist_rotation_rad=turn,
    )
    return np.stack(frames), actions, rec, attempts


def pose_sources(tid, count, probe, audit):
    workers = min(count, int(os.environ.get("PANDA_DEMO_WORKERS", "4")))
    require(1 <= workers <= 8, "Choose 1 to 8 generation workers")
    part = "probe" if probe else "demo"
    jobs = [(tid, part, i) for i in range(count)]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for i, (frames, actions, rec, attempts) in enumerate(pool.imap(candidate, jobs)):
            for row in attempts:
                audit.write(canonical(row) + b"\n")
            audit.flush()
            print("Verified pose", tid, i + 1, rec["seed"], len(actions), rec["speed"], flush=True)
            yield frames, actions, rec
