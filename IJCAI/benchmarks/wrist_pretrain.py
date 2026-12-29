"""Collect the first 50 successful in-hand Flip demonstrations in training seed order."""

import multiprocessing
import os
from contextlib import closing

import numpy as np

from benchmarks.prepare import capture
from benchmarks.protocol import canonical, digest, require
from benchmarks.scene import Scene as NativeScene
from benchmarks.scene import observe
from benchmarks.wrist import HORIZON, Scene, expert, joint_command


def candidate(item):
    part, index = item
    with closing(NativeScene("panda_gym", 5)) as native:
        _, rec = capture(native, "panda_gym", 5, part, index)
    if rec["info"]["initial_success"]:
        return rec, None, "initial_success"
    cart, joints = [], []
    with closing(Scene(rec)) as env:
        states = [env.trace()]
        start = env.wrist()
        for _, cmd in zip(range(HORIZON), expert(env)):
            cart.append(cmd)
            joints.append(joint_command(env, cmd))
            env.step(joints[-1])
            states.append(env.trace())
            if env.success:
                break
        if not env.success:
            return rec, None, "failed"
        if env.n < 8 or env.contact() != 2 or env.xyz()[2] <= 0.06:
            return rec, None, "not_held"
        turn = (env.wrist() * start.inv()).magnitude()
        if turn < 0.20:
            return rec, None, "little_rotation"
        terminal = env.trace()
    actions = np.stack(cart)
    native_actions = np.stack(joints)
    require(
        actions.shape == (len(cart), 7) and np.isfinite(actions).all() and np.abs(actions).max() <= 1,
        "Invalid pose",
    )
    require(native_actions.shape == (len(cart), 8) and np.any(actions[:, 3:6]), "Invalid wrist demo")
    with closing(Scene(rec)) as repeat:
        require(repeat.trace() == states[0], "Changed initial pose")
        frames = []
        for i, cmd in enumerate(actions):
            frames.append(observe(repeat))
            native_cmd = joint_command(repeat, cmd)
            require(
                np.array_equal(native_cmd, native_actions[i]),
                (
                    "Inverse kinematics changed",
                    rec["seed"],
                    i,
                    np.max(np.abs(native_cmd - native_actions[i])),
                ),
            )
            repeat.step(native_cmd)
            require(repeat.trace() == states[i + 1], ("Physics changed", rec["seed"], i))
            require(repeat.success == (i == len(actions) - 1), "Success changed")
        require(repeat.trace() == terminal and digest(frames[0].tobytes()) == rec["rgb"], "Replay drift")
    rec.update(
        teacher="in_hand_rotation",
        raw_sha=digest(native_actions.tobytes()),
        clipped=0,
        wrist_rotation_rad=float(turn),
        terminal_height=float(terminal["cube"][2]),
        final_error_deg=float(terminal["error_deg"]),
        terminal_fingers=terminal["fingers"],
    )
    return rec, (np.stack(frames), actions), "accepted"


def joint_sources(count, probe, attempt):
    workers = int(os.environ.get("PANDA_DEMO_WORKERS", "4"))
    require(1 <= workers <= 8, "Choose 1 to 8 generation workers")
    used = 0
    part = "probe" if probe else "demo"
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for i in range(0, 1000, workers):
            batch = [(part, j) for j in range(i, min(i + workers, 1000))]
            for rec, result, why in pool.map(candidate, batch):
                attempt.write(
                    canonical(dict(seed=rec["seed"], condition=rec["condition"], reason=why)) + b"\n"
                )
                attempt.flush()
                if result is None:
                    continue
                used += 1
                print(
                    "Verified Flip",
                    used,
                    "seed",
                    rec["seed"],
                    "steps",
                    len(result[1]),
                    "turn",
                    round(rec["wrist_rotation_rad"], 3),
                    flush=True,
                )
                yield result[0], result[1], rec
                if used == count:
                    return
    raise RuntimeError(f"Only {used} successful in-hand Flip demonstrations in the first 1000 seeds")
