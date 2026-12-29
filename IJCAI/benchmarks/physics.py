"""Fingerprints for paired robot states, controllers and scene geometry."""

import hashlib

import numpy as np


def numeric(obj, prefix=""):
    out = {}
    for k, v in vars(obj).items():
        if not isinstance(v, (np.ndarray, np.number, int, float, bool, list, tuple)):
            continue
        try:
            x = np.asarray(v)
        except (ValueError, TypeError):
            continue
        if x.dtype.kind in "biufc":
            assert np.isfinite(x).all(), k
            out[prefix + k] = x.copy()
    return out


def snapshot(w):
    s = w.env.sim
    robot = w.env.env.robots[0]
    model = {
        k: np.asarray(getattr(s.model, k)).copy()
        for k in (
            "body_pos",
            "body_quat",
            "body_mass",
            "body_inertia",
            "geom_pos",
            "geom_quat",
            "geom_size",
            "geom_friction",
            "cam_pos",
            "cam_quat",
            "cam_fovy",
            "actuator_gainprm",
            "actuator_biasprm",
            "actuator_ctrlrange",
            "jnt_range",
            "jnt_stiffness",
            "dof_damping",
        )
    }
    dynamic = {
        k: np.asarray(getattr(s.data, k)).copy()
        for k in ("qpos", "qvel", "qacc", "qacc_warmstart", "ctrl", "act", "qfrc_applied", "xfrc_applied")
    }
    dynamic.update(flattened=s.get_state().flatten().copy())
    ctrl = numeric(robot.controller)
    assert all(k in ctrl for k in ("initial_joint", "goal_pos", "goal_ori", "joint_pos", "joint_vel"))
    ctrl.update(numeric(robot.gripper, "gripper."))
    return dict(state=dynamic, model=model, controller=ctrl)


def bundle(arrays):
    h = hashlib.sha256()
    for k, x in sorted(arrays.items()):
        h.update(k.encode() + b"\0" + x.dtype.str.encode() + b"\0" + str(x.shape).encode() + b"\0")
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()
