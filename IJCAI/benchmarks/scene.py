"""Camera and action bridge to the pinned qrvmil simulators, with fresh Panda clients."""

import copy
import importlib.util

import numpy as np

from benchmarks.protocol import (
    NATIVE_TEST,
    NATIVE_TRAIN,
    PLAN,
    REF_DIR,
    REFERENCE,
    RESOLUTION,
    SPECS,
    check_images,
    digest,
    require,
)


def _import():
    require(REFERENCE, "Select the qrvmil config")
    spec = importlib.util.spec_from_file_location("qrvmil_sims", REF_DIR / "sims.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


native = _import()


def new_client(suite, tid):
    if tid in NATIVE_TRAIN[suite]:
        obj = native.Scene(SPECS[tid]["native"], NATIVE_TRAIN[suite].index(tid))
    else:
        offset = len(NATIVE_TEST["metaworld"]) if suite == "panda_gym" else 0
        obj = native.HeldOut(NATIVE_TEST[suite].index(tid) + offset)
    require(
        obj.name == SPECS[tid]["name"]
        and obj.prompt == SPECS[tid]["prompt"]
        and obj.horizon == SPECS[tid]["horizon"],
        "Environment parameters",
    )
    require(native.CONFIG[obj.suite]["resolution"] == RESOLUTION, "Native image size")
    return obj


def observe(client):
    img = client.observe()
    result = np.stack([img["full_image"], img["wrist_image"]])
    check_images(result)
    return result


class Scene:
    def __init__(self, suite, tid):
        self.suite = suite
        self.tid = tid
        self.horizon = SPECS[tid]["horizon"]
        self.env_id = SPECS[tid]["name"]
        self.client = None
        self.audit = None

    def layout(self, seed, fingerprint):
        c = self.client
        e = c.env
        if c.mw:
            import mujoco

            if self.audit is None:
                self.audit = new_client(self.suite, self.tid)
            require(self.audit.reset(seed) == fingerprint, "Non-reproducible physical reset")
            aux = self.audit.env
            mujoco.mj_forward(aux.model, aux.data)
            obs = self.audit.obs.copy()
            obs[:18] = aux._get_curr_obs_combined_no_goal()
            already = bool(aux.evaluate_state(obs, np.zeros(4, np.float32))[1]["success"])
            ee = obs[:3]
            objects = aux._get_pos_objects().reshape(-1, 3)
            goal = aux._target_pos
        else:
            obs = c.obs
            already = bool(e.task.is_success(obs["achieved_goal"], obs["desired_goal"]))
            ee = e.robot.get_ee_position()
            objects = np.asarray(
                [e.sim.get_base_position(key) for key in e.sim._bodies_idx if key.startswith("object")]
            ).reshape(-1, 3)
            goal = e.task.get_goal()
        return dict(
            task=self.tid,
            env_id=c.name,
            seed=int(seed),
            horizon=c.horizon,
            initial_success=already,
            ee=ee.tolist(),
            objects=objects.tolist(),
            goal=goal.tolist(),
            reference_state=fingerprint,
            dim=c.dim,
        )

    def reset(self, seed):
        if self.client is not None and not self.client.mw:
            self.client.close()
            self.client = None
        if self.client is None:
            self.client = new_client(self.suite, self.tid)
        self.env = self.client.env
        self.steps = 0
        self.done = False
        state = self.client.reset(seed)
        raw = observe(self.client)
        details = self.layout(seed, state)
        details["native_first_rgb"] = digest(raw.tobytes())
        if self.client.mw and PLAN[self.suite]["first_image"] == "forward_on_copy":
            raw = aligned_image(self)
        return raw, details

    def advance(self, action, render):
        require(not self.done and self.client is not None, "Inactive episode")
        action = np.asarray(action, np.float32)
        require(action.shape == (4,) and np.isfinite(action).all(), "Native action")
        a = native.encode(action[: self.client.dim])
        success = self.client.step(a)
        self.steps += 1
        self.done = success or self.steps == self.horizon
        rgb = observe(self.client) if render or self.done else None
        return rgb, success, self.done

    def step(self, action):
        return self.advance(action, True)

    def close(self):
        for c in (self.client, self.audit):
            if c is not None:
                c.close()
        self.client = self.audit = None


def teacher(client, seed):
    """Only for offline demonstrations. Policy workers never call this function."""
    if client.name == "PandaFlip-v3":
        from benchmarks.flip import flip_actions

        actions = flip_actions(client, seed)
        if actions is not None:
            yield from actions
    elif client.name in ("push-v3", "pick-place-v3"):
        while True:
            x = client.obs.copy()
            x[-3:] = client.env._target_pos
            yield native.encode(np.clip(client.expert.get_action(x), -1, 1))
    else:
        yield from client.demos()


def aligned_image(scene):
    """Recompute geometry on a copy, rendering with the original camera and model."""
    import mujoco

    active, audit = scene.client.env, scene.audit.env
    require(active is not audit and active.data.time == audit.data.time, "Shadow must not advance")
    for k in ("qpos", "qvel", "mocap_pos", "mocap_quat", "ctrl"):
        require(np.array_equal(getattr(active.data, k), getattr(audit.data, k)), k)
    require(np.array_equal(active._target_pos, audit._target_pos), "Wrong goal")
    render_data = copy.copy(active.data)
    mujoco.mj_forward(active.model, render_data)
    require(np.array_equal(render_data.site_xpos, audit.data.site_xpos), "Site mismatch")
    cams = native.CONFIG["mw"]["cameras"]
    renderer = scene.client.renderer
    pair = []
    for key in ("overview", "wrist"):
        renderer.update_scene(render_data, camera=cams[key])
        img = renderer.render().copy()
        if key == "overview" and cams["rotate_overview_180"]:
            img = img[::-1, ::-1]
        pair.append(img)
    return np.stack(pair)
