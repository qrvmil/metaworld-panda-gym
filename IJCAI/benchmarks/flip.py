"""One scripted support demonstration for qrvmil's HeldOut(6), revision 44cada88.

Only the demonstration planner uses privileged observations. The caller collects
native observations by replaying the returned actions in its untouched client.
"""

from contextlib import closing, contextmanager

import numpy as np

MAX_ATTEMPTS = 32


def _action(xyz, grip):
    return np.array([*xyz, 0, 0, 0, grip], dtype=np.float32)


def _candidate(client, rng):
    xy = client.obs["observation"][7:9] + rng.uniform([-0.012, -0.004], [0.012, 0.004])
    pinch_height = rng.uniform(0.020, 0.037)
    for z, count, grip in ((0.08, 13, 1), (pinch_height, 6, 1), (pinch_height, 2, -1), (0.18, 8, -1)):
        target = np.r_[xy, z]
        for _ in range(count):
            delta = target - client.obs["observation"][:3]
            if grip > 0 and np.linalg.norm(delta) < 0.003:
                break
            yield _action(np.clip(22 * delta, -0.65, 0.65), grip)
    nudge = [rng.uniform(-0.6, 0.6), rng.choice([-1, 1]) * rng.uniform(0.5, 1), rng.uniform(-0.5, 0.5)]
    for _ in range(2):
        yield _action(nudge, 1)
    while True:
        yield _action((0, 0, 0), 1)


@contextmanager
def _fresh_client(scene):
    state = np.random.get_state()
    try:
        planner = type(scene)(6)
    finally:
        np.random.set_state(state)
    with closing(planner):
        yield planner


def flip_actions(scene, seed: int) -> np.ndarray | None:
    """Plan after scene.reset(seed). Return the first suitable successful prefix.

    Require a lift of at least 4 cm and a net rotation of at least 45 degrees.
    These are demonstration selection criteria only. The terminal signal is
    always that of the unmodified HeldOut.step, even if the cube is airborne.
    """
    if scene.task != 6 or scene.name != "PandaFlip-v3":
        raise ValueError("Expected the reference PandaFlip HeldOut(6) client")
    seed = int(seed)
    rng = np.random.default_rng(seed)
    for attempt in range(MAX_ATTEMPTS):
        with _fresh_client(scene) as planner:
            planner.reset(seed)
            if attempt == 0:
                if any(not np.array_equal(v, scene.obs[k]) for k, v in planner.obs.items()):
                    raise ValueError("The supplied scene must be freshly reset with this seed")
                start_q = planner.obs["achieved_goal"].copy()
                start_z = planner.obs["observation"][9]
                task = planner.env.task
                if task.is_success(start_q, task.get_goal()):
                    return None
            peak = start_z
            actions = []
            for _, action in zip(range(planner.horizon), _candidate(planner, rng)):
                actions.append(action)
                success = planner.step(action)
                z = planner.obs["observation"][9]
                peak = max(peak, z)
                if z < 0:
                    break
                if success:
                    similarity = abs(np.dot(start_q, planner.obs["achieved_goal"]))
                    if peak >= start_z + 0.04 and similarity <= np.cos(np.pi / 8):
                        return np.stack(actions)
                    break
    return None
