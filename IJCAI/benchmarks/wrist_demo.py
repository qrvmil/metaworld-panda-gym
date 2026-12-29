"""Record and verify an in-hand rotation on the same training start as the fixed-wrist demonstration."""

import json
from contextlib import closing
from pathlib import Path

import numpy as np

from benchmarks.prepare import windows
from benchmarks.protocol import UNSEEN, digest, file_sha, put, require
from benchmarks.scene import observe
from benchmarks.wrist import ENV, HORIZON, Scene, expert, joint_command

OUT = Path("data/wrist_demo")
META = json.loads(Path("data/panda_gym-5/meta.json").read_text())
DEMO = META["demo_records"][0]
SEED = DEMO["seed"]


def prepare(source, demo, output):
    meta = json.loads((source / "meta.json").read_text())
    card = json.loads((demo / "demo.json").read_text())
    require(file_sha(demo / "demo.npz") == card["demo_sha256"], "Demo checksum")
    with np.load(demo / "demo.npz", allow_pickle=False) as data:
        images, actions, joints = (data[key] for key in ("images", "actions", "joints"))
    n = len(actions)
    require(card["env"] == "PandaFlipJoints-v3" and card["n"] == n, "Wrong demo")
    require(images.shape == (n, 2, 256, 256, 3) and images.dtype == np.uint8, "Views")
    require(
        actions.shape == (n, 7)
        and joints.shape == (n, 8)
        and np.isfinite(actions).all()
        and np.abs(actions).max() <= 1
        and np.any(actions[:, 3:6]),
        "Pose actions",
    )
    ref = meta["demo_records"][0]
    require(
        card["prompt"] == meta["prompt"]
        and ref["seed"] == card["seed"]
        and ref["rgb"] == digest(images[0].tobytes()) == card["scene_sha256"],
        "Training scene",
    )
    for record in meta["eval_records"]:
        require(all(ref[k] != record[k] for k in ("seed", "rgb", "condition")), "Split overlap")
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "images.npy", images, allow_pickle=False)
    np.savez(
        output / "arrays.npz",
        ids=np.ones(n, dtype=np.int64),
        steps=np.arange(n),
        actions=actions,
        chunks=windows(actions),
    )
    record = {k: ref[k] for k in ("seed", "info", "condition", "rgb", "id")}
    record.update(
        steps=n,
        success=True,
        teacher=card["planner"],
        raw_sha=digest(joints.tobytes()),
        images_sha=digest(images.tobytes()),
        actions_sha=digest(actions.tobytes()),
    )
    meta.update(
        train=[1],
        validation=[],
        n=n,
        lengths=[n],
        name=card["env"],
        support_only=1,
        split="unseen",
        demo_records=[record],
        attempts=1,
        controller=card,
        hashes={k: file_sha(output / k) for k in ("images.npy", "arrays.npz")},
    )
    meta["collector_sha"] = card["generator"]
    meta["codec_sha"] = card["generator"]
    put(output / "meta.json", meta)
    print("verified training frames", n, "disjoint test starts", len(meta["starts"]))


def collect():
    rgb, cart, joints = [], [], []
    with closing(Scene(DEMO)) as scene:
        states = [scene.trace()]
        for action in expert(scene):
            rgb.append(observe(scene))
            cart.append(action)
            joints.append(joint_command(scene, action))
            scene.step(joints[-1])
            states.append(scene.trace())
            if scene.success:
                break
        require(scene.success and scene.n <= HORIZON, "No success")
        require(scene.contact() == 2 and scene.xyz()[2] > 0.06, "No held object")
        require(digest(rgb[0].tobytes()) == DEMO["rgb"], "Initial camera mismatch")
        return dict(
            images=np.stack(rgb), actions=np.stack(cart), joints=np.stack(joints), terminal=observe(scene)
        ), states


def verify(dataset, states, mode):
    with closing(Scene(DEMO)) as scene:
        require(scene.trace() == states[0], "Fresh reset")
        for t in range(len(dataset["actions"])):
            require(np.array_equal(observe(scene), dataset["images"][t]), ("Different image", mode, t))
            action = dataset["joints"][t]
            if mode == "pose":
                action = joint_command(scene, dataset["actions"][t])
                require(np.array_equal(action, dataset["joints"][t]), ("Adapter", t))
            scene.step(action)
            require(scene.trace() == states[t + 1], ("Physics", mode, t))
        require(scene.success and np.array_equal(observe(scene), dataset["terminal"]), "Terminal mismatch")
        print("Verified", mode, "steps", scene.n, flush=True)


def main():
    require(SEED == 1005000, "Controller scripted for the first training seed only")
    require(SEED not in [r["seed"] for r in META["eval_records"]], "Test sample")
    OUT.mkdir(exist_ok=True, parents=True)
    records, states = collect()
    n = len(states) - 1
    print("Collected", n, states[-1]["error_deg"], states[-1]["fingers"], flush=True)
    path = OUT / "demo.npz"
    np.savez_compressed(path, **records)
    with np.load(path, allow_pickle=False) as archive:
        decoded = {k: archive[k] for k in archive.files}
    require(
        decoded["images"].shape == (n, 2, 256, 256, 3)
        and decoded["images"].dtype == np.uint8
        and decoded["actions"].shape == (n, 7)
        and decoded["joints"].shape == (n, 8),
        "Layout",
    )
    for mode in ("native", "pose"):
        verify(decoded, states, mode)
    put(OUT / "trace.json", states)
    meta = dict(
        env=ENV,
        seed=SEED,
        n=n,
        horizon=HORIZON,
        frames="overview, wrist, before command",
        demo_sha256=file_sha(path),
        generator=file_sha(Path(__file__)),
        scene_sha256=DEMO["rgb"],
        goals=DEMO["info"]["goal"],
        prompt=META["prompt"],
        planner="script, this training scene only",
        commands="world XYZ increments, world rotation vector, gripper. Translation x0.05 m, rotation x0.2 rad",
        native="7 normalized joint increments and grip",
        model_training=False,
        benchmark_sr=False,
        initial_error_deg=states[0]["error_deg"],
        final_error_deg=states[-1]["error_deg"],
        final_height_cm=states[-1]["cube"][2] * 100,
        both_fingers_at_success=states[-1]["fingers"] == 2,
        replay="both paths exact: RGB, robot and object states, outcome, all actions",
    )
    put(OUT / "demo.json", meta)
    print("VERIFIED-JOINT-DEMO", n, meta["final_height_cm"], meta["final_error_deg"])


if __name__ == "__main__":
    main()
    root = Path("data/wrist")
    prepare(Path("data/panda_gym-5"), OUT, root / "panda_gym-5")
    for tid in UNSEEN["panda_gym"]:
        if tid != 5:
            source = Path("data") / f"panda_gym-{tid}"
            target = root / source.name
            if target.is_symlink() and target.resolve() == source.resolve():
                continue
            target.symlink_to(Path("..") / source.name, target_is_directory=True)
