"""Adapt the qrvmil HDF5 demonstrations, generate one held-out example and bind the official test starts."""

import argparse
import json
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np

from benchmarks.protocol import (
    DEMO_COUNT,
    NATIVE_TRAIN,
    PANEL,
    PLAN,
    POSE_ALL,
    REFERENCE,
    RESOLUTION,
    SCENE_FILE,
    SOURCES,
    SPECS,
    TRIALS,
    UNSEEN,
    VERSION,
    WRIST_SOURCE,
    canonical,
    check_images,
    condition_id,
    digest,
    file_sha,
    put,
    require,
    split,
    start_seed,
)
from benchmarks.scene import Scene, observe, teacher

HERE = Path(__file__).parent


def provenance(tid):
    files = ("prepare.py", "scene.py", "protocol.py")
    if SPECS[tid]["name"] == "PandaFlip-v3":
        files += ("wrist.py", "wrist_pretrain.py") if WRIST_SOURCE else ("flip.py",)
    if POSE_ALL:
        files += ("pose.py", "pose_demos.py", "wrist.py", "worker.py")
    return {f: file_sha(HERE / f) for f in files}


def capture(env, suite, tid, part, index):
    seed = start_seed(suite, tid, part, index)
    images, info = env.reset(seed)
    check_images(images)
    require((info["task"], info["seed"], info["horizon"]) == (tid, seed, env.horizon), info)
    return images, dict(seed=seed, info=info, condition=condition_id(info), rgb=digest(images.tobytes()))


def windows(action):
    n = len(action)
    require(n > 0 and action.shape == (n, 7), "Empty or invalid trajectory")
    return action[np.minimum(np.arange(n)[:, None] + np.arange(10), n - 1)]


def validate_inputs(suite, tids, probe, *, audit_rgb=False):
    by_part = {"demo": [], "eval": []}
    fingerprints = {}
    for tid in tids:
        directory = Path("data") / f"{suite}-{tid}"
        meta = json.loads((directory / "meta.json").read_text())
        require(meta["setup_only"] == probe and meta["plan_sha"] == file_sha(PANEL), directory)
        by_part["demo"].extend(meta["demo_records"])
        by_part["eval"].extend(meta["eval_records"])
        fingerprints[tid] = file_sha(directory / "meta.json")
    for field in ("seed", "condition", "rgb"):
        a, b = [{r[field] for r in rows} for rows in by_part.values()]
        if field == "rgb" and audit_rgb:
            from benchmarks.protocol import REFERENCE

            require(bool(REFERENCE), "Only for fixed reference seeds")
            print("Cross-split image matches", len(a & b), "distinct RGB pairs", flush=True)
        else:
            require(not a & b, ("Cross-split collision", field))
    put(
        Path("data") / f"{suite}-manifest.json",
        dict(
            suite=suite,
            plan=file_sha(PANEL),
            tasks=fingerprints,
            setup_only=probe,
            demos=len(by_part["demo"]),
            eval_starts=len(by_part["eval"]),
            runtime=sys.version.split()[0],
            numpy=np.__version__,
        ),
    )


def checked_actions(raw):
    raw = np.asarray(raw)
    require(
        raw.dtype == np.float32
        and raw.ndim == 2
        and raw.shape[1] == 7
        and np.isfinite(raw).all()
        and (raw[:, 3:6] == 0).all(),
        "Bad action tensor",
    )
    cmd = raw.clip(-1, 1)
    return cmd, dict(raw_sha=digest(raw.tobytes()), clipped=int((cmd != raw).sum()))


def sources(suite, tid, env, attempt):
    import h5py

    index = NATIVE_TRAIN[suite].index(tid)
    spec = SPECS[tid]
    folder = Path("original/data") / spec["native"] / str(index)
    archive = folder / "demos.h5"
    m = json.loads((folder / "manifest.json").read_text())
    require(
        m["task"] == index
        and m["suite"] == spec["native"]
        and m["name"] == spec["name"]
        and m["prompt"] == spec["prompt"]
        and m["horizon"] == spec["horizon"]
        and m["sim_sha"] == PLAN["sha256"]["sims.py"]
        and m["collect_sha"] == PLAN["sha256"]["collect.py"]
        and m["data_sha"] == file_sha(archive),
        "HDF5 provenance",
    )
    seeds = [s for s, reason in m["attempts"] if reason == "accepted"]
    require(
        seeds == spec["train_seeds"] and len(seeds) == DEMO_COUNT, (spec["name"], "Train seed drift", seeds)
    )
    for seed, reason in m["attempts"]:
        attempt.write(canonical(dict(seed=seed, reason=reason)) + b"\n")
    with h5py.File(archive, "r") as f:
        require(len(f) == DEMO_COUNT, "Wrong number of demonstrations")
        for i, seed in enumerate(seeds):
            first, record = capture(env, suite, tid, "demo", i)
            group = f[str(i)]
            require(
                m["starts"][i] == record["info"]["reference_state"] and record["seed"] == seed,
                (spec["name"], seed, "State differs"),
            )
            actions, clip = checked_actions(group["actions"][:])
            frames = np.stack([group["full_image"][:], group["wrist_image"][:]], axis=1)
            require(
                digest(frames[0].tobytes()) == record["info"]["native_first_rgb"]
                and len(frames) == len(actions) == m["lengths"][i]
                and len(actions) >= 8,
                (spec["name"], seed, "First frame differs"),
            )
            if suite == "metaworld" and PLAN[suite]["first_image"] == "forward_on_copy":
                frames[0] = first
            require(not record["info"]["initial_success"], (spec["name"], seed, "Initial success in train"))
            record.update(
                clip, reference_hdf5=m["data_sha"], reference_manifest=file_sha(folder / "manifest.json")
            )
            yield frames, actions, record


def one_demo(suite, tid, env, part, index):
    _, rec = capture(env, suite, tid, part, index)
    if rec["info"]["initial_success"]:
        return rec, None, "initial_success"
    actions = []
    for _, action in zip(range(env.horizon), teacher(env.client, rec["seed"])):
        actions.append(action)
        if env.client.step(action):
            break
    else:
        return rec, None, "failed"
    if len(actions) < 8:
        return rec, None, "short"
    actions, clip = checked_actions(np.stack(actions))
    with closing(Scene(suite, tid)) as replay:
        first, check = capture(replay, suite, tid, part, index)
        require(check == rec, "Expert reset mismatch")
        images = []
        for j, action in enumerate(actions):
            images.append(first if j == 0 else observe(replay.client))
            if replay.client.step(action) != (j == len(actions) - 1):
                return rec, None, "nonrepeat"
    rec.update(
        clip,
        teacher="flip_planner" if tid == 5 else "native",
        expert_goal_restored=env.env_id in ("push-v3", "pick-place-v3"),
    )
    return rec, (np.stack(images), actions), "accepted"


def generated(suite, tid, env, count, probe, attempt):
    used = 0
    candidates = 1000 if suite == "metaworld" and tid == 110 and count == DEMO_COUNT else 100
    for i in range(candidates):
        rec, result, why = one_demo(suite, tid, env, "probe" if probe else "demo", i)
        attempt.write(canonical(dict(seed=rec["seed"], condition=rec["condition"], reason=why)) + b"\n")
        attempt.flush()
        if result is None:
            continue
        yield result[0], result[1], rec
        used += 1
        if used == count:
            return
    raise RuntimeError(f"No valid demonstration within the fixed candidate range for {tid}")


def collect(suite, tid, probe=False):
    role = split(suite, tid)
    count = (2 if probe else DEMO_COUNT) if role == "pretrain" else 1
    n_eval = 2 if probe else TRIALS
    name = f"{suite}-{tid}"
    final = Path("data") / name
    tags = dict(
        protocol=VERSION,
        plan_sha=file_sha(PANEL),
        suite=suite,
        task=tid,
        split=role,
        reference=REFERENCE,
        qr_code=provenance(tid),
        group=SPECS[tid].get("group", role) if role == "unseen" else role,
        scene_sha=file_sha(HERE / SCENE_FILE[suite]),
        collector_sha=file_sha(__file__),
        codec_sha=file_sha(HERE / "protocol.py"),
        setup_only=probe,
    )
    wrist_task = suite == "panda_gym" and tid == 5 and WRIST_SOURCE
    if wrist_task:
        tags["controller"] = "PandaFlipJoints-v3"
    if POSE_ALL:
        tags["controller"] = SPECS[tid]["name"].replace("-v3", "Joints-v3")
    if final.exists():
        m = json.loads((final / "meta.json").read_text())
        require(
            all(m.get(k) == v for k, v in tags.items())
            and len(m["train"]) == count
            and len(m["starts"]) == n_eval,
            f"Use a new data directory for a new protocol: {name}",
        )
        require(all(file_sha(final / k) == h for k, h in m["hashes"].items()), name)
        print("verified", name, "already prepared", flush=True)
        return
    work = Path("data") / f".{name}-{time.time_ns()}"
    work.mkdir(parents=True, exist_ok=False)
    t0 = time.monotonic()
    with closing(Scene(suite, tid)) as env:
        starts = [capture(env, suite, tid, "check" if probe else "eval", i)[1] for i in range(n_eval)]
        for field in ("seed", "condition"):
            require(len({x[field] for x in starts}) == n_eval, (name, field, "Duplicate reset"))
        records, accepted = [], []
        with (work / "attempts.jsonl").open("xb") as audit:
            if wrist_task:
                from benchmarks.wrist_pretrain import joint_sources

                stream = joint_sources(count, probe, audit)
            elif POSE_ALL:
                from benchmarks.pose_demos import pose_sources

                stream = pose_sources(tid, count, probe, audit)
            elif tid in NATIVE_TRAIN[suite] and not probe:
                stream = sources(suite, tid, env, audit)
            else:
                stream = generated(suite, tid, env, count, probe, audit)
            for frames, actions, rec in stream:
                require(
                    frames.shape == (len(actions), 2, RESOLUTION, RESOLUTION, 3)
                    and frames.dtype == np.uint8
                    and rec["rgb"] == digest(frames[0].tobytes()),
                    name,
                )
                rec.update(
                    success=True,
                    steps=len(actions),
                    id=len(records) + 1,
                    images_sha=digest(frames.tobytes()),
                    actions_sha=digest(actions.tobytes()),
                )
                np.save(work / f"part-{len(records)}.npy", frames, allow_pickle=False)
                records.append(rec)
                accepted.append(actions)
                if len(records) == count:
                    break
        require(len(accepted) == count, name)
        for field in ("seed", "condition"):
            identities = {r[field] for r in records}
            require(len(identities) == count and not identities & {r[field] for r in starts}, (name, field))
        require(
            len({r["info"]["reference_state"] for r in starts + records}) == n_eval + count,
            (name, "Repeated physical state"),
        )
        training_images = {r["rgb"] for r in records}
        collisions = [i for i, r in enumerate(starts) if r["rgb"] in training_images]
        repeats = [i for i, r in enumerate(starts) if sum(q["rgb"] == r["rgb"] for q in starts) > 1]
        lengths = [len(a) for a in accepted]
        total = sum(lengths)
        pixels = np.lib.format.open_memmap(
            work / "images.npy", mode="w+", dtype=np.uint8, shape=(total, 2, RESOLUTION, RESOLUTION, 3)
        )
        j = 0
        for i, n in enumerate(lengths):
            part = work / f"part-{i}.npy"
            pixels[j : j + n] = np.load(part, allow_pickle=False)
            j += n
            part.unlink()
        pixels.flush()
        del pixels
        ids = np.repeat(np.arange(1, count + 1), lengths)
        np.savez(
            work / "arrays.npz",
            ids=ids,
            steps=np.concatenate([np.arange(n) for n in lengths]),
            actions=np.concatenate(accepted),
            chunks=np.concatenate([windows(a) for a in accepted]),
        )
        hashes = {k: file_sha(work / k) for k in ("images.npy", "arrays.npz", "attempts.jsonl")}
        info = dict(
            **tags,
            name=env.env_id,
            prompt=SPECS[tid]["prompt"],
            train=list(range(1, count + 1)),
            train_rgb_overlap=collisions,
            repeated_eval_rgb=repeats,
            first_image=PLAN[suite]["first_image"],
            validation=[],
            support_only=1 if role == "unseen" else None,
            frames_per_demo=0,
            lengths=lengths,
            n=total,
            horizon=env.horizon,
            attempts=len((work / "attempts.jsonl").read_bytes().splitlines()),
            demo_records=records,
            starts=list(range(n_eval)),
            eval_records=starts,
            states_sha256=digest(canonical(starts)),
            hashes=hashes,
        )
        put(work / "meta.json", info)
        work.rename(final)
        print(
            "prepared",
            name,
            env.env_id,
            "demos",
            count,
            "first",
            records[0]["seed"],
            "attempts",
            info["attempts"],
            "frames",
            total,
            "starts",
            len(starts),
            "already met",
            sum(r["info"]["initial_success"] for r in starts),
            "clipped entries",
            sum(r["clipped"] for r in records),
            "sec",
            round(time.monotonic() - t0, 1),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("suite", choices=SOURCES)
    p.add_argument("--probe", action="store_true")
    p.add_argument("--tasks", type=int, nargs="+")
    a = p.parse_args()
    require(bool(REFERENCE) and PLAN["status"] == "fixed", "Pinned protocol required")
    entire = SOURCES[a.suite] + UNSEEN[a.suite]
    tasks = a.tasks or entire
    require(len(tasks) == len(set(tasks)) and set(tasks) <= set(entire), "Invalid task list")
    for tid in tasks:
        collect(a.suite, tid, a.probe)
    if tuple(tasks) == entire:
        validate_inputs(a.suite, tasks, a.probe, audit_rgb=True)
