"""One source of truth for raw LIBERO splits, image orientation, support size and matched starts."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch

SUPPORT = (1, 4, 7)


def row(task, suite):
    if suite == "libero_object":
        obj = {0: "alphabet_soup", 3: "bbq_sauce", 4: "ketchup"}[task]
        return f"pick_up_the_{obj}_and_place_it_in_the_basket"
    if suite != "libero_90":
        raise ValueError(suite)
    return json.loads(Path(__file__).with_name("libero90.json").read_text())[str(task)]


def split(n):
    count = min(40, round(0.8 * n))
    assert n >= 25 and count > max(SUPPORT)
    ids = sorted(set(range(count)) - set(SUPPORT))
    return list(SUPPORT) + np.random.default_rng(20261226).permutation(ids).tolist(), list(range(count, n))


def resample(array, n=64):
    x = np.linspace(0, len(array) - 1, n)
    return np.stack([np.interp(x, np.arange(len(array)), col) for col in array.T], axis=1)


def diversity(xyz, acts):
    a, b = np.triu_indices(len(xyz), 1)
    xyz = np.stack([resample(v) for v in xyz])
    acts = np.stack([resample(v) for v in acts])
    distances = np.linalg.norm(xyz[a] - xyz[b], axis=-1).mean(1)
    return dict(
        pairs=len(a),
        exactly_equal=np.equal(acts[a], acts[b]).all((1, 2)).sum().item(),
        eef_path_cm_p10_median_p90=(100 * np.quantile(distances, [0.1, 0.5, 0.9])).tolist(),
        action_translation_rms_median=float(
            np.median(np.mean((acts[a, :, :3] - acts[b, :, :3]) ** 2, axis=(1, 2)) ** 0.5)
        ),
        gripper_disagreement=float(np.mean(np.sign(acts[a, :, -1]) != np.sign(acts[b, :, -1]))),
    )


def demo_indices(n, cap):
    if cap == 0 or n <= cap:
        return np.arange(n)
    return np.rint(np.linspace(0, n - 1, cap)).astype(int)


def prepare(task, suite, frames, raw, init, dest, support_only=None, *, held_out=False):
    t0 = time.perf_counter()
    name = row(task, suite)
    prompt = (
        name.split("SCENE", 1)[1].split("_", 1)[1].replace("_", " ")
        if "SCENE" in name
        else name.replace("_", " ")
    )
    d = dest / f"{suite}-{task}"
    d.mkdir(exist_ok=True, parents=True)
    file = raw / suite / (name + "_demo.hdf5")
    states_file = init / suite / (name + ".pruned_init")
    with torch.serialization.safe_globals(
        [
            np.core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype(np.float64)),
            type(np.dtype(np.float32)),
        ]
    ):
        states = np.asarray(torch.load(states_file, map_location="cpu", weights_only=True))
    xyz, acts, firsts, ids, steps, chunks, offsets = [], [], [], [], [], [], []
    with h5py.File(file, "r") as f:
        data = f["data"]
        all_ids = sorted([int(k.split("_")[1]) for k in data.keys()])
        assert all_ids == list(range(len(all_ids))), all_ids
        train, val = split(len(all_ids))
        if support_only is not None:
            assert support_only in train
            train = [support_only]
        lengths = [len(data[f"demo_{i}/actions"]) for i in all_ids]
        total = sum(len(demo_indices(lengths[i], frames)) for i in train)
        dst = np.lib.format.open_memmap(
            d / "images.partial", mode="w+", dtype="u1", shape=(total, 2, 128, 128, 3)
        )
        cursor = 0
        for i in all_ids:
            firsts.append(data[f"demo_{i}/states"][0])
            if i not in train:
                continue
            demo = data[f"demo_{i}"]
            ob = demo["obs"]
            a = demo["actions"][:].astype("f4")
            assert a.shape == (lengths[i], 7) and np.isfinite(a).all()
            xyz.append(ob["ee_pos"][:])
            acts.append(a)
            sub = demo_indices(len(a), frames)
            sl = slice(cursor, cursor + len(sub))
            for cam, key in enumerate(("agentview_rgb", "eye_in_hand_rgb")):
                dst[sl, cam] = ob[key][:][sub, ::-1, ::-1, :]
            ids.extend([i] * len(sub))
            steps.extend(sub)
            offsets.append(dict(demo=i, start=cursor, size=len(sub)))
            chunks.append(a[np.minimum(sub[:, None] + np.arange(10), len(a) - 1)])
            cursor += len(sub)
        assert cursor == len(dst)
        dst.flush()
        del dst
    (d / "images.partial").replace(d / "images.npy")
    np.savez(
        d / "arrays.npz",
        ids=np.array(ids),
        steps=np.array(steps),
        chunks=np.concatenate(chunks),
        actions=np.concatenate(acts),
    )
    firsts = np.asarray(firsts)
    assert states.ndim == 2 and states.shape[1] == firsts.shape[1]
    matches = np.all(np.abs(states[:, None, 1:] - firsts[None, :, 1:]) < 1e-6, -1).any(-1)
    indices = np.flatnonzero(~matches)
    assert len(indices) >= 20
    meta = dict(
        task=task,
        suite=suite,
        name=name,
        prompt=prompt,
        raw=str(file),
        train=train,
        validation=val,
        lengths=lengths,
        offsets=offsets,
        frames_per_demo=frames,
        n=cursor,
        starts=indices.tolist(),
        excluded=np.flatnonzero(matches).tolist(),
        states_sha256=hashlib.sha256(states.tobytes()).hexdigest(),
        diversity=diversity(xyz, acts) if len(acts) > 1 else None,
        seconds=round(time.perf_counter() - t0, 3),
    )
    meta["split"] = "unseen" if held_out or support_only is not None else "pretrain"
    if support_only is not None:
        meta["support_only"] = support_only
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    print(
        task,
        prompt,
        "train",
        len(train),
        "val",
        len(val),
        "frames",
        cursor,
        "starts",
        len(indices),
        "seconds",
        meta["seconds"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True, help="Contains libero_90/<task>_demo.hdf5")
    p.add_argument("--init", type=Path, required=True, help="LIBERO init_files directory")
    args = p.parse_args()
    cfg = json.loads(args.experiment.read_text())
    suite = cfg["suite"]
    for tid in cfg["pretrain"] + cfg["unseen"]:
        seen = tid in cfg["pretrain"]
        target = Path("data") / f"{suite}-{tid}" / "meta.json"
        if target.is_file():
            meta = json.loads(target.read_text())
            if (
                meta["task"] != tid
                or meta["frames_per_demo"] != 0
                or meta["split"] != ("pretrain" if seen else "unseen")
                or (not seen and meta["train"] != [1])
            ):
                raise ValueError(f"Different source or demo split in {target}")
            continue
        prepare(tid, suite, 0, args.raw, args.init, Path("data"), support_only=None if seen else 1)
