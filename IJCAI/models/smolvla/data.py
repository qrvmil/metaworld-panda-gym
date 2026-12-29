"""Source-only SmolVLA state export and lazy 50-action chunks; no LeRobot imports."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

SOURCES = (46, 50, 51, 78, 81)


def panel_targets():
    path = os.environ.get("VLA_EXPERIMENT")
    if not path:
        return (48, 49, 52, 74, 28, 44, 70, 6)
    spec = json.loads(Path(path).read_text())
    ids = tuple(spec["unseen"])
    if (
        spec["suite"] != "libero_90"
        or tuple(spec["pretrain"]) != SOURCES
        or not ids
        or len(set(ids)) != len(ids)
        or set(ids) & set(SOURCES)
    ):
        raise ValueError("Invalid SmolVLA source or target panel")
    return ids


TARGETS = panel_targets()
HORIZON = 50
STATE_FIELDS = "ee_states[:6],gripper_states[:2]"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, values):
    Path(path).write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def validate_split(meta):
    task = meta["task"]
    need(meta["suite"] == "libero_90", "Only the fixed LIBERO-90 protocol is supported")
    train = meta["train"]
    need(len(train) == len(set(train)), "Duplicate training demonstrations")
    need(not set(train).intersection(meta["validation"]), "Training/validation overlap")
    if task in SOURCES:
        need(len(train) == 40 and set(train) == set(range(40)), "Sources require exactly train40")
    else:
        need(task in TARGETS and train == [1], "Targets require exactly demo_1")
    need(meta["frames_per_demo"] == 0, "Use allframes archives, without temporal subsampling")


def chunks(actions, row_action, episode_end, horizon=HORIZON):
    """Return raw 7D chunks and True-valid mask, repeating the last action as padding."""
    need(horizon > 0, "Invalid chunk horizon")
    actions = np.asarray(actions)
    rows = np.asarray(row_action, dtype=np.int64)
    ends = np.asarray(episode_end, dtype=np.int64)
    need(actions.ndim == 2 and actions.shape[1] == 7, "Expected raw 7D actions")
    need(rows.ndim == ends.ndim == 1 and rows.shape == ends.shape, "Invalid chunk indices")
    need(np.all((rows >= 0) & (rows < ends) & (ends <= len(actions))), "Invalid episode boundaries")
    positions = rows[:, None] + np.arange(horizon, dtype=np.int64)
    mask = positions < ends[:, None]
    return actions[np.minimum(positions, ends[:, None] - 1)], mask


def export_task(input_folder, output_folder, raw=None):
    """Audit selected HDF5 demos against the existing RGB/action archive, then export."""
    source, dest = Path(input_folder).resolve(), Path(output_folder).resolve()
    need(not dest.exists(), "Output exists; refusing to overwrite an experiment")
    meta = read(source / "meta.json")
    validate_split(meta)
    need(source.name == dest.name == f"libero_90-{meta['task']}", "Wrong task folder")
    raw = Path(raw or meta["raw"]).resolve()
    with np.load(source / "arrays.npz", allow_pickle=False) as archive:
        ids = np.asarray(archive["ids"], dtype=np.int64)
        steps = np.asarray(archive["steps"], dtype=np.int64)
        old_actions = np.asarray(archive["actions"], dtype=np.float32)
        old_chunks = np.asarray(archive["chunks"], dtype=np.float32)
    images = np.load(source / "images.npy", mmap_mode="r", allow_pickle=False)
    need(ids.ndim == steps.ndim == 1 and ids.shape == steps.shape, "Invalid frame index")
    need(len(ids) == len(images) == meta["n"] and len(ids) > 0, "Frame counts differ")
    need(set(ids.tolist()) == set(meta["train"]), "Archive contains a non-training demo")
    need(images.dtype == np.uint8 and images.shape[1:] == (2, 128, 128, 3), "Expected native128 camera pairs")
    need(old_chunks.shape == (len(ids), 10, 7), "Expected original 10-action chunks")
    state = np.empty((len(ids), 8), dtype=np.float32)
    row_action = np.empty(len(ids), dtype=np.int64)
    episode_end = np.empty(len(ids), dtype=np.int64)
    actions, witnesses, offset = [], {}, 0
    with h5py.File(raw, "r") as handle:
        for demo_id in sorted(set(meta["train"])):
            demo = handle[f"data/demo_{demo_id}"]
            action = np.asarray(demo["actions"], dtype=np.float32)
            ee = np.asarray(demo["obs/ee_states"], dtype=np.float32)
            grip = np.asarray(demo["obs/gripper_states"], dtype=np.float32)
            need(action.ndim == 2 and action.shape[1] == 7, "Invalid HDF5 actions")
            length = len(action)
            need(
                ee.shape == (length, 6) and grip.shape == (length, 2),
                "Expected ee_states6 and gripper_states2",
            )
            current_state = np.concatenate((ee, grip), axis=1)
            need(np.isfinite(action).all() and np.isfinite(current_state).all(), "Nonfinite demonstration")
            for key, expected in (("ee_pos", ee[:, :3]), ("ee_ori", ee[:, 3:])):
                if key in demo["obs"]:
                    need(
                        np.array_equal(np.asarray(demo[f"obs/{key}"], dtype=np.float32), expected),
                        "ee_states differs from " + key,
                    )
            rows = np.flatnonzero(ids == demo_id)
            selected = steps[rows]
            need(
                np.array_equal(selected, np.arange(length)),
                "Allframes rows must cover each demo once in order",
            )
            state[rows] = current_state[selected]
            row_action[rows] = offset + selected
            episode_end[rows] = offset + length
            expected_chunks, _ = chunks(action, selected, np.full(len(rows), length), horizon=10)
            need(
                np.array_equal(old_chunks[rows], expected_chunks), "Existing action chunks disagree with HDF5"
            )
            camera_hashes = []
            for camera, key in enumerate(("agentview_rgb", "eye_in_hand_rgb")):
                rgb = np.asarray(demo[f"obs/{key}"])
                need(rgb.dtype == np.uint8 and rgb.shape == (length, 128, 128, 3), "Invalid HDF5 RGB")
                oriented = rgb[:, ::-1, ::-1, :]
                need(
                    np.array_equal(images[rows, camera], oriented[selected]),
                    "Existing RGB differs from HDF5 rot180",
                )
                camera_hashes.append(array_sha(rgb))
            witnesses[str(demo_id)] = dict(
                length=length,
                actions_sha256=array_sha(action),
                state_sha256=array_sha(current_state),
                raw_rgb_sha256=camera_hashes,
            )
            actions.append(action)
            offset += length
    actions = np.concatenate(actions)
    need(np.array_equal(old_actions, actions), "Existing flat actions disagree with selected HDF5 demos")
    inputs = {name: sha(source / name) for name in ("meta.json", "arrays.npz", "images.npy")}
    dest.mkdir(parents=True)
    payload = dest / "data.npz"
    with payload.open("wb") as stream:
        np.savez_compressed(
            stream,
            state=state,
            actions=actions,
            ids=ids,
            steps=steps,
            row_action=row_action,
            episode_end=episode_end,
        )
    result = dict(
        meta,
        format="smolvla-state-v1",
        input_folder=str(source),
        raw=str(raw),
        horizon=HORIZON,
        state_fields=STATE_FIELDS,
        state_dim=8,
        action_dim=7,
        mask="True means within the demonstration; padded actions repeat its last action",
        input_sha256=inputs,
        selected_demos=witnesses,
        archive_sha256=sha(payload),
    )
    dump(dest / "meta.json", result)
    return result


class SmolTask:
    def __init__(self, folder, verify=True):
        self.path = Path(folder)
        self.meta = read(self.path / "meta.json")
        validate_split(self.meta)
        need(
            self.meta["format"] == "smolvla-state-v1" and self.meta["horizon"] == HORIZON,
            "Wrong SmolVLA archive format",
        )
        self.task = self.id = int(self.meta["task"])
        self.prompt = self.meta["prompt"]
        self.source = Path(self.meta["input_folder"])
        need(self.path.name == self.source.name == f"libero_90-{self.task}", "Task identity changed")
        if verify:
            need(
                sha(self.path / "data.npz") == self.meta["archive_sha256"], "SmolVLA archive checksum differs"
            )
            for name, digest in self.meta["input_sha256"].items():
                need(sha(self.source / name) == digest, "Input checksum differs: " + name)
        with np.load(self.path / "data.npz", allow_pickle=False) as archive:
            for key in ("state", "actions", "ids", "steps", "row_action", "episode_end"):
                setattr(self, key, archive[key])
        self.images = np.load(self.source / "images.npy", mmap_mode="r", allow_pickle=False)
        need(
            self.state.shape == (len(self.ids), 8) and len(self.images) == len(self.ids),
            "Wrong state/image dimensions",
        )
        need(set(self.ids.tolist()) == set(self.meta["train"]), "Demo selection changed")

    def __len__(self):
        return len(self.ids)

    def batch(self, indices, device="cpu", stats=None):
        indices = np.asarray(indices)
        need(
            indices.ndim == 1 and np.issubdtype(indices.dtype, np.integer),
            "Use a one-dimensional integer row list",
        )
        need(np.all((indices >= 0) & (indices < len(self))), "Batch row out of bounds")
        actions, mask = chunks(self.actions, self.row_action[indices], self.episode_end[indices])
        state = self.state[indices].copy()
        if stats is not None:
            need(tuple(stats["sources"]) == SOURCES, "Normalization must use exactly the five source tasks")
            for values, key in ((state, "state"), (actions, "action")):
                mean = np.asarray(stats[key]["mean"], dtype=np.float32)
                std = np.asarray(stats[key]["std"], dtype=np.float32)
                need(
                    mean.shape == std.shape == (values.shape[-1],)
                    and np.isfinite(std).all()
                    and np.isfinite(mean).all()
                    and np.all(std > 0),
                    "Invalid normalization statistics",
                )
                values -= mean
                values /= std
        rgb = np.asarray(self.images[indices]).transpose(0, 1, 4, 2, 3).copy()
        return {
            key: torch.from_numpy(value).to(device)
            for key, value in dict(images=rgb, state=state, actions=actions, mask=mask).items()
        }


def source_statistics(tasks):
    """Population statistics over real source frames once each, without chunk padding."""
    tasks = list(tasks)
    need(
        len(tasks) == len(SOURCES) and {task.task for task in tasks} == set(SOURCES),
        "Statistics require exactly the five sources; targets are forbidden",
    )
    for task in tasks:
        validate_split(task.meta)
        need(len(task.state) == len(task.actions), "Source statistics require every frame")
    result = dict(sources=list(SOURCES), convention="population mean/std; std floor 1e-6; all train40 frames")
    for key, attribute in (("state", "state"), ("action", "actions")):
        values = np.concatenate(
            [getattr(task, attribute) for task in sorted(tasks, key=lambda x: x.task)]
        ).astype(np.float64)
        need(np.isfinite(values).all(), "Nonfinite source data")
        result[key] = dict(
            mean=values.mean(0).tolist(), std=np.maximum(values.std(0), 1e-6).tolist(), count=len(values)
        )
    result["archives"] = {str(task.task): task.meta["archive_sha256"] for task in tasks}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=Path("data/allframes"))
    parser.add_argument("--target-root", type=Path, default=Path("data/wide"))
    parser.add_argument("--out", type=Path, default=Path("data/smol"))
    parser.add_argument("--tasks", type=int, nargs="+", default=list(SOURCES + TARGETS))
    parser.add_argument(
        "--stats", action="store_true", help="Write normalization from the complete source set"
    )
    args = parser.parse_args()
    need(
        len(args.tasks) == len(set(args.tasks)) and set(args.tasks) <= set(SOURCES + TARGETS),
        "Unknown or duplicate tasks",
    )
    for task in args.tasks:
        name = f"libero_90-{task}"
        folder = args.out / name
        if folder.exists():
            SmolTask(folder)
        else:
            export_task((args.source_root if task in SOURCES else args.target_root) / name, folder)
    if args.stats:
        result = source_statistics(SmolTask(args.out / f"libero_90-{task}") for task in SOURCES)
        destination = args.out / "source_stats.json"
        if destination.exists():
            need(read(destination) == result, "Refusing to overwrite different statistics")
        else:
            dump(destination, result)


if __name__ == "__main__":
    main()
