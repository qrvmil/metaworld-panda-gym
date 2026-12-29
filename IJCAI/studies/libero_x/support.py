"""Offline, one-episode LIBERO-X conversion into models.pi05.data.Task archives.

Run on the study host. This module never downloads data or initializes CUDA.
CLI task indices are the published HF indices. Internal IDs are offset by 1000.
An explicit orientation is required for conversion and later worker rendering.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

SUITE = "libero_x"
ID_OFFSET = 1000
DATA_REVISION = "6ad3cebe79e25dea1102838633e4938608c7c1c8"
CODE_REVISION = "f528726421c7211d8eb05fe48e9e5e2535ccc813"
ORIENTATIONS = ("raw", "flip-vertical", "rotate180")
FIELDS = (
    "image",
    "wrist_image",
    "state",
    "actions",
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
)
SPECS = (
    (0, 0, "KITCHEN", 8, "pick up the bowl on the plate and place it on top of the white cabinet"),
    (23, 102, "KITCHEN", 34, "place the green bowl in the left side of the drainer"),
    (28, 128, "KITCHEN", 45, "place the bowl in the top drawer"),
    (36, 167, "KITCHEN", 33, "place the middle-sized bowl in the left side of the drainer"),
    (46, 206, "KITCHEN", 32, "turn off the flat stove and place the largest bowl on it"),
    (53, 235, "KITCHEN", 50, "place the porcelain mug on top of the cabinet"),
    (60, 270, "STUDY", 23, "place the left black book into the back desk caddy's left compartment"),
    (61, 275, "STUDY", 17, "place the green book into the right desk caddy's front compartment"),
    (65, 293, "STUDY", 10, "place the right striped book into the left desk caddy's front compartment"),
    (72, 322, "STUDY", 9, "place the right yellow book into the left desk caddy's front compartment"),
    (76, 342, "STUDY", 25, "place the red book into the back desk caddy's left compartment"),
    (82, 371, "STUDY", 24, "place the green book into the back desk caddy's front compartment"),
)
BY_ID = {s[0]: s for s in SPECS}


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pairs(values):
    result = {}
    for key, value in values:
        need(key not in result, f"Duplicate JSON key {key}")
        result[key] = value
    return result


def read(path, lines=False):
    def reject(value):
        raise ValueError("Nonfinite JSON value " + value)

    def decode(text):
        return json.loads(text, object_pairs_hook=pairs, parse_constant=reject)

    text = Path(path).read_text()
    return [decode(x) for x in text.splitlines() if x.strip()] if lines else decode(text)


def dump(path, values):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def relative(value):
    path = PurePosixPath(value)
    need(
        value == str(path) and not path.is_absolute() and ".." not in path.parts,
        "Invalid relative source path",
    )
    return str(path)


def paths(spec):
    tid, episode, domain, scene, prompt = spec
    stem = f"EXTENSION_{domain}_SCENE{scene}_" + prompt.replace(" ", "_")
    return dict(
        parquet=f"data/chunk-{episode // 1000:03d}/episode_{episode:06d}.parquet",
        bddl=f"libero/libero_x/bddl/LEVEL1/{stem}.bddl",
        init=f"libero/libero_x/init/LEVEL1/{stem}.init",
    )


def validate_catalog(info, task_rows, episode_rows):
    need(
        info["codebase_version"] == "v2.1" and info["robot_type"] == "panda", "Wrong dataset format or robot"
    )
    need(
        (info["total_episodes"], info["total_tasks"], info["total_frames"], info["fps"])
        == (2520, 428, 889277, 10),
        "Unexpected release counts or frequency",
    )
    need(info["splits"] == {"train": "0:2520"}, "Unexpected official split")
    need(
        info["data_path"] == "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "Unexpected episode path pattern",
    )
    features = info["features"]
    need(set(features) == set(FIELDS), "Unexpected dataset columns")
    for key, dtype, shape in (
        ("image", "image", [256, 256, 3]),
        ("wrist_image", "image", [256, 256, 3]),
        ("state", "float32", [8]),
        ("actions", "float32", [7]),
    ):
        need(features[key]["dtype"] == dtype and features[key]["shape"] == shape, "Wrong feature " + key)
    for key in ("frame_index", "episode_index", "index", "task_index"):
        need(features[key]["dtype"] == "int64", "Wrong index feature " + key)
    need(features["timestamp"]["dtype"] == "float32", "Wrong timestamp feature")
    need(len(task_rows) == 428 and len(episode_rows) == 2520, "Incomplete metadata")
    tasks, episodes = {}, {}
    for row in task_rows:
        need(set(row) == {"task_index", "task"} and type(row["task_index"]) is int, "Malformed task metadata")
        tid = row["task_index"]
        need(tid not in tasks and isinstance(row["task"], str) and row["task"], "Duplicate or empty task")
        tasks[tid] = row["task"]
    need(set(tasks) == set(range(428)), "Invalid task catalog")
    by_text = defaultdict(list)
    for row in episode_rows:
        need(set(row) == {"episode_index", "tasks", "length"}, "Unexpected episode metadata")
        idx = row["episode_index"]
        need(
            type(idx) is int and idx not in episodes and type(row["length"]) is int and row["length"] > 0,
            "Duplicate or invalid episode",
        )
        need(
            isinstance(row["tasks"], list) and len(row["tasks"]) == 1 and row["tasks"][0] in tasks.values(),
            "Episode must have one known instruction",
        )
        episodes[idx] = row
        by_text[row["tasks"][0]].append(idx)
    need(set(episodes) == set(range(2520)), "Missing episode metadata")
    need(sum(row["length"] for row in episodes.values()) == info["total_frames"], "Frame total differs")
    for tid, episode, _, _, prompt in SPECS:
        need(
            [t for t, name in tasks.items() if name == prompt] == [tid]
            and by_text[prompt]
            and min(by_text[prompt]) == episode,
            "The fixed support selection changed",
        )
    return tasks, episodes


def git_revision(root):
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def pinned_blob_sha(root, path):
    value = subprocess.check_output(
        ["git", "-C", str(root), "cat-file", "blob", CODE_REVISION + ":" + relative(path)]
    )
    return hashlib.sha256(value).hexdigest()


def validate_scene(root, spec):
    names = paths(spec)
    matches = []
    for path in (root / "libero/libero_x/bddl/LEVEL1").glob("*.bddl"):
        match = re.fullmatch(r"EXTENSION_(?:KITCHEN|STUDY)_SCENE\d+_(.+)\.bddl", path.name)
        if match and match[1].replace("_", " ") == spec[4]:
            matches.append(path.relative_to(root).as_posix())
    need(matches == [names["bddl"]], "Ambiguous or missing BDDL for the support instruction")
    text = (root / names["bddl"]).read_text()
    prompt = re.findall(r"\(:language\s+([^)]*)\)", text)
    need(len(prompt) == 1 and prompt[0].strip() == spec[4], "BDDL language differs")
    need((root / names["init"]).is_file(), "Missing official init file")
    return names


def load_states(path):
    import torch

    value = torch.load(path, map_location="cpu", weights_only=True)
    need(
        isinstance(value, torch.Tensor) and value.dtype in (torch.float32, torch.float64),
        "Official init must be a floating tensor",
    )
    states = value.detach().contiguous().numpy()
    need(
        states.ndim == 2 and states.shape[0] > 0 and states.shape[1] > 8 and np.isfinite(states).all(),
        "Invalid full simulator init states",
    )
    return states


def release_evidence(root, selected, manifest=None):
    required = ["meta/info.json", "meta/tasks.jsonl", "meta/episodes.jsonl"]
    required += [paths(BY_ID[tid])["parquet"] for tid in selected]
    actual = {name: sha(root / name) for name in required}
    verified = manifest is not None
    if manifest is not None:
        data = read(manifest)
        need(
            set(data) == {"dataset_revision", "files"} and data["dataset_revision"] == DATA_REVISION,
            "Wrong release manifest",
        )
        need(isinstance(data["files"], dict), "Invalid source manifest files")
        for name, digest in data["files"].items():
            relative(name)
            need(isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest), "Invalid manifest SHA")
        need(
            all(data["files"].get(name) == digest for name, digest in actual.items()),
            "Missing checksum or changed source file",
        )
    return dict(
        dataset_revision=DATA_REVISION,
        dataset_revision_verified=verified,
        revision_scope="Caller-provided pinned source manifest"
        if verified
        else "Expected upstream revision, not independently established by local bytes",
        files=actual,
    )


def orient(image, orientation):
    need(orientation in ORIENTATIONS, "Choose an explicit camera orientation")
    need(image.dtype == np.uint8 and image.shape == (256, 256, 3), "Expected native256 RGB")
    if orientation == "flip-vertical":
        return np.ascontiguousarray(image[::-1])
    if orientation == "rotate180":
        return np.ascontiguousarray(image[::-1, ::-1])
    return np.ascontiguousarray(image)


def decode_image(value, orientation, frame=None):
    need(
        isinstance(value, dict)
        and set(value) == {"bytes", "path"}
        and (value["path"] is None or (frame is not None and value["path"] == f"frame_{frame:06}.png")),
        "Expected embedded PNG with matching optional frame label",
    )
    need(isinstance(value["bytes"], bytes) and value["bytes"], "Missing image bytes")
    with Image.open(BytesIO(value["bytes"])) as image:
        need(
            image.mode == "RGB" and image.size == (256, 256) and getattr(image, "n_frames", 1) == 1,
            "Expected one native256 RGB frame",
        )
        array = np.asarray(image)
        return orient(array, orientation)


def validate_records(rows, spec, length):
    need(len(rows) == length and length > 0, "Episode length differs")
    tid, episode = spec[:2]
    actions, state, timestamps, indices = [], [], [], []
    for step, row in enumerate(rows):
        need(set(row) == set(FIELDS), "Unexpected parquet columns")
        need(
            all(type(row[k]) is int for k in ("frame_index", "episode_index", "index", "task_index")),
            "Nonintegral episode indices",
        )
        need(
            (row["frame_index"], row["episode_index"], row["task_index"]) == (step, episode, tid),
            "Mixed tasks, episode or missing frame",
        )
        need(
            row["index"] >= 0 and (step == 0 or row["index"] == indices[-1] + 1), "Global index discontinuity"
        )
        a, s = np.asarray(row["actions"], dtype=np.float32), np.asarray(row["state"], dtype=np.float32)
        need(
            a.shape == (7,) and s.shape == (8,) and np.isfinite(a).all() and np.isfinite(s).all(),
            "Invalid actions or recorded state",
        )
        need(
            np.isfinite(row["timestamp"]) and abs(row["timestamp"] - step / 10) <= 1e-4,
            "Unexpected source timestamps or frame frequency",
        )
        need(-1.00001 <= a[6] <= 1.00001, "Invalid gripper range")
        actions.append(a)
        state.append(s)
        timestamps.append(row["timestamp"])
        indices.append(row["index"])
    return dict(
        actions=np.stack(actions),
        state=np.stack(state),
        timestamps=np.asarray(timestamps, dtype=np.float32),
        original_indices=np.asarray(indices, dtype=np.int64),
    )


def load_episode(path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    need(
        set(table.column_names) == set(FIELDS) and len(table.column_names) == len(FIELDS),
        "Unexpected parquet schema",
    )
    for key in ("image", "wrist_image"):
        dtype = table.schema.field(key).type
        need(
            pa.types.is_struct(dtype)
            and set(dtype.names) == {"bytes", "path"}
            and pa.types.is_binary(dtype.field("bytes").type)
            and pa.types.is_string(dtype.field("path").type),
            "Wrong embedded image schema",
        )
    for key, size in (("state", 8), ("actions", 7)):
        dtype = table.schema.field(key).type
        need(
            (pa.types.is_list(dtype) or pa.types.is_fixed_size_list(dtype))
            and pa.types.is_float32(dtype.value_type),
            "Wrong numeric list schema",
        )
        if pa.types.is_fixed_size_list(dtype):
            need(dtype.list_size == size, "Wrong numeric vector length")
    need(pa.types.is_float32(table.schema.field("timestamp").type), "Wrong parquet timestamp type")
    need(
        all(
            pa.types.is_int64(table.schema.field(key).type)
            for key in ("frame_index", "episode_index", "index", "task_index")
        ),
        "Wrong parquet index types",
    )
    return table.to_pylist()


def convert_episode(output, rows, spec, length, states, orientation, evidence, scene):
    need(orientation in ORIENTATIONS, "Choose an explicit camera orientation")
    need(
        states.ndim == 2 and states.shape[0] > 0 and states.shape[1] > 8 and np.isfinite(states).all(),
        "Invalid init array",
    )
    data = validate_records(rows, spec, length)
    tid, episode, domain, number, prompt = spec
    internal = ID_OFFSET + tid
    destination = output / f"{SUITE}-{internal}"
    need(not destination.exists(), "Output exists. Choose a new output directory or omit completed tasks.")
    output.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".x-support-", dir=output))
    try:
        images = np.lib.format.open_memmap(
            temporary / "images.npy", mode="w+", dtype=np.uint8, shape=(length, 2, 256, 256, 3)
        )
        for step, row in enumerate(rows):
            for camera, name in enumerate(("image", "wrist_image")):
                images[step, camera] = decode_image(row[name], orientation, step)
        images.flush()
        digest = hashlib.sha256()
        for start in range(0, length, 32):
            digest.update(np.asarray(images[start : start + 32]).tobytes())
        image_sha = digest.hexdigest()
        del images
        actions = data["actions"]
        steps = np.arange(length, dtype=np.int64)
        chunks = actions[np.minimum(steps[:, None] + np.arange(10), length - 1)]
        np.savez(
            temporary / "arrays.npz", ids=np.ones(length, dtype=np.int64), steps=steps, chunks=chunks, **data
        )
        meta = dict(
            task=internal,
            suite=SUITE,
            name=Path(scene["bddl_relative"]).stem,
            prompt=prompt,
            expected_language=prompt,
            raw=evidence["parquet_relative"],
            train=[1],
            validation=[],
            lengths=[0, length],
            offsets=[dict(demo=1, start=0, size=length)],
            frames_per_demo=0,
            n=length,
            split="unseen",
            support_only=1,
            starts=list(range(len(states))),
            excluded=[],
            diversity=None,
            states_sha256=hashlib.sha256(states.tobytes()).hexdigest(),
            states_dtype=str(states.dtype),
            states_shape=list(states.shape),
            bddl_relative=scene["bddl_relative"],
            init_relative=scene["init_relative"],
            bddl_sha256=scene["bddl_sha256"],
            init_sha256=scene["init_sha256"],
            source_task_index=tid,
            source_episode_index=episode,
            source_scene=dict(domain=domain, number=number),
            orientation=orientation,
            camera_order=["agentview", "robot0_eye_in_hand"],
            native_resolution=256,
            source_fps=10,
            controller="OSC_POSE",
            simulator_control_freq=20,
            temporal_labels="Recorded observation k with recorded action k, unchanged",
            support_state_overlap=dict(
                verified=False, reason="Public state8 omits object poses and full MuJoCo state"
            ),
            source=evidence,
            images_raw_array_sha256=image_sha,
            outputs={name: sha(temporary / name) for name in ("images.npy", "arrays.npz")},
        )
        dump(temporary / "meta.json", meta)
        temporary.replace(destination)
        return meta
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def convert(dataset_root, source_root, output, selected, orientation, source_manifest=None):
    dataset_root, source_root, output = map(Path, (dataset_root, source_root, output))
    need(
        selected and len(set(selected)) == len(selected) and all(t in BY_ID for t in selected),
        "Choose only unique original task indices from the frozen twelve",
    )
    need(orientation in ORIENTATIONS, "Choose an explicit camera orientation")
    need(git_revision(source_root) == CODE_REVISION, "LIBERO-X checkout revision differs")
    info = read(dataset_root / "meta/info.json")
    _, episodes = validate_catalog(
        info, read(dataset_root / "meta/tasks.jsonl", True), read(dataset_root / "meta/episodes.jsonl", True)
    )
    release = release_evidence(dataset_root, selected, source_manifest)
    manifest_path = output / "manifest.json"
    prior = read(manifest_path) if manifest_path.exists() else None
    if prior:
        need(
            prior["suite"] == SUITE
            and prior["orientation"] == orientation
            and prior["dataset_revision"] == DATA_REVISION
            and prior["code_revision"] == CODE_REVISION,
            "Existing output manifest has another protocol",
        )
        need(not set(selected) & set(prior["original_tasks"]), "Selected task already converted")
        for tid, entry in prior["lookup"].items():
            folder = output / relative(entry["folder"])
            need(sha(folder / "meta.json") == entry["meta_sha256"], "Existing task metadata changed")
            meta = read(folder / "meta.json")
            need(meta["task"] == int(tid) and meta["suite"] == SUITE, "Existing task identity changed")
            for name in ("images.npy", "arrays.npz"):
                need(sha(folder / name) == meta["outputs"][name], "Existing converted file changed")
    lookup = dict(prior["lookup"]) if prior else {}
    for tid in selected:
        spec = BY_ID[tid]
        names = validate_scene(source_root, spec)
        states = load_states(source_root / names["init"])
        evidence = dict(
            release,
            code_revision=CODE_REVISION,
            parquet_relative=names["parquet"],
            support_original_episode_index=spec[1],
        )
        scene = dict(
            bddl_relative=names["bddl"],
            init_relative=names["init"],
            bddl_sha256=sha(source_root / names["bddl"]),
            init_sha256=sha(source_root / names["init"]),
        )
        need(
            scene["bddl_sha256"] == pinned_blob_sha(source_root, names["bddl"])
            and scene["init_sha256"] == pinned_blob_sha(source_root, names["init"]),
            "Local BDDL or init differs from the pinned source tree",
        )
        meta = convert_episode(
            output,
            load_episode(dataset_root / names["parquet"]),
            spec,
            episodes[spec[1]]["length"],
            states,
            orientation,
            evidence,
            scene,
        )
        internal = ID_OFFSET + tid
        lookup[str(internal)] = dict(
            folder=f"{SUITE}-{internal}",
            original_task=tid,
            bddl_relative=meta["bddl_relative"],
            init_relative=meta["init_relative"],
            meta_sha256=sha(output / f"{SUITE}-{internal}/meta.json"),
        )
        original = [s[0] for s in SPECS if str(ID_OFFSET + s[0]) in lookup]
        manifest = dict(
            suite=SUITE,
            tasks=[ID_OFFSET + t for t in original],
            original_tasks=original,
            orientation=orientation,
            dataset_revision=DATA_REVISION,
            code_revision=CODE_REVISION,
            lookup=lookup,
            support_start_exclusion_verified=False,
        )
        dump(manifest_path, manifest)
        print("converted", internal, "HF task", tid, "episode", spec[1], "frames", meta["n"], flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/x-support"))
    parser.add_argument("--tasks", type=int, nargs="+", default=[s[0] for s in SPECS])
    parser.add_argument("--orientation", choices=ORIENTATIONS, required=True)
    parser.add_argument("--source-manifest", type=Path)
    args = parser.parse_args()
    convert(args.dataset_root, args.source_root, args.out, args.tasks, args.orientation, args.source_manifest)


if __name__ == "__main__":
    main()
