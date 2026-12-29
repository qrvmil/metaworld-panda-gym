"""CPU conversion and rejection tests with synthetic images and metadata only."""

import copy
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from studies.libero_x import support as x


def encoded(array):
    stream = BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return dict(bytes=stream.getvalue(), path=None)


def rgb(step=0, camera=0):
    array = np.zeros((256, 256, 3), dtype=np.uint8)
    array[..., 0] = 10 + step
    array[..., 1] = 20 + camera
    array[0, 0] = [100, 101, 102]
    array[-1, 0] = [110, 111, 112]
    array[0, -1] = [120, 121, 122]
    array[-1, -1] = [130, 131, 132]
    return array


def records(spec=x.SPECS[0]):
    return [
        dict(
            image=encoded(rgb(i, 0)),
            wrist_image=encoded(rgb(i, 1)),
            state=[float(j + i) for j in range(8)],
            actions=[float(i) / 10] * 6 + [1.0 if i == 0 else -1.0],
            timestamp=i / 10,
            frame_index=i,
            episode_index=spec[1],
            index=23 + i,
            task_index=spec[0],
        )
        for i in range(3)
    ]


def catalog():
    tasks = [dict(task_index=i, task=f"unused-{i}") for i in range(428)]
    for tid, _, _, _, prompt in x.SPECS:
        tasks[tid]["task"] = prompt
    episodes = [dict(episode_index=i, tasks=[tasks[427]["task"]], length=1) for i in range(2520)]
    episodes[-1]["length"] = 889277 - 2519 - 2
    episodes[0]["length"] = 3
    for _, episode, _, _, prompt in x.SPECS:
        episodes[episode]["tasks"] = [prompt]
    features = {key: dict(dtype="int64", shape=[1]) for key in x.FIELDS}
    for key in ("image", "wrist_image"):
        features[key] = dict(dtype="image", shape=[256, 256, 3])
    features["state"] = dict(dtype="float32", shape=[8])
    features["actions"] = dict(dtype="float32", shape=[7])
    features["timestamp"] = dict(dtype="float32", shape=[1])
    info = dict(
        codebase_version="v2.1",
        robot_type="panda",
        total_episodes=2520,
        total_tasks=428,
        total_frames=889277,
        fps=10,
        splits={"train": "0:2520"},
        features=features,
        data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
    )
    return info, tasks, episodes


def scene(spec=x.SPECS[0]):
    names = x.paths(spec)
    return dict(
        bddl_relative=names["bddl"], init_relative=names["init"], bddl_sha256="a" * 64, init_sha256="b" * 64
    )


class XSupport(unittest.TestCase):
    def test_native_archives_and_tail_padding(self):
        rows = records()
        states = np.arange(60, dtype=np.float64).reshape(5, 12)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            evidence = dict(parquet_relative=x.paths(x.SPECS[0])["parquet"])
            meta = x.convert_episode(root, rows, x.SPECS[0], 3, states, "raw", evidence, scene())
            folder = root / "libero_x-1000"
            images = np.load(folder / "images.npy", mmap_mode="r")
            arrays = np.load(folder / "arrays.npz")
            self.assertEqual(images.shape, (3, 2, 256, 256, 3))
            np.testing.assert_array_equal(images[1, 0], rgb(1, 0))
            np.testing.assert_array_equal(images[1, 1], rgb(1, 1))
            np.testing.assert_array_equal(arrays["ids"], np.ones(3, dtype=np.int64))
            np.testing.assert_array_equal(arrays["steps"], np.arange(3))
            self.assertEqual(arrays["chunks"].shape, (3, 10, 7))
            np.testing.assert_array_equal(arrays["chunks"][0, :3], arrays["actions"])
            np.testing.assert_array_equal(arrays["chunks"][-1], np.tile(arrays["actions"][-1], (10, 1)))
            self.assertEqual(
                (meta["task"], meta["suite"], meta["train"], meta["validation"]), (1000, "libero_x", [1], [])
            )
            self.assertEqual((meta["source_task_index"], meta["source_episode_index"]), (0, 0))
            self.assertEqual(meta["starts"], list(range(5)))
            self.assertFalse(meta["support_state_overlap"]["verified"])
            for name, digest in meta["outputs"].items():
                self.assertEqual(x.sha(folder / name), digest)
            self.assertEqual(x.read(folder / "meta.json"), meta)

    def test_all_orientations(self):
        array = rgb()
        np.testing.assert_array_equal(x.orient(array, "raw"), array)
        np.testing.assert_array_equal(x.orient(array, "flip-vertical"), array[::-1])
        np.testing.assert_array_equal(x.orient(array, "rotate180"), array[::-1, ::-1])
        self.assertTrue(x.orient(array, "rotate180").flags.c_contiguous)
        with self.assertRaises(ValueError):
            x.orient(array, "automatic")

    def test_bad_image_rolls_back(self):
        for array in (np.zeros((128, 128, 3), np.uint8), np.zeros((256, 256), np.uint8)):
            with self.subTest(shape=array.shape), tempfile.TemporaryDirectory() as work:
                rows = records()
                rows[-1]["wrist_image"] = encoded(array)
                with self.assertRaisesRegex(ValueError, "native256 RGB"):
                    x.convert_episode(
                        Path(work),
                        rows,
                        x.SPECS[0],
                        3,
                        np.zeros((2, 12)),
                        "raw",
                        dict(parquet_relative="episode.parquet"),
                        scene(),
                    )
                self.assertEqual(list(Path(work).iterdir()), [])

    def test_published_frame_labels(self):
        img = encoded(rgb())
        img["path"] = "frame_000002.png"
        np.testing.assert_array_equal(x.decode_image(img, "raw", 2), rgb())
        with self.assertRaises(ValueError):
            x.decode_image(img, "raw", 1)

    def test_external_image_paths_rejected(self):
        value = encoded(rgb())
        value["path"] = "/tmp/another.png"
        with self.assertRaisesRegex(ValueError, "embedded"):
            x.decode_image(value, "raw")

    def test_wrong_indices_schema_and_targets_rejected(self):
        changes = [
            ("frame_index", 8),
            ("task_index", 23),
            ("episode_index", 9),
            ("index", 99),
            ("timestamp", 0.25),
            ("actions", [0] * 6),
            ("actions", [0] * 6 + [2]),
            ("state", [float("nan")] * 8),
        ]
        for field, value in changes:
            with self.subTest(field=field, value=value):
                rows = records()
                rows[1][field] = value
                with self.assertRaises(ValueError):
                    x.validate_records(rows, x.SPECS[0], 3)
        rows = records()
        rows[0]["extra"] = 1
        with self.assertRaisesRegex(ValueError, "columns"):
            x.validate_records(rows, x.SPECS[0], 3)

    def test_catalog_counts_and_minimum_episode(self):
        info, tasks, episodes = catalog()
        t, e = x.validate_catalog(info, tasks, episodes)
        self.assertEqual((len(t), len(e)), (428, 2520))
        cases = []
        broken = copy.deepcopy(info)
        broken["fps"] = 20
        cases.append((broken, tasks, episodes))
        broken = copy.deepcopy(episodes)
        broken[101]["tasks"] = [x.BY_ID[23][4]]
        cases.append((info, tasks, broken))
        broken = copy.deepcopy(tasks)
        broken[-1]["task_index"] = 0
        cases.append((info, broken, episodes))
        for values in cases:
            with self.assertRaises(ValueError):
                x.validate_catalog(*values)

    def test_published_duplicate_text_outside_selection_is_valid(self):
        info, tasks, episodes = catalog()
        tasks[425]["task"] = tasks[426]["task"]
        x.validate_catalog(info, tasks, episodes)
        tasks[425]["task"] = tasks[0]["task"]
        with self.assertRaisesRegex(ValueError, "selection"):
            x.validate_catalog(info, tasks, episodes)

    def test_unique_scene_and_matching_language(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            spec = x.SPECS[0]
            names = x.paths(spec)
            for key in ("bddl", "init"):
                file = root / names[key]
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(f"(:language {spec[4]})" if key == "bddl" else "state")
            self.assertEqual(x.validate_scene(root, spec), names)
            other = root / names["bddl"].replace("SCENE8_", "SCENE9_")
            other.write_text("duplicate instruction")
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                x.validate_scene(root, spec)

    def test_optional_source_manifest_and_mutation(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name in [
                "meta/info.json",
                "meta/tasks.jsonl",
                "meta/episodes.jsonl",
                x.paths(x.SPECS[0])["parquet"],
            ]:
                file = root / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(name.encode())
            evidence = x.release_evidence(root, [0])
            self.assertFalse(evidence["dataset_revision_verified"])
            manifest = root / "release_manifest.json"
            x.dump(manifest, dict(dataset_revision=x.DATA_REVISION, files=evidence["files"]))
            self.assertTrue(x.release_evidence(root, [0], manifest)["dataset_revision_verified"])
            (root / x.paths(x.SPECS[0])["parquet"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                x.release_evidence(root, [0], manifest)

    def test_duplicate_json_and_unsafe_paths(self):
        for name in ("../data", "/tmp/data", "a/../data"):
            with self.assertRaises(ValueError):
                x.relative(name)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "bad.json"
            path.write_text('{"same":1,"same":2}')
            with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
                x.read(path)

    def test_reject_overwrite(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            folder = root / "libero_x-1000"
            folder.mkdir()
            (folder / "original").write_text("preserve")
            with self.assertRaisesRegex(ValueError, "Output exists"):
                x.convert_episode(
                    root,
                    records(),
                    x.SPECS[0],
                    3,
                    np.zeros((2, 12)),
                    "raw",
                    dict(parquet_relative="episode.parquet"),
                    scene(),
                )
            self.assertEqual((folder / "original").read_text(), "preserve")

    def test_complete_offline_smoke_and_fixed_internal_namespace(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            dataset, source, out = (root / p for p in ("hf", "source", "output"))
            (dataset / "meta").mkdir(parents=True)
            info, tasks, episodes = catalog()
            x.dump(dataset / "meta/info.json", info)
            for name, rows in (("tasks", tasks), ("episodes", episodes)):
                (dataset / f"meta/{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            spec = x.SPECS[0]
            files = x.paths(spec)
            for base, key in ((dataset, "parquet"), (source, "bddl"), (source, "init")):
                path = base / files[key]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"(:language {spec[4]})" if key == "bddl" else "source")
            with (
                patch.object(x, "git_revision", return_value=x.CODE_REVISION),
                patch.object(x, "pinned_blob_sha", side_effect=lambda base, name: x.sha(base / name)),
                patch.object(x, "load_episode", return_value=records()),
                patch.object(x, "load_states", return_value=np.zeros((10, 12), dtype=np.float64)),
            ):
                manifest = x.convert(dataset, source, out, [0], "flip-vertical")
                self.assertEqual(manifest["tasks"], [1000])
                self.assertEqual(manifest["original_tasks"], [0])
                self.assertEqual(manifest["lookup"]["1000"]["folder"], "libero_x-1000")
                image = np.load(out / "libero_x-1000/images.npy")
                np.testing.assert_array_equal(image[0, 0], rgb()[::-1])
                with self.assertRaisesRegex(ValueError, "already converted"):
                    x.convert(dataset, source, out, [0], "flip-vertical")


if __name__ == "__main__":
    unittest.main()
