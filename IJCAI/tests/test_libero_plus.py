"""CPU-only checks of Plus routing, independent reset arms and raw accounting."""

import contextlib
import copy
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from studies.libero_shift.plus import (
    BASE_TASKS,
    CATEGORIES,
    MODES,
    PROTOCOL,
    SOURCES,
    TracePool,
    View,
    bind_config,
    check_trajectory,
    digest_array,
    manifest,
    report,
    setup_model,
    sha,
    summarize,
    validate_rows,
    violations,
)

DONORS = {"4": "46", "3": "50", "0": "51"}


def variants():
    result = []
    for base in BASE_TASKS:
        for category in CATEGORIES:
            for index in range(6):
                task = 100 + len(result)
                language = f"variant language {task}"
                result.append(
                    dict(
                        task=task,
                        base_task=base,
                        category=category,
                        difficulty=index + 1,
                        suite="libero_object",
                        official_id=task + 1,
                        name=f"plus_{task}",
                        starts=[0],
                        states_sha256="d" * 64,
                        expected_language=language,
                        prompt=language if category == "Language Instructions" else f"clean prompt {base}",
                    )
                )
    return result


def config():
    return dict(protocol=copy.deepcopy(PROTOCOL), donors=DONORS)


def row(meta, mode):
    value = {
        name: meta[name]
        for name in (
            "task",
            "base_task",
            "category",
            "difficulty",
            "suite",
            "prompt",
            "expected_language",
            "official_id",
            "name",
            "states_sha256",
        )
    }
    base = meta["base_task"]
    head = (
        DONORS[str(base)]
        if mode == "auto_old"
        else f"auto_new_{base}"
        if mode == "auto_new"
        else f"{base}_{mode}"
    )
    identity = "source:" + DONORS[str(base)] if mode in ("auto_old", "copy") else "trained:" + str(base)
    labels = [str(task) for task in SOURCES] + (
        [f"auto_new_{task}" for task in BASE_TASKS] if mode == "auto_new" else []
    )
    value.update(
        mode=mode,
        index=0,
        seed=7,
        head=head,
        success=False,
        steps=280,
        initial_sha="a" * 64,
        action_sha="b" * 64,
        trajectory_sha="c" * 64,
        weight_identity=identity,
        submitted_action_sha="b" * 64,
        issued_action_sha="b" * 64,
        scores={label: float(label == head) for label in labels} if mode.startswith("auto") else None,
    )
    return value


class ManifestAndResume(unittest.TestCase):
    def test_policy_prompt_and_worker_language_are_distinct(self):
        from benchmarks.sim import reset_msg

        meta = variants()[0]
        request = reset_msg(meta, 0, 7) + ("auto_new",)
        self.assertEqual(len(request), 8)
        self.assertEqual(request[6], meta["expected_language"])
        self.assertEqual(request[-1], "auto_new")
        self.assertNotEqual(meta["prompt"], meta["expected_language"])
        prompts = []
        fake_torch = SimpleNamespace(long="long", tensor=lambda ids, dtype: ids)
        fake_data = SimpleNamespace(prompt_ids=lambda prompt: prompts.append(prompt) or [1, 2])
        language = SimpleNamespace(text=lambda ids: ids)
        with patch.dict(sys.modules, {"torch": fake_torch, "models.pi05.data": fake_data}):
            self.assertEqual(View(meta).text(language), [1, 2])
        self.assertEqual(prompts, [meta["prompt"]])

    def test_population_language_and_config_are_frozen(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "manifest.json"
            expected = variants()
            path.write_text(json.dumps(expected))
            self.assertEqual(manifest(path), expected)
            broken = copy.deepcopy(expected)
            broken[12]["prompt"] = "clean prompt 4"
            path.write_text(json.dumps(broken))
            with self.assertRaisesRegex(ValueError, "Language perturbation"):
                manifest(path)
            path.write_text(json.dumps(expected[::-1]))
            with self.assertRaisesRegex(ValueError, "population/order"):
                manifest(path)
            run = root / "run"
            bind_config(run, config())
            bind_config(run, config())
            changed = config()
            changed["protocol"]["resolution"] = 256
            with self.assertRaisesRegex(ValueError, "changed"):
                bind_config(run, changed)
            self.assertEqual(json.loads((run / "config.json").read_text()), config())

    def test_duplicate_keys_partial_rows_and_real_route_argmax(self):
        meta = variants()
        records = [row(meta[0], mode) for mode in MODES]
        seen = validate_rows(records, meta, config())
        self.assertEqual(len(seen), len(MODES))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_rows(records + [copy.deepcopy(records[0])], meta, config())
        wrong = copy.deepcopy(records[1])
        wrong["head"] = "46"
        with self.assertRaisesRegex(ValueError, "route/scores"):
            validate_rows([wrong], meta, config())
        wrong = copy.deepcopy(records[1])
        wrong["scores"] = dict(reversed(list(wrong["scores"].items())))
        with self.assertRaisesRegex(ValueError, "route/scores"):
            validate_rows([wrong], meta, config())


class RealRouterConstruction(unittest.TestCase):
    def test_only_clean_support_in_declared_order_and_same_oracle_weights(self):
        calls = []

        class FakeBank:
            def __init__(self, path):
                self.heads = {str(task): dict(weight=str(task)) for task in SOURCES}
                self.owner = {str(task): str(task) for task in SOURCES}
                self.vision = lambda rgb: rgb
                self.lang = object()

            def add_file(self, name, path):
                base = int(name.removeprefix("auto_new_"))
                self.heads[name] = dict(weight=name)
                self.owner[name] = DONORS[str(base)]
                calls.append(("add_file", name, str(path)))
                return dict(donor=DONORS[str(base)])

            def add(self, name, donor, update):
                assert update == {}
                self.heads[name] = dict(self.heads[donor])
                self.owner[name] = donor
                calls.append(("copy", name, donor))

        class FakeRouter:
            def __init__(self, bank, method):
                self.keys, self.bank = [], bank
                self.method = method

            def fit_sources(self, cache=None):
                calls.append(("fit_sources", cache))
                self.keys = [str(task) for task in SOURCES]

            def subset(self, keys):
                other = FakeRouter(self.bank, self.method)
                other.keys = list(keys)
                return other

            def fit(self, name, visual, text):
                calls.append(("fit", name, text))
                self.keys.append(name)

        class FakeTask:
            def __init__(self, task, suite, root):
                calls.append(("task", task, suite, str(root)))
                self.id = task
                self.rgb = np.ones((2, 2, 128, 128, 3), dtype=np.uint8)
                self.ids = np.ones(2, dtype=np.int64)
                self.meta = dict(lengths=[0, 2])
                actions = np.zeros((2, 7), dtype=np.float32)
                self.arrays = dict(actions=actions, steps=np.arange(2), chunks=actions[:, None])

            def rows(self, demos, frames):
                calls.append(("support", self.id, demos, frames))
                return np.array([0])

            def batch(self, indices):
                return self.rgb[indices], None

            def text(self, lang):
                return f"clean {self.id}"

        modules = {
            "torch": SimpleNamespace(no_grad=contextlib.nullcontext),
            "models.pi05.bank": SimpleNamespace(Bank=FakeBank, Router=FakeRouter),
            "models.pi05.data": SimpleNamespace(Task=FakeTask),
        }
        with patch.dict(sys.modules, modules):
            model, routers = setup_model(DONORS, Path("source-cache.safetensors"))
        self.assertEqual(calls[0], ("fit_sources", Path("source-cache.safetensors")))
        self.assertEqual([item[1] for item in calls if item[0] == "task"], [4, 3, 0])
        self.assertEqual(
            [item[1] for item in calls if item[0] == "fit"], ["auto_new_4", "auto_new_3", "auto_new_0"]
        )
        self.assertTrue(all(item[2:] == ([1], 1) for item in calls if item[0] == "support"))
        self.assertEqual(routers["auto_old"].keys, [str(task) for task in SOURCES])
        self.assertEqual(
            routers["auto_new"].keys,
            [str(task) for task in SOURCES] + ["auto_new_4", "auto_new_3", "auto_new_0"],
        )
        for base in BASE_TASKS:
            self.assertIs(model.heads[f"{base}_b1"], model.heads[f"auto_new_{base}"])
            self.assertEqual(model.owner[f"{base}_copy"], DONORS[str(base)])


class Trajectories(unittest.TestCase):
    def test_terminal_partial_chunk_and_arm_are_preserved(self):
        class Pool:
            tracks, motion = {}, {}

            def __init__(self):
                self.calls = []

            def call(self, requests):
                self.calls.append(requests)
                if requests[0][0] == "reset":
                    return {0: (np.ones((2, 128, 128, 3), dtype=np.uint8), 0, False)}
                return {0: (None, 3, True)}

        pool = Pool()
        traced = TracePool(pool)
        with self.assertRaisesRegex(ValueError, "paired arm"):
            traced.call({0: ("reset", "libero_object", 100, 0, 7, "d" * 64, "language")})
        self.assertEqual(pool.calls, [])
        initial = traced.call(
            {0: ("reset", "libero_object", 100, 0, 7, "d" * 64, "expected variant language", "b1")}
        )[0][0]
        actions = np.arange(35, dtype=np.float32).reshape(5, 7)
        traced.call({0: ("step", actions.tolist())})
        result = dict(steps=3, initial_sha=digest_array(initial), action_sha=digest_array(actions))
        with tempfile.TemporaryDirectory() as temp:
            traced.save(temp, dict(task=100), "b1", result)
            self.assertEqual(result["action_sha"], digest_array(actions[:3]))
            self.assertEqual(result["issued_action_sha"], digest_array(actions))
            self.assertEqual(result["submitted_action_sha"], digest_array(actions))
            check_trajectory(temp, result)
            with np.load(Path(temp) / result["trajectory"]) as data:
                self.assertEqual(data["rgb_steps"].tolist(), [0])
                np.testing.assert_array_equal(data["actions"], actions[:3])
            result["action_sha"] = "f" * 64
            with self.assertRaisesRegex(ValueError, "disagree"):
                check_trajectory(temp, result)


class Comparisons(unittest.TestCase):
    def test_oracle_rescue_of_a_wrong_route_is_not_a_same_weight_violation(self):
        meta = variants()
        records = [row(meta[0], mode) for mode in MODES]
        records[1].update(head="auto_new_3", weight_identity="trained:3")
        records[1]["scores"] = {label: float(label == "auto_new_3") for label in records[1]["scores"]}
        records[2]["success"] = True
        validate_rows(records, meta, config())
        result, _, contrasts = summarize(records, meta, DONORS)
        self.assertTrue(result["protocol_valid"])
        self.assertEqual(result["groups"][0]["oracle_control"]["rescue_wrong_route"], 1)
        self.assertEqual(result["groups"][0]["rates"]["auto_new"]["incorrect_route_failures"], 1)
        compared = next(
            value
            for value in contrasts
            if value["scope"] == "all"
            and value["reference"] == "b1"
            and value["method"] == "auto_new"
            and value["eligibility"] == "observed"
        )
        self.assertEqual(compared["losses"], 1)

    def test_same_weights_violation_preserves_observed_win(self):
        meta = variants()
        records = [row(item, mode) for item in meta for mode in MODES]
        fit = records[1]
        fit.update(success=True, action_sha="f" * 64)
        result, _, contrasts = summarize(records, meta, DONORS)
        self.assertFalse(result["protocol_valid"])
        self.assertEqual(result["violation_count"], 1)
        self.assertEqual(result["violations"][0]["kind"], "same_weights_trajectory_mismatch")
        self.assertEqual(result["groups"][0]["rates"]["auto_new"]["success"], 1)
        compared = {
            item["eligibility"]: item
            for item in contrasts
            if item["scope"] == "all" and item["reference"] == "auto_old" and item["method"] == "auto_new"
        }
        self.assertEqual((compared["observed"]["matched"], compared["observed"]["wins"]), (54, 1))
        self.assertEqual((compared["protocol_valid"]["matched"], compared["protocol_valid"]["wins"]), (53, 0))
        self.assertEqual(compared["protocol_valid"]["excluded_protocol"], 1)
        self.assertEqual(result["groups"][0]["rates"]["auto_old"]["task_head_route_n"], 0)
        self.assertEqual(result["groups"][0]["rates"]["auto_old"]["donor_agreement"], 54)

    def test_start_mismatch_is_not_an_action_violation_or_a_matched_pair(self):
        meta = variants()
        records = [row(meta[0], mode) for mode in MODES]
        records[1]["initial_sha"] = "f" * 64
        records[1]["action_sha"] = "e" * 64
        issues = violations(records)
        self.assertEqual([item["kind"] for item in issues], ["initial_sha_mismatch"])
        result, _, contrasts = summarize(records, meta, DONORS)
        self.assertFalse(result["complete"])
        observed = next(
            item
            for item in contrasts
            if item["scope"] == "all"
            and item["eligibility"] == "observed"
            and item["reference"] == "auto_old"
            and item["method"] == "auto_new"
        )
        self.assertEqual(observed["matched"], 0)
        self.assertEqual(observed["initial_sha_mismatch"], 1)

    def test_cpu_report_checks_all_raw_files_and_keeps_category_denominators(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            meta, records = variants(), []
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(meta))
            cfg = config()
            cfg["manifest_sha"] = sha(manifest_path)
            bind_config(root, cfg)
            initial = np.ones((2, 128, 128, 3), dtype=np.uint8)
            for item in meta:
                for mode in MODES:
                    value = row(item, mode)
                    actions = np.zeros((280, 7), dtype=np.float32)
                    path = root / "trajectories" / f"t{item['task']}-{mode}.npz"
                    path.parent.mkdir(exist_ok=True)
                    np.savez_compressed(
                        path,
                        actions=actions,
                        rgb=initial[None],
                        rgb_steps=np.array([0], dtype=np.int64),
                        submitted_actions=actions,
                        issued_lengths=np.array([280], dtype=np.int64),
                        executed_lengths=np.array([280], dtype=np.int64),
                    )
                    value.update(
                        trajectory=str(path.relative_to(root)),
                        trajectory_sha=sha(path),
                        action_sha=digest_array(actions),
                        submitted_action_sha=digest_array(actions),
                        issued_action_sha=digest_array(actions),
                        initial_sha=digest_array(initial),
                    )
                    records.append(value)
            (root / "trials.jsonl").write_text("".join(json.dumps(value) + "\n" for value in records))
            result = report(root, manifest_path)
            self.assertTrue(result["complete"])
            self.assertTrue(result["protocol_valid"])
            self.assertEqual(result["rows"], 54 * len(MODES))
            self.assertEqual(len(result["groups"]), 16)
            for group in result["groups"]:
                expected = (
                    54
                    if group["scope"] == "all"
                    else 18
                    if group["scope"] in ("category", "base_task")
                    else 6
                )
                self.assertEqual(group["expected_variants"], expected)
                self.assertEqual(group["rates"]["auto_new"]["correct_task_head_routes"], expected)
                self.assertEqual(group["rates"]["b1"]["n"], expected)
            with (root / "report.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 16 * len(MODES))
            for name in ("report.json", "report-pairs.csv", "report-trials.csv", "report-violations.csv"):
                self.assertTrue((root / name).is_file())
            records[0]["trajectory_sha"] = "f" * 64
            (root / "trials.jsonl").write_text("".join(json.dumps(value) + "\n" for value in records))
            with self.assertRaisesRegex(ValueError, "fingerprint changed"):
                report(root, manifest_path)


if __name__ == "__main__":
    unittest.main()
