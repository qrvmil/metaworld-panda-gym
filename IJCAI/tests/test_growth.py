import json
import unittest
from copy import deepcopy
from unittest.mock import patch

from analysis.growth import ROOT, aggregate_growth, compare_trials, dataset, validate_counts
from analysis.robustness import cohort_checks, interval, repeat_summary, splits


class GrowthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = json.loads((ROOT / "experiments/libero85.json").read_text())
        cls.sources = cfg["pretrain"]
        cls.targets = cfg["unseen"]
        cls.rows = dataset(ROOT / "results", "growth_tasks")
        cls.routing = dataset(ROOT / "results", "routing")
        cls.fixed = dataset(ROOT / "results", "forced")
        cls.repeats = dataset(ROOT / "results", "repeat_tasks")
        cls.selection = dataset(ROOT / "results", "task_selection")

    def test_matched_profiles(self):
        validate_counts(self.rows, self.routing, self.fixed)
        checks = {
            (r["model"], r["starts"], r["comparison"], r["split"]): r
            for r in aggregate_growth(self.rows, self.sources, self.targets)
        }
        for model, split, wins in [
            ("pi0.5", "unseen", (51, 458)),
            ("pi0.5", "pretrain", (89, 88)),
            ("SmolVLA", "unseen", (12, 441)),
            ("SmolVLA", "pretrain", (64, 64)),
        ]:
            r = checks[model, "20-39", "5_to_90", split]
            self.assertEqual((r["before"], r["after"]), wins)
        for group, metric, value in [
            ("pretrain", "kept", 171),
            ("early", "kept", 164),
            ("early", "gained", 1),
        ]:
            self.assertEqual(
                sum(checks["pi0.5", w, "13_to_90", group][metric] for w in ["0-19", "20-39"]), value
            )
        a = checks["pi0.5", "20-39", "fixed_copy_to_tuned", "unseen"]
        self.assertEqual((a["before"], a["after"], a["gained"], a["lost"]), (48, 483, 449, 14))

    def test_reject_stale_profile(self):
        stale = deepcopy(self.routing)
        next(r for r in stale if r["model"] == "SmolVLA")["before"] = "0"
        with self.assertRaises(ValueError):
            validate_counts(self.rows, stale, self.fixed)
        for changed in [self.rows[1:], self.rows[:-1] + [self.rows[0]], self.rows + [self.rows[-1]]]:
            with self.assertRaises(ValueError):
                aggregate_growth(changed, self.sources, self.targets)

    def test_task_selection_and_sensitivity(self):
        plan = cohort_checks(self.selection, self.sources, self.targets)
        with patch("analysis.robustness.DRAWS", 100):
            res = splits(self.rows, plan, self.targets)
            subset = [
                (r["model"], r["episodes"], r["tasks_with_zero_success"])
                for r in res
                if r["starts"] == "20-39" and r["comparison"] == "5_to_90" and r["tasks"] == 52
            ]
            self.assertEqual(subset, [("pi0.5", 1040, 21), ("SmolVLA", 1040, 21)])
            tiny = [dict(scene=g, before=0, after=5, starts=20) for g in ("A", "B", "B")]
            point = interval(tiny)
            self.assertEqual((point["scene_low_pp"], point["scene_high_pp"]), (25, 25))
        changed = deepcopy(self.selection)
        changed[0]["strict_subset"] = 1 - int(changed[0]["strict_subset"])
        with self.assertRaises(ValueError):
            cohort_checks(changed, self.sources, self.targets)

    def test_demo_index_is_not_demo_count(self):
        series = repeat_summary(self.repeats, self.sources, self.targets[:8])
        self.assertEqual((series[0]["unseen_pct"], series[-1]["unseen_pct"]), (52.1875, 43.75))
        self.assertTrue(all(r["pretrain_pct"] == 83 and r["demos_per_fit"] == 1 for r in series))
        with self.assertRaises(ValueError):
            repeat_summary(self.repeats[:-1] + [self.repeats[0]], self.sources, self.targets[:8])

    def test_trial_integrity(self):
        before = {
            (0, i): dict(
                task=0,
                index=i,
                seed=7,
                success=False,
                steps=400,
                head="5",
                mode="auto_old",
                initial_sha="a" * 64,
                action_sha="e" * 64,
                state_sha="f" * 64,
            )
            for i in range(20)
        }
        after = deepcopy(before)
        for r in after.values():
            r["mode"] = "auto_new"

        def compare(sample):
            return compare_trials("SmolVLA", 0, "5_to_90", "unseen", [0], before, sample, {0: "ROOM1"})

        self.assertEqual(compare(after)[0]["same_trace_on_same_route"], 20)
        for field, value in [
            ("seed", 8),
            ("initial_sha", "b" * 64),
            ("state_sha", "b" * 64),
            ("success", True),
            ("mode", "auto_old"),
        ]:
            changed = deepcopy(after)
            changed[0, 0][field] = value
            with self.assertRaises(ValueError):
                compare(changed)
        before[0, 0]["reused_before"] = True
        with self.assertRaises(ValueError):
            compare(after)
