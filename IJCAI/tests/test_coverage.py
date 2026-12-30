import json
import unittest

from analysis.coverage import MODELS, ROOT, compare, coverage, dataset
from analysis.robustness import cohort_checks


class CoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = json.loads((ROOT / "experiments/libero85.json").read_text())
        cls.targets = cfg["unseen"]
        cls.rows = dataset(ROOT / "results", "growth_tasks")
        cls.plan = cohort_checks(dataset(ROOT / "results", "task_selection"), cfg["pretrain"], cls.targets)

    def test_thresholds(self):
        tests = compare(self.rows, self.plan, self.targets)
        table = {(r["model"], r["subset"], r["min_successes_of_20"]): r for r in coverage(tests)}
        a, b = MODELS
        self.assertEqual([table[m, "all", 10]["qualifying_from_zero"] for m in MODELS], [15, 18])
        self.assertEqual([table[m, "all", 1]["qualifying_after"] for m in MODELS], [58, 56])
        self.assertEqual([table[m, "strict_subset", 10]["qualifying_from_zero"] for m in MODELS], [10, 11])
        hits = {
            m: {r["task"] for r in tests if r["model"] == m and r["before"] == 0 and r["after"] >= 10}
            for m in MODELS
        }
        self.assertEqual(hits[a] & hits[b], {20, 22, 28, 42, 43, 60, 76})

    def test_paired_family(self):
        tests = compare(self.rows, self.plan, self.targets)
        self.assertEqual(len(tests), 170)
        self.assertEqual(
            [sum(r["model"] == m and r["holm_p"] < 0.05 for r in tests) for m in MODELS], [11, 10]
        )
        sorted_rows = sorted(tests, key=lambda x: x["exact_p"])
        self.assertAlmostEqual(sorted_rows[0]["holm_p"], 170 * 2 / 2**20)
        self.assertEqual([r["holm_p"] for r in sorted_rows], sorted(r["holm_p"] for r in tests))
        self.assertTrue(all(r["exact_p"] <= r["holm_p"] <= 1 for r in tests))

    def test_missing_duplicate_or_inconsistent(self):
        rows = [
            r
            for r in self.rows
            if r["comparison"] == "5_to_90" and r["split"] == "unseen" and r["offset"] == "20"
        ]
        for invalid in [rows[:-1], rows + [rows[0]], rows[:-1] + [dict(rows[-1], after=21)]]:
            with self.assertRaises(ValueError):
                compare(invalid, self.plan, self.targets)
