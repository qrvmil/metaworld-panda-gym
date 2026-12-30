import csv
import unittest

from analysis.push import ROOT, error_degrees, side, summarize


class PushTests(unittest.TestCase):
    def test_angles_stop_at_first_crossing(self):
        positions = [(0.01, 0, 0), (0, 0.03, 0), (0.09, 0, 0)]
        self.assertEqual(error_degrees((0, 0, 0), (1, 0, 0), positions, 3), 90)
        self.assertEqual(error_degrees((0, 0, 0), (1, 0, 0), positions, 8), 0)
        self.assertEqual(error_degrees((0, 0, 0), (1, 0, 0), positions, 10), "")
        self.assertEqual([side(i) for i in (-6, -5, 0, 5, 6)], [-1, 0, 0, 0, 1])

    def test_paired_push(self):
        with (ROOT / "results/data/metaworld_push_starts.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        report = list(summarize(rows))
        self.assertEqual(report[0]["sr_pct"], 64)
        self.assertEqual(report[1]["sr_pct"], 18)
        self.assertEqual(
            (report[1]["gains"], report[1]["losses"], report[1]["losses_moved_8cm"]), (1, 24, 18)
        )
        self.assertEqual(report[1]["both_moved_8cm"], 32)
        self.assertEqual(report[1]["left_sr_pct"], 0)
        for changed in [
            rows[:-1],
            rows + [rows[0]],
            [*rows[:-1], dict(rows[-1], target_dx_cm=200)],
            [*rows[:-1], dict(rows[-1], route="110")],
        ]:
            with self.assertRaises(ValueError):
                list(summarize(changed))
