import json
import unittest
from copy import deepcopy

from analysis.growth import ROOT, dataset
from analysis.history import (
    BANK,
    FULL,
    PRIVATE,
    device_panels,
    pilot_stages,
    same_device_intervals,
    smol_history,
    transitions,
)
from analysis.tables import tex


class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = {n: json.loads((ROOT / "experiments" / f"libero{n}.json").read_text()) for n in (8, 12)}
        cls.old = cls.cfg[8]["pretrain"]
        cls.new = cls.cfg[8]["unseen"]
        data = ROOT / "results"
        cls.history = dataset(data, "smol_history")
        cls.private = dataset(data, "smol_private")
        cls.stages = dataset(data, "pilot_stages")
        cls.scores = dataset(data, "same_device")
        cls.timing = dataset(data, "timing")

    def test_acquisition(self):
        rows = smol_history(self.history, self.private, self.old, self.new)
        follow, end = rows[-2:]
        self.assertEqual((follow["episode_pairs"], follow["lost"], follow["second_sr_pct"]), (140, 62, 0))
        self.assertEqual((end["first_sr_pct"], end["second_sr_pct"]), (38.75, 0))
        self.assertEqual(sum(int(r["private"]) for r in self.private if r["split"] == "unseen"), 63)
        with self.assertRaises(ValueError):
            smol_history(self.history[:-1], self.private, self.old, self.new)
        broken = deepcopy(self.history)
        broken[-1]["last"] = "51"
        with self.assertRaises(ValueError):
            smol_history(broken, self.private, self.old, self.new)
        with self.assertRaises(ValueError):
            smol_history(self.history, self.private[:-1] + [self.private[-2]], self.old, self.new)

    def test_earlier_tasks(self):
        data = pilot_stages(self.stages, self.old, self.new)
        by_key = {(r["method"], r["split"]): r for r in data}
        self.assertEqual(by_key[BANK, "unseen"]["kept"], 32)
        self.assertEqual(by_key[FULL, "unseen"]["lost"], 11)
        self.assertEqual(by_key[BANK, "pretrain"]["identical_actions"], 100)
        with self.assertRaises(ValueError):
            pilot_stages(self.stages + self.stages[:1], self.old, self.new)
        for args in [(21, 20, 0, 1, 1), (0, 3, 3, 0, 18), (15, 5, 0, 11, 0)]:
            with self.assertRaises(ValueError):
                transitions(*args)

    def test_two_streams(self):
        values = device_panels(self.scores, self.timing, self.cfg)
        combined = {r["method"]: r["unseen_sr_pct"] for r in values if r["panel"] == "8 + 12"}
        self.assertEqual(combined, {FULL: 10.5, PRIVATE: 37.0, BANK: 39.25})
        with self.assertRaises(ValueError):
            device_panels(self.scores[:-1], self.timing, self.cfg)
        with self.assertRaises(ValueError):
            device_panels(self.scores, self.timing[:-1] + [self.timing[0]], self.cfg)
        broken = deepcopy(self.scores)
        broken[0]["panel"] = "20"
        with self.assertRaises(ValueError):
            device_panels(broken, self.timing, self.cfg)

    def test_device_intervals(self):
        plan = dataset(ROOT / "results", "task_selection")
        rows = same_device_intervals(self.scores, plan)
        pooled = [r for r in rows if r["panel"] == "8 + 12"]
        self.assertEqual([r["difference_pp"] for r in pooled], [26.5, 28.75, 2.25])
        self.assertTrue(all(r["scenes"] == 13 for r in pooled))
        self.assertLess(pooled[-1]["low_pp"], 0)
        self.assertGreater(pooled[-1]["high_pp"], 0)
        with self.assertRaises(ValueError):
            same_device_intervals(self.scores[:-1], plan)
        with self.assertRaises(ValueError):
            same_device_intervals(self.scores, plan[:-1])

    def test_caption(self):
        table = tex("Sample", "sample", ["Setting", "Score"], [["Model", "0.5"]], "lr")
        self.assertLess(table.index(r"\end{tabular*}"), table.index(r"\caption{"))
        self.assertLess(table.index(r"\caption{"), table.index(r"\label{"))
