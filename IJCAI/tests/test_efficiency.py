import csv
import unittest

from analysis.bank_cost import summarize
from analysis.efficiency import ROOT, ROUTE, inference, task_cost, timing


def rows(name):
    with (ROOT / f"results/data/{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def measurements():
    levels = []
    for n in (5, 13, 90):
        counts = [100, 24, 24, 40, 2 * n] + ([40, 40] if n > 5 else [])
        levels.append(
            dict(
                heads=n,
                distinct_private_blocks=n - 5,
                pinned_added_bytes=46149632 * (n - 5),
                table_bytes=n * 16384,
                owners={"46": n},
                cuda_added_bytes=0,
                peak_mib=1,
                timing_ms={
                    k: dict(n=count, p10=1, median=2, p90=3)
                    for k, count in zip(ROUTE[: len(counts)], counts, strict=True)
                },
            )
        )
    return dict(
        graph_reused=True, restored_source_output=True, resolution=128, sample_sha="a" * 64, levels=levels
    )


class EfficiencyTests(unittest.TestCase):
    def test_device_panel(self):
        data = rows("timing")
        head, full = timing(data)
        self.assertAlmostEqual(head["mean_task_s"], 7.23522)
        self.assertAlmostEqual(head["amortized_ms_per_update"], 36.1761)
        self.assertAlmostEqual(full["mean_task_s"], 142.77525)
        self.assertEqual(full["mean_loop_ms_per_update"], "")
        self.assertAlmostEqual(full["peak_allocated_gib"], 63.35483)
        data[4]["cache_s"] = "0"
        with self.assertRaises(ValueError):
            list(timing(data))

    def test_pairing(self):
        full = dict(
            task=48,
            demo_ids=[1],
            frames=23,
            examples=1600,
            schedule_sha="schedule",
            changed_probe_entries={"a": 1},
            history=[dict(step=200, train_s=200, peak_mib=1024)],
        )
        head = dict(
            full,
            gpu="test",
            optimizer_steps=200,
            trainable=23074816,
            backward_params=23074816,
            depth=1,
            mode="frozen_prefix",
            route=dict(method="shared", source_demo=1, donor="81", route_ms=125),
            total_ms=8000,
            train_ms=6000,
            prefix_cache_ms=1000,
            optimizer_init_ms=1000,
            peak_mib=512,
            donor="81",
        )
        self.assertEqual(task_cost(8, head, full, "test")["head_s"], 8.125)
        for k, v in [
            ("gpu", "different"),
            ("schedule_sha", "wrong"),
            ("examples", 800),
            ("depth", 3),
            ("sampling", "late20"),
        ]:
            with self.assertRaises(ValueError):
                task_cost(8, dict(head, **{k: v}), full, "test")

    def test_stages(self):
        data = rows("bank_stages")
        stages = list(summarize(data))
        self.assertEqual([r["count"] for r in stages], [1, 5, 1, 85])
        self.assertAlmostEqual(stages[1]["total_s"], 645.64)
        self.assertAlmostEqual(stages[3]["total_s"], 448.50692)
        data[-1] = data[-2]
        with self.assertRaises(ValueError):
            list(summarize(data))

    def test_inference(self):
        bench = measurements()
        self.assertAlmostEqual(list(inference(bench))[-1]["extra_host_mib"], 85 * 46149632 / 2**20)
        for key in ["graph_reused", "restored_source_output"]:
            with self.assertRaises(ValueError):
                list(inference(dict(bench, **{key: False})))
        bench["levels"][-1]["timing_ms"]["lookup"]["n"] = 1
        with self.assertRaises(ValueError):
            list(inference(bench))
