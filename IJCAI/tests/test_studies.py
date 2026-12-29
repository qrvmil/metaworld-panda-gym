import contextlib
import csv
import io
import json
import shlex
import tempfile
import unittest
from pathlib import Path

from analysis.panda_starts import control
from run import ROOT, main
from studies.libero_shift.experiment import ADDED, INDUSTRY, SOURCES, industry_results


class StudyTests(unittest.TestCase):
    def test_index(self):
        with (ROOT / "EXPERIMENTS.csv").open(newline="") as stream:
            tasks = list(csv.DictReader(stream))
        self.assertTrue(all(None not in row and None not in row.values() for row in tasks))
        commands = {row["Command"] for row in tasks}
        self.assertEqual(len(tasks), len(commands))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            main(["--list"])
        self.assertEqual(len(output.getvalue().splitlines()), len(tasks))
        for name in ("libero_x", "libero_plus", "libero_industry"):
            self.assertTrue(any(shlex.split(cmd)[:3] == ["python", "run.py", name] for cmd in commands))
            with contextlib.redirect_stdout(io.StringIO()) as output:
                main([name])
            self.assertIn("Stages", output.getvalue())

    def test_no_industry_adaptation(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["libero_industry", "adapt"])

    def test_industry_report_requires_all_paired_starts_and_terminal_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            cfg = dict(
                expand=list(ADDED),
                industry_updates=0,
                smoke=False,
                seed=7,
                replan=5,
                flow_steps=10,
                workers=2,
                resolution=128,
                tasks=[dict(task=t, horizon=n) for t, n in INDUSTRY.items()],
            )
            (out / "config.json").write_text(json.dumps(cfg))
            scores = dict.fromkeys([*map(str, SOURCES), *[f"auto_new_{t}" for t in ADDED]], 0.0)
            rows = [
                dict(
                    task=t,
                    index=i,
                    steps=h,
                    success=False,
                    mode="auto_new",
                    head=str(SOURCES[0]),
                    seed=7,
                    scores=scores,
                    pcr_transfer=0,
                    pcr_slotting=0,
                )
                for t, h in INDUSTRY.items()
                for i in range(10)
            ]
            summary = {
                str(t): dict(n=10 if t != "all" else 30, success=0, pcr_transfer=0, pcr_slotting=0)
                for t in [*INDUSTRY, "all"]
            }
            (out / "summary.json").write_text(json.dumps(summary))

            def write():
                (out / "trials.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

            write()
            self.assertEqual(industry_results(out)[-1]["starts"], 30)
            rows[0]["steps"] -= 1
            write()
            with self.assertRaises(AssertionError):
                industry_results(out)
            rows[0] = rows[1]
            write()
            with self.assertRaises(AssertionError):
                industry_results(out)

    def test_panda_control_rejects_action_drift(self):
        trial = dict(
            suite="panda_gym",
            index=0,
            task=1,
            seed=7,
            mode="auto_old",
            head="1",
            steps=50,
            success=False,
            initial_sha="obs",
            action_sha="plan",
            motion=dict(
                condition="pose",
                episode_seed=123,
                stopped=True,
                native_action_sha="action",
                initial_success=False,
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            original, copy = Path(tmp) / "original", Path(tmp) / "copy"
            for path in (original, copy):
                path.mkdir()
                (path / "trials.jsonl").write_text(json.dumps(trial))
            with contextlib.redirect_stdout(io.StringIO()):
                control(copy, original, [1], "auto_old", 1)
            trial["motion"]["native_action_sha"] = "drift"
            (copy / "trials.jsonl").write_text(json.dumps(trial))
            with self.assertRaises(AssertionError):
                control(copy, original, [1], "auto_old", 1)
