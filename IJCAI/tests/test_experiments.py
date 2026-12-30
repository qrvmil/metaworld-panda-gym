import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from analysis.approach import approach, summarize
from analysis.metaworld import rates as metaworld_rates
from analysis.panda import source_rates
from analysis.tables import panda_transfer
from analysis.transfer import exact_mcnemar, paired_tests
from report import aggregate, libero_starts, matched, read_trials, validate_resume
from run import EXPERIMENTS, environment, jobs, label, parse


class Experiments(unittest.TestCase):
    def test_panda_source_distance(self):
        rows = [
            dict(
                task=t,
                seed=i,
                distance_cm=i,
                initial_success=int(i < 2),
                shared=0,
                ema_pretrain=0,
                specialist=1,
                bank=int(i <= 25),
                expanded=int(i <= 25),
                collector=1,
                diagnostic_bank_80=1,
            )
            for t in ("PandaPush-v3", "PandaPickAndPlace-v3")
            for i in range(50)
        ]
        stats = source_rates(rows)
        self.assertEqual(
            [(r["group"], r["starts"], r["bank_sr_pct"]) for r in stats[:4]],
            [("all", 50, 52.0), ("nontrivial", 48, 50.0), ("near", 24, 100.0), ("far", 24, 0.0)],
        )
        self.assertEqual(stats[-1]["median_split_cm"], 25.5)
        rows[0]["diagnostic_bank_80"] = 0
        with self.assertRaises(ValueError):
            source_rates(rows)

    def test_plans(self):
        for path in EXPERIMENTS.glob("*.json"):
            args = parse([path.stem])
            steps = list(jobs(args))

            def group(stage):
                return [cmd for tag, _, cmd in steps if tag == stage]

            src, dst = args.spec["pretrain"], args.spec["unseen"]
            self.assertTrue(set(src).isdisjoint(dst))
            for stage, tasks in (("pretrain", src), ("adapt", dst), ("eval", src + dst)):
                for command in group(stage):
                    start = command.index("--tasks") + 1
                    self.assertEqual(command[start : start + len(tasks)], tasks)
                    self.assertTrue(command[start + len(tasks)].startswith("--"))
            self.assertEqual(group("adapt")[0][group("adapt")[0].index("--sizes") + 1], 1)
            self.assertEqual(len(group("eval")), 2)
            self.assertIn("auto_old", group("eval")[0])
            self.assertIn("auto_new", group("eval")[1])

    def test_cross_model_panel(self):
        pi = parse(["libero85"])
        smol = parse(["libero85", "--model", "smolvla"])
        self.assertEqual(pi.spec, smol.spec)
        self.assertEqual((pi.workers, smol.workers, pi.spec["offset"]), (4, 4, 20))
        self.assertNotEqual(pi.root, smol.root)
        self.assertEqual(len(set(pi.spec["pretrain"] + pi.spec["unseen"])), 90)
        for stage, _, cmd in jobs(pi):
            if stage == "eval":
                self.assertEqual(cmd[cmd.index("--offset") + 1], 20)
        self.assertIn(("adapt", "models.smolvla.bank", ["adapt"]), list(jobs(smol)))
        full = parse(["libero8", "--model", "smolvla", "--method", "full-sft"])
        self.assertEqual([cmd[0] for stage, _, cmd in jobs(full) if stage == "eval"], ["parent", "full"])
        self.assertNotIn("models.smolvla.bank", [module for _, module, _ in jobs(full)])
        self.assertEqual(parse(["libero8"]).spec.get("offset", 0), 0)

    def test_metaworld_pick_changes_only_one_source_slot(self):
        old = parse(["metaworld"])
        new = parse(["metaworld_pick"])
        self.assertEqual(new.spec["pretrain"], [110 if t == 101 else t for t in old.spec["pretrain"]])
        self.assertEqual(new.spec["unseen"], [t for t in old.spec["unseen"] if t != 110])
        self.assertIn(109, new.spec["unseen"])
        self.assertEqual(new.spec["trials"], old.spec["trials"])
        self.assertEqual(environment(new)["VLA_WRIST"], "0")
        self.assertNotEqual(new.root, old.root)
        for stage, _, cmd in jobs(new):
            if stage == "adapt":
                self.assertNotIn("--base-head", cmd)
                self.assertEqual(cmd[cmd.index("--first") + 1], 1)
            if stage in ("pretrain", "merge") and "--tasks" in cmd:
                self.assertNotIn(109, cmd)

    def test_push_is_not_averaged_with_the_controls(self):
        row = dict(panel="Push", steps=200, starts=50, standard=7, pick_bank=10, gains=6, losses=3)
        result = metaworld_rates([row])[0]
        self.assertEqual(
            (result["standard_sr_pct"], result["pick_bank_sr_pct"], result["change_pp"]), (14.0, 20.0, 6.0)
        )
        for bad in (dict(starts=250), dict(losses=4), dict(gains=15, losses=12)):
            with self.assertRaises(ValueError):
                metaworld_rates([row | bad])

    def test_unreached_objects_stay_in_the_success_denominator(self):
        meta = dict(
            task=109,
            name="push-v3",
            split="unseen",
            demo_records=[dict(info=dict(objects=[[0, 0, 0]]))],
            eval_records=[dict(seed=42, condition="a", info=dict(objects=[[0.1, 0, 0]], goal=[0.1, 0.2, 0]))],
        )
        trial = dict(
            task=109,
            index=0,
            motion=dict(episode_seed=42, condition="a"),
            steps=1,
            success=False,
            head="auto_new_109",
        )
        close = approach(trial, meta, [[0, 0, 0.025, 0.1, 0, 0]])
        high = approach(trial, meta, [[0, 0, 0.1, 0.1, 0, 0]])
        row = summarize([close] * 40 + [high] * 10, "standard", 200, meta)
        self.assertEqual((row["starts"], row["reached_height"], row["far_x_closer_to_demo"]), (50, 40, 40))
        self.assertEqual(row["hand_dx_per_10cm"], "")
        with self.assertRaises(ValueError):
            approach(trial, meta, [[0, 0, 0.025, 0.1, 0.2, 0]])

    def test_matched_success_inference(self):
        self.assertEqual(exact_mcnemar(0, 0), 1.0)
        self.assertEqual(exact_mcnemar(5, 0), 0.0625)
        self.assertAlmostEqual(exact_mcnemar(15, 5), 0.04138946533203125)
        self.assertEqual(exact_mcnemar(5, 15), exact_mcnemar(15, 5))
        rows = [
            dict(task="Push", steps=s, starts=50, gains=g, losses=0)
            for s, g in ((200, 5), (500, 8), (1000, 0))
        ]
        checks = paired_tests(rows, "Push")
        self.assertEqual([x["holm_p"] for x in checks], [0.125, 3 / 128, 1])
        with self.assertRaises(ValueError):
            paired_tests(rows + [rows[0]], "Push")

    def test_panda_id_mapping(self):
        cfg = parse(["panda2"]).spec
        ref = json.loads((EXPERIMENTS.parent / "benchmarks/reference.json").read_text())["panda_gym"]
        self.assertEqual(
            [ref["names"][idx] for idx in cfg["pretrain"]], ["PandaPush-v3", "PandaPickAndPlace-v3"]
        )
        self.assertEqual(cfg["unseen"], [0, 2, 4, 5])
        self.assertEqual(cfg["trials"], 50)

    def test_wrist_pretraining_has_the_same_three_target_controls(self):
        previous = parse(["panda2"])
        updated = parse(["panda3"])
        self.assertEqual(updated.spec["pretrain"], [1, 3, 5])
        self.assertEqual(updated.spec["unseen"], [t for t in previous.spec["unseen"] if t != 5])
        self.assertEqual(environment(updated)["VLA_WRIST"], "1")
        self.assertEqual(environment(previous)["VLA_WRIST"], "0")
        self.assertNotIn("benchmarks.wrist_demo", {cmd for _, cmd, _ in jobs(updated)})
        self.assertEqual(label(updated), "head")
        self.assertNotEqual(updated.root, previous.root)

    def test_pose_controller_preserves_panda3_protocol(self):
        old = parse(["panda3"])
        pose = parse(["panda_pose"])
        self.assertEqual(pose.spec, dict(old.spec, pose_all=True))
        self.assertEqual(environment(old)["VLA_POSE_ALL"], "0")
        self.assertEqual(environment(pose)["VLA_POSE_ALL"], "1")
        self.assertEqual(environment(pose)["VLA_WRIST"], "1")
        self.assertEqual(list(jobs(old)), list(jobs(pose)))
        self.assertNotEqual(pose.root, old.root)

    def test_optimizer_snapshots_do_not_change_evaluation(self):
        a = list(jobs(parse(["panda_pose"])))
        b = list(jobs(parse(["panda_pose", "--resume-every", "0"])))
        self.assertEqual([x for x in a if x[0] != "pretrain"], [x for x in b if x[0] != "pretrain"])
        command = next(x[2] for x in b if x[0] == "pretrain")
        self.assertEqual(command[command.index("--resume-every") + 1], 0)

    def test_base_control_changes_training_initialization_but_keeps_all_candidates(self):
        default = parse(["metaworld"])
        alternate = parse(["metaworld", "--no-surrogate"])
        self.assertEqual(default.spec, alternate.spec)
        self.assertNotEqual(label(default), label(alternate))
        for args in (default, alternate):
            for stage, _, cmd in jobs(args):
                if stage == "adapt" or "auto_new" in cmd:
                    self.assertEqual("--base-head" in cmd, args.no_surrogate)
                if "auto_new" in cmd:
                    start = cmd.index("--expand") + 1
                    self.assertEqual(cmd[start : start + 6], args.spec["unseen"])

    def test_one_fit_many_steps(self):
        args = parse(["panda5", "all", "--wrist", "--steps", "2000", "200", "500", "200"])
        plan = list(jobs(args))
        self.assertEqual(sum(stage == "adapt" for stage, _, _ in plan), 1)
        self.assertEqual(sum(stage == "eval" for stage, _, _ in plan), 4)
        self.assertEqual(args.steps, [200, 500, 2000])
        self.assertIn("benchmarks.wrist_demo", {cmd for _, cmd, _ in plan})

    def test_controlled_baselines(self):
        for params in (
            ["--method", "lora"],
            ["--method", "full-sft"],
            ["--method", "full-sft", "--reset-task", "48"],
        ):
            plan = list(jobs(parse(["libero8", *params])))
            self.assertEqual(len([s for s, _, _ in plan if s == "adapt"]), 1)
        with contextlib.redirect_stderr(io.StringIO()):
            for params in (
                ["panda2", "--method", "full-sft"],
                ["libero8", "--method", "full-sft", "--reset-task", "50"],
                ["libero8", "--wrist"],
                ["metaworld", "--depth", "3", "--method", "lora"],
            ):
                with self.assertRaises(SystemExit):
                    parse(params)


class Reporting(unittest.TestCase):
    def test_nontrivial_and_macro(self):
        rows = {}
        for tid, flags in enumerate(((True, False), (True, True), (True, False))):
            for i, ok in enumerate(flags):
                rows[tid, i] = dict(success=ok, motion=dict(initial_success=i == 0))
        data, summary = aggregate(rows, [0], [1, 2])
        self.assertEqual(summary, {"Pretrain": 50.0, "Unseen": 75.0})
        self.assertEqual(data[0]["nontrivial_sr"], 0.0)
        self.assertEqual(data[1]["nontrivial_sr"], 100.0)
        self.assertEqual(data[2]["nontrivial_n"], 1)

    def test_panda_comparison_uses_only_common_targets(self):
        rows = [
            dict(
                intervention="add_flip",
                steps=200,
                task=task,
                starts=50,
                before_successes=15,
                after_successes=20,
                gains=9,
                losses=4,
                before_nontrivial=15,
                after_nontrivial=20,
                nontrivial_starts=50,
            )
            for task in ("Reach", "Slide", "Stack")
        ]
        mean = panda_transfer(rows)[-1]
        self.assertEqual((mean["from_sr_pct"], mean["to_sr_pct"], mean["change_pp"]), (30, 40, 10))
        for bad in [rows[:-1], [*rows, dict(rows[0], task="Flip")], [dict(rows[0], losses=0), *rows[1:]]]:
            with self.assertRaises(ValueError):
                panda_transfer(bad)

    def test_pose_reports_reject_fixed_wrist_and_gripper_drift(self):
        cfg = dict(
            suite="panda_gym",
            resolution=256,
            tasks=[1],
            pretrain=[1],
            unseen=[2],
            trials=1,
            seed=7,
            replan=5,
            flow_steps=10,
            pair_modes=True,
            wrist_pretrain=True,
            pose_all=True,
            wrist=True,
        )
        motion = dict(
            episode_seed=10,
            condition="state",
            success=False,
            setup_only=False,
            stopped=True,
            steps=50,
            controller="PandaPushJoints-v3",
            native_action_dim=7,
        )
        sample = dict(
            task=1,
            mode="auto_old",
            head="1",
            scores={"1": 1.0},
            suite="panda_gym",
            index=0,
            seed=7,
            initial_sha="image",
            success=False,
            steps=50,
            motion=motion,
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config.json").write_text(json.dumps(cfg))
            for dim in [7, 3, 8]:
                motion["native_action_dim"] = dim
                (root / "trials.jsonl").write_text(json.dumps(sample) + "\n")
                if dim == 7:
                    self.assertEqual(len(read_trials(root, cfg, [1], "auto_old")), 1)
                else:
                    with self.assertRaises(ValueError):
                        read_trials(root, cfg, [1], "auto_old")

    def test_changed_starts_and_duplicate_rollouts_are_errors(self):
        sample = dict(
            task=1,
            mode="auto_old",
            head="1",
            scores={"1": 1.0},
            suite="libero_90",
            index=3,
            seed=7,
            initial_sha="a",
            success=True,
            steps=15,
        )
        with self.assertRaises(ValueError):
            matched({(1, 3): sample}, {(1, 3): dict(sample, initial_sha="b")})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = dict(
                suite="libero_90",
                resolution=128,
                tasks=[1],
                pretrain=[1],
                unseen=[2],
                trials=2,
                seed=7,
                replan=5,
                flow_steps=10,
                pair_modes=True,
            )
            (root / "config.json").write_text(json.dumps(cfg))
            for count in (1, 2):
                (root / "trials.jsonl").write_text((json.dumps(sample) + "\n") * count)
                with self.assertRaises(ValueError):
                    read_trials(root, cfg, [1], "auto_old", run_root=root)

    def test_libero_uses_the_actual_held_out_start_list(self):
        cfg = dict(
            suite="libero_90",
            resolution=128,
            tasks=[1],
            pretrain=[1],
            unseen=[2],
            trials=2,
            seed=7,
            replan=5,
            flow_steps=10,
            pair_modes=True,
            offset=1,
        )
        row = dict(
            task=1,
            mode="auto_old",
            head="1",
            scores={"1": 1.0},
            suite="libero_90",
            seed=7,
            initial_sha="a",
            success=True,
            steps=15,
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "results/head/before"
            out.mkdir(parents=True)
            data = root / "data/archive/libero_90-1"
            data.mkdir(parents=True)
            (data / "meta.json").write_text(
                json.dumps(dict(suite="libero_90", task=1, starts=[6, 3, 7, 0], excluded=[1, 2]))
            )
            (out / "config.json").write_text(json.dumps(dict(cfg, task_root="data/archive")))

            def read(ids):
                (out / "trials.jsonl").write_text("".join(json.dumps(dict(row, index=i)) + "\n" for i in ids))
                return read_trials(out, cfg, [1], "auto_old", run_root=root)

            self.assertEqual(set(read([7, 3])), {(1, 7), (1, 3)})
            for ids in ([6, 3], [7, 0], [1, 2], [True, 3], [3.0, 7]):
                with self.assertRaises(ValueError):
                    read(ids)
            (data / "meta.json").unlink()
            with self.assertRaisesRegex(ValueError, "Missing LIBERO"):
                read([3, 7])

    def test_smol_single_uses_smol_metadata(self):
        cfg = dict(
            suite="libero_90",
            resolution=128,
            tasks=[1],
            pretrain=[1],
            unseen=[2],
            trials=1,
            seed=7,
            replan=5,
            flow_steps=10,
            pair_modes=True,
        )
        row = dict(
            task=1,
            mode="single",
            head="single",
            scores=None,
            suite="libero_90",
            index=9,
            seed=7,
            initial_sha="a",
            success=True,
            steps=15,
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for path, i in (("data/smol", 9), ("data", 3)):
                data = root / path / "libero_90-1"
                data.mkdir(parents=True)
                (data / "meta.json").write_text(json.dumps(dict(suite="libero_90", task=1, starts=[i])))
            (root / "config.json").write_text(json.dumps(cfg))
            (root / "trials.jsonl").write_text(json.dumps(row) + "\n")
            self.assertIn((1, 9), read_trials(root, cfg, [1], "single", model="smolvla", run_root=root))
            with self.assertRaisesRegex(ValueError, "Wrong LIBERO starts"):
                read_trials(root, cfg, [1], "single", run_root=root)

    def test_invalid_libero_split_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / "libero_90-1"
            data.mkdir()
            meta = dict(suite="libero_90", task=1, starts=[1, 4, 0, 9], excluded=[2])
            for bad in [
                dict(task=2),
                dict(suite="other"),
                dict(starts=[4, 4, 1]),
                dict(starts=[1, 2, 4]),
                dict(starts=[1, 4]),
                dict(starts=[1, -1, 4]),
            ]:
                (data / "meta.json").write_text(json.dumps(meta | bad))
                with self.assertRaises(ValueError):
                    libero_starts(folder, 1, 1, 2)

    def test_resume_rejects_stray_cached_starts(self):
        r = dict(task=1, mode="auto_new", index=3, seed=7, suite="libero_90")

        def cached(rows):
            return validate_resume(rows, [1], ["auto_new"], {1: [3, 7]}, "libero_90", 7)

        self.assertEqual(cached([r]), {(1, "auto_new", 3)})
        for bad in [
            dict(index=1),
            dict(index=3),
            dict(suite="another"),
            dict(seed=9),
            dict(mode="auto_old"),
            dict(task=2),
        ]:
            with self.assertRaises(ValueError):
                cached([r, r | bad])


if __name__ == "__main__":
    unittest.main()
