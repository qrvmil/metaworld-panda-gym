"""CPU tests of X configuration, paired physical starts and worker logic."""

import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks import sim
from studies.libero_x import evaluate as e
from studies.libero_x import support as x
from studies.libero_x import worker as w


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def proof(index=0):
    return dict(
        physics_sha=digest(str(index)),
        components=dict(state="s", model="m", controller="c"),
        simulator_seed=index,
        states_sha256="s" * 64,
        bddl_sha256="b" * 64,
        init_sha256="i" * 64,
        orientation="raw",
        zero_warmup=True,
        control_freq=20,
        horizon=1200,
    )


def support(root):
    folder = root / "libero_x-1000"
    folder.mkdir(parents=True)
    np.savez(
        folder / "arrays.npz",
        actions=np.array([[0.1] * 6 + [-1.0], [0.2] * 6 + [1.0], [0.3] * 6 + [1.0]], np.float32),
    )
    meta = dict(
        task=1000,
        suite=x.SUITE,
        source_task_index=0,
        source_episode_index=0,
        prompt=x.SPECS[0][4],
        expected_language=x.SPECS[0][4],
        train=[1],
        support_only=1,
        native_resolution=256,
        orientation="raw",
        controller="OSC_POSE",
        source_fps=10,
        simulator_control_freq=20,
        starts=[0, 1],
        states_shape=[2, 12],
        states_dtype="float64",
        states_sha256="s" * 64,
        n=3,
        bddl_relative="scene.bddl",
        init_relative="scene.init",
        bddl_sha256="b" * 64,
        init_sha256="i" * 64,
        outputs={"arrays.npz": x.sha(folder / "arrays.npz")},
    )
    x.dump(folder / "meta.json", meta)
    manifest = dict(
        suite=x.SUITE,
        dataset_revision=x.DATA_REVISION,
        code_revision=x.CODE_REVISION,
        original_tasks=[0],
        tasks=[1000],
        orientation="raw",
        lookup={
            "1000": dict(
                folder=folder.name,
                original_task=0,
                bddl_relative="scene.bddl",
                init_relative="scene.init",
                meta_sha256=x.sha(folder / "meta.json"),
            )
        },
    )
    x.dump(root / "manifest.json", manifest)
    return meta


def configs(root):
    support(root / "support")
    return {
        phase: e.configuration(phase, root / "support", out=root / phase, workers=1)
        for phase in ("old", "new", "fixed")
    }


def fixture(root):
    all_cfg = configs(root)
    for phase in ("old", "new"):
        cfg = all_cfg[phase]
        cfg.out.mkdir()
        x.dump(
            cfg.out / "config.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(cfg).items()}
        )
        rows, cells = [], {}
        for task in cfg.tasks:
            for mode in cfg.modes:
                for index in range(cfg.trials):
                    labels = list(map(str, e.OLD)) + (["auto_new_1000"] if mode == "auto_new" else [])
                    head = str(task) if phase == "old" else "46" if mode == "auto_old" else "auto_new_1000"
                    scores = {k: float(k == head) for k in labels}
                    success = True if phase == "old" else mode == "auto_new" and index == 0
                    action = f"action{task}:{index}" if phase == "old" else f"action{task}:{index}:{mode}"
                    rows.append(
                        dict(
                            suite=cfg.suite,
                            task=task,
                            index=index,
                            seed=7,
                            mode=mode,
                            head=head,
                            scores=scores,
                            success=success,
                            steps=10,
                            initial_sha=digest(f"image{task}:{index}"),
                            action_sha=digest(action),
                            grasp=None if phase == "old" else dict(x=proof(index)),
                        )
                    )
                cells[f"{task}-{mode}"] = dict(
                    n=cfg.trials,
                    success=sum(r["success"] for r in rows if r["task"] == task and r["mode"] == mode),
                )
        (cfg.out / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        x.dump(cfg.out / "summary.json", dict(gpu="test-device", cells=cells))
    return all_cfg


class FakeEnv:
    def __init__(self):
        self.seed_value = None
        self.reset_count = 0
        self.steps = 0
        self.closed = False
        self.state = None
        self.env = SimpleNamespace(
            _observables={
                key: SimpleNamespace(_sensor=lambda cache: None)
                for key in ("agentview_image", "robot0_eye_in_hand_image")
            }
        )

    def obs(self):
        a = np.zeros((256, 256, 3), np.uint8)
        a[0, 0] = [11, 22, 33]
        a[-1, -1] = [44, 55, 66]
        return dict(agentview_image=a, robot0_eye_in_hand_image=a.copy())

    def seed(self, value):
        self.seed_value = value

    def reset(self):
        self.reset_count += 1

    def regenerate_obs_from_state(self, value):
        self.state = value.copy()
        return self.obs()

    def get_sim_state(self):
        return self.state.copy()

    def step(self, action):
        self.steps += 1
        return self.obs(), 0.0, False, {}

    def close(self):
        self.closed = True


class XEvaluation(unittest.TestCase):
    def test_namespace_and_full_enrollment(self):
        with tempfile.TemporaryDirectory() as work:
            cfg = configs(Path(work))
            self.assertEqual(cfg["new"].tasks, [1000])
            self.assertEqual(cfg["new"].expand_suite, "libero_x")
            self.assertEqual((cfg["new"].resolution, cfg["new"].trials, cfg["new"].horizon), (256, 2, 1200))
            self.assertEqual(
                (cfg["old"].suite, cfg["old"].tasks, cfg["old"].resolution, cfg["old"].horizon),
                ("libero_90", e.OLD, 128, 400),
            )
            self.assertEqual(cfg["fixed"].modes, ["b1"])
            with self.assertRaises(ValueError):
                e.configuration("new", Path(work) / "support", tasks=[23])
            with self.assertRaises(ValueError):
                e.configuration("new", Path(work) / "support", trials=3)

    def test_physical_pair_and_rgb_rejection(self):
        a = dict(initial_sha="a" * 64, grasp=dict(x=proof()))
        b = copy.deepcopy(a)
        e.matched_initial(a, b)
        b["grasp"]["x"]["components"]["controller"] = "changed"
        with self.assertRaisesRegex(ValueError, "physical reset"):
            e.matched_initial(a, b)
        b = copy.deepcopy(a)
        b["initial_sha"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "RGB"):
            e.matched_initial(a, b)

    def test_old_environment_restoration(self):
        env = dict(
            SIM_BACKEND="libero_x",
            SIM_PYTHONPATH="x-fork",
            LIBERO_CONFIG_PATH="x-config",
            X_BASE_SIM_PYTHONPATH="original",
            X_BASE_LIBERO_CONFIG_PATH="old-config",
        )
        with patch.dict(os.environ, env, clear=True):
            e.runtime("old", Path("unused"))
            self.assertNotIn("SIM_BACKEND", os.environ)
            self.assertEqual(os.environ["SIM_PYTHONPATH"], "original")
            self.assertEqual(os.environ["LIBERO_CONFIG_PATH"], "old-config")
        with patch.dict(os.environ, {"SIM_BACKEND": "libero_x"}, clear=True):
            with self.assertRaisesRegex(ValueError, "X_BASE"):
                e.runtime("old", Path("unused"))

    def test_paired_macro_report(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            cfg = fixture(root)
            result = e.report(cfg["old"].out, cfg["new"].out, root / "out")
            self.assertEqual(
                (result["groups"]["old"]["before_pct"], result["groups"]["old"]["after_pct"]), (100.0, 100.0)
            )
            self.assertEqual(result["groups"]["new"]["after_pct"], 50.0)
            self.assertAlmostEqual(result["all_tasks_mean_after_pct"], 550 / 6)
            self.assertTrue((root / "out.json").exists())
            self.assertTrue((root / "out.csv").exists())

    def test_report_changed_images_and_routes(self):
        for field in ("initial_sha", "head"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                cfg = fixture(root)
                path = cfg["new"].out / "trials.jsonl"
                rows = x.read(path, True)
                rows[-1][field] = "incorrect"
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                with self.assertRaises(ValueError):
                    e.report(cfg["old"].out, cfg["new"].out, root / "out")

    def test_worker_matches_official_init_and_vertical_flip(self):
        worker = object.__new__(w.XWorker)
        sim.Worker.__init__(worker, 256, False)
        worker.source = Path("unused")
        state = np.arange(24, dtype=np.float64).reshape(2, 12)
        meta = dict(
            task=1000,
            suite=x.SUITE,
            prompt="task",
            expected_language="task",
            starts=[0, 1],
            states_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
            states_shape=[2, 12],
            states_dtype="float64",
            init_relative="state.init",
            bddl_relative="task.bddl",
            orientation="raw",
            source_task_index=0,
            bddl_sha256="b" * 64,
            init_sha256="i" * 64,
        )
        worker.task_meta = lambda task: meta
        environments = []

        def create(path):
            env = FakeEnv()
            environments.append(env)
            return env

        worker.create_env = create
        with (
            patch.object(w, "load_states", return_value=state),
            patch.object(w, "initial_proof", return_value=proof(1)),
        ):
            a = worker.reset("libero_x", 1000, 1, 7, meta["states_sha256"], "task", "a")
            self.assertEqual((environments[0].seed_value, environments[0].steps), (1, 0))
            observed = np.frombuffer(a[0], np.uint8).reshape(2, 256, 256, 3)
            np.testing.assert_array_equal(observed[0], environments[0].obs()["agentview_image"][::-1, :])
            b = worker.reset("libero_x", 1000, 1, 7, meta["states_sha256"], "task", "b")
            self.assertTrue(environments[0].closed)
            self.assertEqual(a[0], b[0])
            self.assertEqual(len(environments), 2)
            self.assertEqual(worker.step([[0.0] * 6 + [-1.0]] * 5)[1], 5)
            worker.steps = 1199
            with self.assertRaisesRegex(ValueError, "horizon"):
                worker.step([[0.0] * 6 + [-1.0]] * 2)
        worker.close()


if __name__ == "__main__":
    unittest.main()
