import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from models.pi05.bank import Bank, Router
from models.pi05.evaluate import run_batch, trial_variant
from report import candidates, check_choice


class Routing(unittest.TestCase):
    def test_selects_from_observation_and_keeps_route_when_scene_changes(self):
        bank = Bank.__new__(Bank)
        bank.pin = False
        bank.source_keys = ["46"]
        bank.heads = {"46": {"weight": torch.tensor([2.0])}, "auto_new_48": {"weight": torch.tensor([7.0])}}
        bank.params = {"weight": torch.zeros(1)}
        bank.owner = dict.fromkeys(bank.heads, "46")
        bank.matrices = {}
        bank.mask = bank.resident = None
        bank.stats = dict(switches=0, mask_switches=0)
        bank.vision = lambda x: x.float()
        bank.lang = lambda v, text, features: (None, torch.cat([v, text.expand(len(v), -1)], dim=1))
        task = SimpleNamespace(
            id=48, suite="libero_90", meta={"starts": [0, 1]}, text=lambda _: torch.tensor([[1.0, 0.0]])
        )
        router = Router.__new__(Router)
        router.method, router.keys, router.bank, router.protos = "shared", [], bank, {}
        for name, vec in zip(bank.heads, torch.eye(2)):
            router.fit(name, vec[None], task.text(bank.lang))
        cfg = SimpleNamespace(current_mode="auto_new", replan=5, horizon=10, seed=7)
        active, forced = trial_variant(bank, {"auto_new": router}, task, "auto_new", cfg)
        self.assertIsNone(forced)
        self.assertIs(active, router)
        scenes = np.eye(2, dtype=np.float32)
        commands = []

        def advance(actions):
            commands.append([actions[i][1][0][0] for i in [0, 1]])
            return {i: (scenes[1 - i], 5 * len(commands), len(commands) == 2) for i in [0, 1]}

        def infer(images, text, noise):
            return bank.params["weight"].expand(len(images), 5, 1).clone()

        pool = SimpleNamespace(call=advance, tracks={})
        start = {i: (im, 0, False) for i, im in enumerate(scenes)}
        with (
            patch("models.pi05.evaluate.reset_batch", return_value=start),
            patch.object(torch.Tensor, "cuda", lambda t: t),
        ):
            rows, _, _ = run_batch(bank, infer, pool, task, [0, 1], active, forced, cfg)
        self.assertEqual(commands, [[2, 7], [2, 7]])
        self.assertEqual([r["head"] for r in rows], ["46", "auto_new_48"])
        for r in rows:
            check_choice(r, set(bank.heads))
        self.assertEqual(bank.stats["switches"], 4)

    def test_reports_require_the_whole_bank_and_a_winning_head(self):
        cfg = {"pretrain": [46], "unseen": [48]}
        self.assertEqual(candidates(cfg, "auto_new", "smolvla"), {46: "46", 48: "48"})
        self.assertEqual(candidates(cfg, "auto_old"), {46: "46"})
        expected = set(candidates(cfg, "auto_new").values())
        r = dict(task=48, index=0, head="46", scores={"46": 0.9, "auto_new_48": 0.3})
        check_choice(r, expected)
        for override in [
            dict(head="auto_new_48"),
            dict(scores=None),
            dict(scores={"46": 0.9}),
            dict(scores={"46": 0.9, "auto_new_48": float("nan")}),
        ]:
            with self.assertRaises(ValueError):
                check_choice(dict(r, **override), expected)


if __name__ == "__main__":
    unittest.main()
