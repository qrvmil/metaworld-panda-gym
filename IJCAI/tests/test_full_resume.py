import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from baselines import full_sft as sft
from baselines.full_checkpoint import PARTS, sha256
from models.pi05.data import dump, read
from models.pi05.policy import BF, Action, Block, N


def vision_stub(base):
    vision = nn.Module()
    vision.register_buffer("patch", torch.ones(2))
    vision.register_buffer("head", torch.ones(2, dtype=BF))
    return vision


def model_stub(meta, base):
    lang = nn.Module()
    lang.embedding = torch.ones(2, 2, dtype=BF)
    lang.lora = nn.ModuleDict({"kv": nn.Linear(2, 2)})
    names = ("att", "q", "kv", "o", "up", "down", "mlp")
    lang.blocks = nn.ModuleList(Block({k: torch.ones(2, dtype=BF) for k in names}) for _ in range(N))
    act = Action.__new__(Action)
    nn.Module.__init__(act)
    act.cross_only = True
    act.blocks = nn.ModuleList(Block({k: torch.ones(2, dtype=BF) for k in ("kv", "q")}) for _ in range(N))
    return lang, act


def probe_stub(vision, lang, act, sample, ids, train=False):
    patch_value = vision.params["patch"] if train else vision.patch
    values = (patch_value, lang.embedding, lang.lora["kv"].weight, act.blocks[-1].q)
    return torch.cat([x.detach().flatten().float() for x in values])


@torch.no_grad()
def train_stub(args, task, norm, vision, lang, act, groups, meter):
    for params in groups.values():
        for p in params:
            p.mul_(1.03).add_(0.00123 * task.id)
    sft.quantize(vision, lang, act)
    return dict(
        **sft.support_identity(args, task),
        history=[dict(step=args.steps, train_s=1, peak_mib=2)],
        checks=[dict(step=args.steps)],
    )


class FullResume(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.args = SimpleNamespace(
            parent=root / "parent",
            out=root / "sequence",
            data_root=root / "data",
            tasks=[48, 74, 6],
            seed=828,
            batch=8,
            micro=4,
            steps=200,
            warmup=10,
            action_lr=2e-5,
            smoke=False,
            resume=True,
            save_after=[],
            stop_after=1,
        )
        self.out = self.args.out
        meta = dict(
            tasks=[46], sources=[46], base=str(root / "base"), cross_only=True, per_task=False, norm={}
        )
        dump(self.args.parent / "meta.json", meta)
        (self.args.parent / "weights.safetensors").write_bytes(b"parent")
        for tid in self.args.tasks:
            folder = self.args.data_root / f"libero_90-{tid}"
            dump(
                folder / "meta.json",
                dict(
                    task=tid,
                    suite="libero_90",
                    split="unseen",
                    train=[1],
                    validation=[],
                    prompt="task",
                    frames_per_demo=0,
                    lengths=[1, 2],
                ),
            )
            np.save(folder / "images.npy", np.zeros((2, 2, 128, 128, 3), dtype="u1"))
            np.savez(folder / "arrays.npz", ids=[1, 1], steps=[0, 1], chunks=np.zeros((2, 10, 7)))
        stack.enter_context(patch.object(torch.cuda, "get_device_name", return_value="cpu"))
        stack.enter_context(patch.object(sft, "probe_sample", return_value=(None, None)))
        stack.enter_context(patch.object(sft, "sync", return_value=0))
        stack.enter_context(patch.object(sft, "Norm"))
        stack.enter_context(patch.object(sft, "Energy"))
        stack.enter_context(patch.object(sft, "reproducible_backward"))
        stack.enter_context(patch.object(sft, "Vision", vision_stub))
        stack.enter_context(patch.object(sft, "init_models", model_stub))
        stack.enter_context(patch.object(sft, "probe", probe_stub))
        stack.enter_context(patch.object(sft, "train_one", train_stub))
        self.restore = stack.enter_context(patch.object(sft, "restore"))
        tokenizer = Path("data/paligemma_tokenizer.model")
        stack.enter_context(patch.object(sft, "sha256", lambda p: "token" if p == tokenizer else sha256(p)))

    def test_exact_continuation_and_retry(self):
        sft.run(self.args)
        self.assertFalse((self.out / "complete.json").exists())
        self.args.stop_after = 2
        with patch.object(sft, "verify_reload", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                sft.run(self.args)
        self.assertFalse((self.out / "after_74").exists())
        sft.run(self.args)
        self.args.stop_after = 3
        sft.run(self.args)
        sft.run(self.args)
        self.restore.assert_called_once()
        self.assertEqual(read(self.out / "complete.json")["total_train_s"], 3)
        self.assertEqual([x["task"] for x in read(self.out / "history.json")], self.args.tasks)
        self.args.out = self.out.parent / "continuous"
        self.args.resume = False
        self.args.stop_after = None
        sft.run(self.args)
        for part in PARTS:
            file = Path("after_6") / f"{part}.safetensors"
            direct = load_file(str(self.args.out / file))
            resumed = load_file(str(self.out / file))
            self.assertEqual(direct.keys(), resumed.keys())
            for name in direct:
                torch.testing.assert_close(direct[name], resumed[name], rtol=0, atol=0)

    def test_refuse_drift_and_corruption(self):
        sft.run(self.args)
        for changes in (dict(tasks=[48, 6, 74]), dict(micro=2), dict(action_lr=1e-4)):
            with patch.multiple(self.args, **changes), self.assertRaises(ValueError):
                sft.run(self.args)
        with patch.object(sft, "probe", return_value=torch.zeros(1)), self.assertRaises(ValueError):
            sft.run(self.args)
        for path in (
            self.args.parent / "weights.safetensors",
            self.args.data_root / "libero_90-6/images.npy",
            self.out / "after_48/language.safetensors",
        ):
            original = path.read_bytes()
            path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            with self.assertRaises(ValueError):
                sft.run(self.args)
            path.write_bytes(original)

    def test_refuse_forged_prefix_and_schedule(self):
        self.args.stop_after = 2
        sft.run(self.args)
        root = self.out / "after_74"
        original = read(root / "meta.json")
        for field in ("prefix", "schedule"):
            data = read(root / "meta.json")
            if field == "prefix":
                data["targets_seen"].reverse()
            else:
                data["sft_history"][0]["schedule_sha"] = "changed"
            dump(root / "meta.json", data)
            receipt = read(root / "verified.json")
            receipt["meta_sha"] = sha256(root / "meta.json")
            dump(root / "verified.json", receipt)
            with self.assertRaises(ValueError):
                sft.run(self.args)
            dump(root / "meta.json", original)

    def test_reject_lossy_storage(self):
        lang, act = model_stub({}, "")
        vision, _, _ = sft.prepare(vision_stub(""), lang, act)
        with torch.no_grad():
            lang.embedding.fill_(1.00001)
        with self.assertRaises(ValueError):
            sft.pack(vision, lang, act)
