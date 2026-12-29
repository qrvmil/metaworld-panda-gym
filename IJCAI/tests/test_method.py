import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn

from models.pi05.bank import Bank, expand_bits
from models.pi05.data import Task
from models.pi05.finetune import support_schedule
from models.pi05.merge import pack_mask
from models.pi05.policy import BF, Action, N, Prefix


class ToyExpert(nn.Module):
    forward = Action.forward
    detach_before = Action.detach_before
    tail = Action.tail

    def __init__(self):
        super().__init__()
        self.blocks = nn.ParameterList(nn.Parameter(torch.rand(2, 2) / 4) for _ in range(N))

    def start(self, x, t):
        return x, t

    def advance(self, x, cond, kv, cs, i):
        return x + x @ self.blocks[i] + cond + kv[0] + kv[1]

    def project(self, x):
        return x

    def norm(self, x, cond):
        return x + cond


class ActionHead(unittest.TestCase):
    def test_gradient_boundary(self):
        torch.manual_seed(19)
        for depth in (1, 3, 6):
            expert = ToyExpert()
            x = torch.rand(3, 2, requires_grad=True)
            t = torch.rand(3, 2, requires_grad=True)
            keys = Prefix([(x * 2, x * 3) for _ in range(N)], ())
            expected = expert(keys, x, t)
            payload = expert.detach_before(keys, x, t, depth)
            result = expert.tail(payload)
            torch.testing.assert_close(result, expected)
            result.sum().backward()
            self.assertIsNone(x.grad)
            self.assertIsNone(t.grad)
            self.assertEqual(
                [p.grad is not None for p in expert.blocks], [False] * (N - depth) + [True] * depth
            )

    def test_switch_restores_original_weights(self):
        def tensor(value):
            return torch.tensor([value], dtype=BF)

        b = Bank.__new__(Bank)
        b.pin = False
        b.source_keys = ["push", "pick"]
        b.owner = {k: k for k in b.source_keys}
        b.heads = {k: {"head": tensor(i)} for i, k in enumerate(b.source_keys)}
        b.params = {"head": tensor(0), "middle": tensor(2)}
        pointers = {k: v.data_ptr() for k, v in b.params.items()}
        b.fallback = {"middle": tensor(2)}
        b.resident = b.mask = None
        b.matrices = {}
        b.stats = dict(switches=0, mask_switches=0)
        b.add("reach", "push", {"head": tensor(3), "middle": tensor(4)})
        b.add("slide", "push", {"head": tensor(5)})
        for key, head, mid in [
            ("reach", 3, 4),
            ("slide", 5, 2),
            ("pick", 1, 2),
            ("reach", 3, 4),
            ("push", 0, 2),
        ]:
            b.activate(key)
            self.assertEqual((b.params["head"].item(), b.params["middle"].item()), (head, mid))
            self.assertEqual({k: v.data_ptr() for k, v in b.params.items()}, pointers)
            self.assertEqual(b.mask, b.owner[key])

    def test_base_head_keeps_old_specialists_and_does_not_inherit_their_mask(self):
        names = [f"blocks.{N - 1}.q", "other.final", "other.action_out_proj"]

        def tensors(value):
            return {k: torch.full((1,), value, dtype=BF) for k in names}

        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            b = Bank.__new__(Bank)
            b.pin = False
            b.sources = [1, 3]
            b.source_keys = ["1", "3"]
            b.owner = {k: k for k in b.source_keys}
            b.heads = {k: tensors(int(k)) for k in b.source_keys}
            b.params = tensors(0)
            b.matrices, b.fallback = {}, {}
            b.resident = b.mask = None
            b.stats = dict(switches=0, mask_switches=0)
            b.meta = dict(sources=b.sources, step=9600, parent=directory)
            (p / "meta.json").write_text(json.dumps(dict(b.meta, tasks=b.sources)))
            save_file({"act." + k: v for k, v in tensors(4).items()}, str(p / "weights.safetensors"))
            b.install_base_head(p)
            self.assertEqual(b.source_keys, ["1", "3"])
            b.activate("1")
            data = dict(
                donor="shared",
                optimizer_steps=200,
                mode="frozen_prefix",
                trainable=1,
                backward_params=1,
                route=dict(
                    method="no_surrogate",
                    donor="shared",
                    init_sha="wrong",
                    specialist_mask=False,
                    output="shared_parent",
                ),
            )
            save_file({names[0]: torch.tensor([7], dtype=BF)}, str(p / "update.safetensors"))
            (p / "adapt.json").write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                b.add_file("new", p)
            data["route"]["init_sha"] = b.base_head_sha
            (p / "adapt.json").write_text(json.dumps(data))
            b.add_file("new", p)
            for key, expected, mask in (
                ("new", [7, 4, 4], None),
                ("1", [1] * 3, "1"),
                ("3", [3] * 3, "3"),
                ("shared", [4] * 3, None),
            ):
                b.activate(key)
                self.assertEqual([b.params[k].item() for k in names], expected)
                self.assertEqual(b.mask, mask)
            self.assertEqual(b.source_keys, ["1", "3"])

    def test_mask_bit_order(self):
        mask = (torch.arange(64).reshape(8, 8) % 3) == 1
        self.assertTrue(
            torch.equal(mask, expand_bits(pack_mask(mask), mask.shape, torch.arange(8, dtype=torch.uint8)))
        )

    def test_one_demo_keeps_same_prefix_across_sweeps(self):
        task = Task.__new__(Task)
        task.train = [1, 4, 7]
        task.ids = np.repeat(task.train, 18)
        task.meta = {"validation": [10]}
        a = support_schedule(task, 1, 1, 200, 8, 828)[-1]
        b = support_schedule(task, 1, 1, 2000, 8, 828)[-1]
        self.assertTrue(np.array_equal(a, b[:200]))
        self.assertEqual(set(task.ids[b].ravel()), {1})


if __name__ == "__main__":
    unittest.main()
