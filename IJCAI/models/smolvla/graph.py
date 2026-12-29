"""Accelerate SmolVLA rollouts without changing the paired policy.

Vision and token construction are eager. Graph inputs are *values* copied to
stable storage, and the bank changes the values of existing weight tensors.
The inference path is checked against smol_policy.sample after head switches.
"""

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from lerobot.policies.smolvla.modeling_smolvla import create_sinusoidal_pos_embedding, make_att_2d_masks

from models.smolvla.data import SOURCES, SmolTask, need, read
from models.smolvla.policy import (
    ACTION_SIZE,
    FROZEN,
    LAST,
    backbone,
    embeddings,
    prefix,
    sample,
    texts,
    vision,
)
from models.smolvla.train import DATA, publish


class Inference:
    def __init__(self, flow, batch, graph=True):
        self.flow = flow
        self.batch = batch
        self.use_graph = graph
        self.graph = None
        self.verified = set()
        self.dt = -1.0 / flow.config.num_steps
        self.times = torch.stack(
            [
                create_sinusoidal_pos_embedding(
                    torch.full((batch,), 1 + i * self.dt, device="cuda", dtype=torch.float32),
                    flow.vlm_with_expert.expert_hidden_size,
                    flow.config.min_period,
                    flow.config.max_period,
                    device=torch.device("cuda"),
                )
                for i in range(flow.config.num_steps)
            ]
        )
        need(self.times.shape[:2] == (10, batch), "Wrong flow integrator")

    def forward(self, x, pad, order, noise):
        flow = self.flow
        (_, _), keys = flow.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(pad, order),
            position_ids=pad.cumsum(1) - 1,
            past_key_values=None,
            inputs_embeds=[x, None],
            use_cache=True,
            fill_kv_cache=True,
        )
        length = noise.shape[1]
        mask = F.pad(pad[:, None, :].expand(-1, length, -1), (0, length), value=False)
        positions = pad.sum(dim=-1, keepdim=True) + torch.arange(length, device=noise.device)[None]
        current = noise
        for time_emb in self.times.unbind():
            action = flow.action_in_proj(current)
            t = time_emb.to(action.dtype)[:, None].expand_as(action)
            suffix = flow.action_time_mlp_out(F.silu(flow.action_time_mlp_in(torch.cat((action, t), dim=2))))
            (_, output), _ = flow.vlm_with_expert.forward(
                attention_mask=mask,
                position_ids=positions,
                past_key_values=keys,
                inputs_embeds=[None, suffix],
                use_cache=True,
                fill_kv_cache=False,
            )
            current = current + self.dt * flow.action_out_proj(output.float())
        return current[:, :, :ACTION_SIZE]

    def capture(self, args):
        self.buffers = [v.clone() for v in args]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.forward(*self.buffers)
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self.forward(*self.buffers)

    @torch.no_grad()
    def __call__(self, vis, tokens, state, noise, key):
        n = len(state)
        need(
            0 < n <= self.batch and len(vis) == self.batch and len(tokens[0]) == self.batch,
            "Unexpected inference batch",
        )

        def fill(v):
            return v if n == self.batch else torch.cat([v, v[:1].expand(self.batch - n, *v.shape[1:])])

        state, noise = fill(state), fill(noise)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            if not self.use_graph:
                return sample(self.flow, prefix(self.flow, vis, tokens, state), noise)[:n]
            args = (*embeddings(self.flow, vis, tokens, state), noise)
            if self.graph is None:
                self.capture(args)
            for dst, source in zip(self.buffers, args):
                need(dst.shape == source.shape and dst.dtype == source.dtype, "Graph signature changed")
                dst.copy_(source)
            self.graph.replay()
            if key not in self.verified:
                ref = sample(self.flow, prefix(self.flow, vis, tokens, state), noise)
                torch.testing.assert_close(self.output, ref, rtol=0, atol=0)
                self.verified.add(key)
            return self.output[:n].clone()


@torch.no_grad()
def check():
    torch.cuda.set_per_process_memory_fraction(0.20)
    flow = backbone(device="cuda")
    for k, p in flow.named_parameters():
        if not k.startswith(FROZEN):
            p.data = p.data.float()
    task = SmolTask(DATA / f"libero_90-{SOURCES[0]}")
    stats = read(DATA / "source_stats.json")
    batch = task.batch([0, 5, 10, 20], device="cuda", stats=stats)
    tokens = texts(flow, [task.prompt] * 4)
    torch.manual_seed(7)
    noise = torch.randn((4, 50, 32), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        features = vision(flow, batch["images"])
    run = Inference(flow, 4)
    start = time.monotonic()

    def execute(key, n=4):
        return run(features, tokens, batch["state"][:n], noise[:n], key)

    original = execute("base")
    need(torch.isfinite(original).all(), "Nonfinite policy")
    p = dict(flow.named_parameters())[LAST + "self_attn.q_proj.weight"]
    saved = p.clone()
    p.zero_()
    changed = execute("different")
    need(torch.count_nonzero(original != changed).item() > 0, "Changed head was not visible to graph")
    p.copy_(saved)
    restored = execute("restored")
    torch.testing.assert_close(original, restored, rtol=0, atol=0)
    execute("partial", 2)
    torch.cuda.synchronize()
    warmed = time.monotonic()
    for _ in range(12):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            features = vision(flow, batch["images"])
        execute("restored")
    torch.cuda.synchronize()
    result = dict(
        checked=sorted(run.verified),
        max_abs_error=0,
        first_s=warmed - start,
        ms_per_chunk_including_vision=(time.monotonic() - warmed) * 1000 / 12,
        changed=int(torch.count_nonzero(original != changed)),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        gpu=torch.cuda.get_device_name(),
        real_bank=False,
        training_active=True,
    )
    publish(Path("results/article/smol-graph.json"), result)
    print(json.dumps(result))


if __name__ == "__main__":
    check()
