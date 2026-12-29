"""Lightweight π0.5 execution. Functional separation of the shared prefix and action suffix.

Input image order is agentview, wrist. The OpenPI third camera and text padding are
fully masked and can be dropped. A batch has one instruction (no discrete state in
the pi05_libero config). Keys are per-layer MQA tensors, not replicated KV heads.
"""

import math
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

BF = torch.bfloat16
N = 18
D = 256


def linear(x, w, bias=None):
    return F.linear(x, w.to(x.dtype), None if bias is None else bias.to(x.dtype))


def weights(d, source, device):
    return load_file(str(Path(d) / (source + ".safetensors")), device=str(device))


def layers(path, source, device):
    params = [{} for _ in range(N)]
    for f in sorted(Path(path).glob(source + "_*.safetensors")):
        if f.stem.endswith("_other"):
            continue
        ((name, v),) = load_file(str(f), device=str(device)).items()
        off = int(f.stem[-2:]) if name == "up" else 0
        for i, t in enumerate(v.unbind(0), off):
            params[i][name] = t
    assert all(len(q) == (9 if source == "action" else 7) for q in params)
    return nn.ModuleList(Block(p) for p in params)


class Block(nn.Module):
    def __init__(self, data):
        super().__init__()
        for k, v in data.items():
            self.register_parameter(k, nn.Parameter(v, requires_grad=False))


class Vision(nn.Module):
    def __init__(self, path, device="cuda"):
        super().__init__()
        for k, v in weights(path, "vision", device).items():
            self.register_buffer(k, v)
        self.patch = self.patch.float()
        self.patch_b = self.patch_b.float()

    @torch.no_grad()
    def forward(self, rgb):
        return self._features(rgb)

    def _features(self, rgb):
        assert rgb.ndim == 5 and rgb.shape[1] == 2 and rgb.shape[-1] == 3
        b = len(rgb)
        x = rgb.flatten(0, 1).permute(0, 3, 1, 2).float()
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, (224, 224), mode="bilinear", align_corners=False, antialias=True).round_()
        x = F.conv2d(x / 127.5 - 1, self.patch, self.patch_b, stride=14)
        x = (x.flatten(2).transpose(1, 2) + self.pos).to(BF)
        for i in range(27):
            z = F.layer_norm(x, (1152,), self.n0[i], self.n0_b[i], 1e-6)
            qkv = F.linear(z, self.qkv[i], self.qkv_b[i]).view(2 * b, 256, 3, 16, 72)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            z = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(2 * b, 256, 1152)
            x = x + F.linear(z, self.out[i], self.out_b[i])
            z = F.layer_norm(x, (1152,), self.n1[i], self.n1_b[i], 1e-6)
            z = F.gelu(F.linear(z, self.f0[i], self.f0_b[i]), approximate="tanh")
            x = x + F.linear(z, self.f1[i], self.f1_b[i])
        x = F.layer_norm(x, (1152,), self.norm, self.norm_b, 1e-6)
        return F.linear(x, self.head, self.head_b).reshape(b, 512, 2048)


def phases(start, length, device):
    scale = 10000.0 ** (torch.arange(128, device=device, dtype=torch.float32) / 128)
    a = torch.arange(start, start + length, device=device)[:, None] / scale[None, :]
    return a.cos(), a.sin()


def rotate(x, cs):
    x1, x2 = x.float().chunk(2, -1)
    c, s = cs
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), -1).to(x.dtype)


def split_kv(z, cs):
    k, v = z.unsqueeze(1).chunk(2, -1)
    return rotate(k, cs), v


def attend(q, k, v, cs):
    b, t, _ = q.shape
    q = rotate(q.view(b, t, 8, D).transpose(1, 2), cs)
    out = F.scaled_dot_product_attention(q, k.expand(-1, 8, -1, -1), v.expand(-1, 8, -1, -1))
    return out.transpose(1, 2).reshape(b, t, 2048)


def rms(x):
    return F.rms_norm(x.float(), (x.shape[-1],), eps=1e-6)


def modulate(x, cond, w, bias):
    s, shift, gate = linear(cond, w, bias).unsqueeze(1).chunk(3, -1)
    return (rms(x) * (1 + s.float()) + shift).to(x.dtype), gate


def geglu(x, layer):
    a, b = linear(x, layer.up).chunk(2, -1)
    return linear(F.gelu(a, approximate="tanh") * b, layer.down)


class LoRA(nn.Module):
    def __init__(self, mat, rank, scale):
        super().__init__()
        self.a = nn.Parameter(torch.empty(rank, mat.shape[1], device=mat.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.b = nn.Parameter(torch.zeros(mat.shape[0], rank, device=mat.device))
        self.scale = scale

    def forward(self, x):
        return linear(linear(x, self.a), self.b) * self.scale

    def delta(self):
        return (self.b.float() @ self.a.float()) * self.scale


class Prefix(NamedTuple):
    kv: list
    cs: tuple

    def slice(self, sl):
        return Prefix([(k[sl], v[sl]) for k, v in self.kv], self.cs)


class Language(nn.Module):
    def __init__(self, path, device="cuda"):
        super().__init__()
        self.embedding = weights(path, "embedding", "cpu")["embed"]
        self.blocks = layers(path, "language", device)
        self.lora = nn.ModuleDict()
        self.device = device

    def add_lora(self, rank=16, last=6, scale=1.0, targets=("q", "kv", "o")):
        assert 1 <= last <= N
        for i in range(N - last, N):
            for key in targets:
                if i == N - 1 and key != "kv":
                    continue
                self.lora[f"{i}_{key}"] = LoRA(getattr(self.blocks[i], key), rank, scale)

    def text(self, ids):
        return (self.embedding[ids].to(self.device) * math.sqrt(2048)).unsqueeze(0)

    def proj(self, x, i, name):
        out = linear(x, getattr(self.blocks[i], name))
        key = f"{i}_{name}"
        return out + self.lora[key](x) if key in self.lora else out

    def forward(self, vision, text, horizon=10, *, features=False):
        x = torch.cat((vision, text.expand(len(vision), -1, -1)), 1)
        cs = phases(0, x.shape[1], x.device)
        kv = []
        for i, layer in enumerate(self.blocks):
            z = (rms(x) * (1 + layer.att.float())).to(x.dtype)
            k, v = split_kv(self.proj(z, i, "kv"), cs)
            kv.append((k, v))
            if i == N - 1:
                break
            out = attend(self.proj(z, i, "q"), k, v, cs)
            x = x + self.proj(out, i, "o")
            z = (rms(x) * (1 + layer.mlp.float())).to(x.dtype)
            x = x + geglu(z, layer)
        p = Prefix(kv, phases(x.shape[1], horizon, x.device))
        if features:
            return p, torch.cat([z[:, :512].float().mean(1), z[:, 512:].float().mean(1)], -1)
        return p


class TailInput(NamedTuple):
    x: torch.Tensor
    cond: torch.Tensor
    prefix: Prefix
    start: int

    def slice(self, sl):
        return TailInput(self.x[sl], self.cond[sl], self.prefix.slice(sl), self.start)


class Action(nn.Module):
    def __init__(self, path, device="cuda", cross_only=True):
        super().__init__()
        self.blocks = layers(path, "action", device)
        self.other = Block(weights(path, "action_other", device))
        self.cross_only = cross_only
        self.register_buffer(
            "time_freq",
            (2 * math.pi) / (0.004 * 1000 ** torch.linspace(0, 1, 512, device=device)),
            persistent=False,
        )

    def start(self, xt, t):
        p = self.other
        x = linear(xt.float(), p.action_in_proj, p.action_in_proj_b).to(BF)
        a = t[:, None].float() * self.time_freq
        cond = torch.cat((a.sin(), a.cos()), dim=-1)
        cond = F.silu(linear(cond, p.time_mlp_in, p.time_mlp_in_b))
        cond = F.silu(linear(cond, p.time_mlp_out, p.time_mlp_out_b)).to(BF)
        return x, cond

    def advance(self, x, cond, kv, cs, i):
        layer = self.blocks[i]
        z, gate = modulate(x, cond, layer.att, layer.att_b)
        k, v = kv
        if not self.cross_only:
            ak, av = split_kv(linear(z, layer.kv), cs)
            k, v = torch.cat((k, ak), 2), torch.cat((v, av), 2)
        out = attend(linear(z, layer.q), k, v, cs)
        x = x + gate * linear(out, layer.o)
        z, gate = modulate(x, cond, layer.mlp, layer.mlp_b)
        return x + gate * geglu(z, layer)

    def norm(self, x, cond):
        return modulate(x, cond, self.other.final, self.other.final_b)[0]

    def project(self, x):
        return linear(x.float(), self.other.action_out_proj, self.other.action_out_proj_b)

    def forward(self, prefix, xt, t, *, latent=False):
        x, cond = self.start(xt, t)
        for i, kv in enumerate(prefix.kv):
            x = self.advance(x, cond, kv, prefix.cs, i)
        x = self.norm(x, cond)
        return (self.project(x), x) if latent else self.project(x)

    @torch.no_grad()
    def detach_before(self, prefix, xt, t, depth):
        assert depth in range(N + 1)
        x, cond = self.start(xt, t)
        for i in range(N - depth):
            x = self.advance(x, cond, prefix.kv[i], prefix.cs, i)
        if depth == 0:
            x = self.norm(x, cond)
        kept = [(k.detach().contiguous(), v.detach().contiguous()) for k, v in prefix.kv[N - depth :]]
        return TailInput(x.detach(), cond.detach(), Prefix(kept, prefix.cs), N - depth)

    def tail(self, inp):
        x, cond, prefix, start = inp
        for i, kv in enumerate(prefix.kv, start):
            x = self.advance(x, cond, kv, prefix.cs, i)
        if start < N:
            x = self.norm(x, cond)
        return self.project(x)

    def select(self, depth, *, train_all=False, fp32=True, isolated=False):
        if isolated:
            assert 0 < depth <= N and not train_all
        selected = {}
        for name, p in self.named_parameters():
            train = (
                train_all
                or (depth == 0 and name.startswith("other.action_out_proj"))
                or (depth > 0 and name.startswith("blocks.") and int(name.split(".")[1]) >= N - depth)
            )
            if isolated:
                train = name.startswith(f"blocks.{N - depth}.")
            if self.cross_only and name.endswith(".kv"):
                train = False
            p.grad = None
            p.requires_grad_(train)
            if train:
                if fp32:
                    p.data = p.data.float()
                selected[name] = p
        assert selected
        return selected

    @torch.no_grad()
    def sample(self, prefix, noise, steps=10):
        x = noise.float()
        for i in range(steps):
            t = torch.full((len(x),), 1 - i / steps, device=x.device)
            x = x - self(prefix, x, t) / steps
        return x


def flow(actions, generator=None, t=None, noise=None):
    if t is None:
        t = torch.rand(len(actions), device=actions.device, generator=generator).pow(2 / 3) * 0.999 + 0.001
    if noise is None:
        noise = torch.randn(actions.shape, device=actions.device, generator=generator)
    return torch.lerp(actions, noise, t[:, None, None]), t, noise - actions


def velocity_loss(v, target, dims=32):
    return F.mse_loss(v[..., :dims].float(), target[..., :dims].float())
