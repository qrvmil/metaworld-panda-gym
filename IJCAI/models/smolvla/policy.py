"""SmolVLA transfer, using the published 16-layer VLA and native flow head.

An action query can only see the prefix when cross_only is enabled. Keep the
pretrained shapes and CA projections, including the even-layer SA modules.
The same mask is applied at all stages of training and closed-loop inference.
"""

from collections import Counter

import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAConfig,
    VLAFlowMatching,
    make_att_2d_masks,
    resize_with_pad,
)
from safetensors.torch import load_file

from models.smolvla.data import need, read, sha
from models.smolvla.fetch import POLICY, ROOT, VLM

DEVICE_NAME = "cuda"
LAST = "vlm_with_expert.lm_expert.layers.15."
LANG = "vlm_with_expert.vlm.model.text_model.layers."
EXPERT = "vlm_with_expert.lm_expert."
MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
FROZEN = "vlm_with_expert.vlm."
PROTOCOL = "smolvla-cross-mask-v1"
ACTION_SIZE = 7
HORIZON = 50


def backbone(root=ROOT, device="cpu"):
    manifest = read(root / "weights.json")
    for group, (model, rev) in (("vlm", VLM), ("policy", POLICY)):
        item = manifest[group]
        need(item["model"] == model and item["revision"] == rev, "Unexpected HF release")
        for key, digest in item["files"].items():
            need(sha(root / group / key) == digest, f"Changed SmolVLA source {key}")
    spec = read(root / "policy/config.json")
    need(
        spec["type"] == "smolvla"
        and spec["attention_mode"] == "cross_attn"
        and spec["max_action_dim"] == spec["max_state_dim"] == 32
        and (spec["num_vlm_layers"], spec["num_expert_layers"], spec["self_attn_every_n_layers"])
        == (16, 0, 2)
        and (spec["chunk_size"], spec["prefix_length"], spec["num_steps"]) == (50, 0, 10)
        and spec["resize_imgs_with_padding"] == [512, 512],
        "Unexpected published architecture",
    )
    args = {
        k: v
        for k, v in spec.items()
        if k not in ("type", "input_features", "output_features", "normalization_mapping")
    }
    args.update(vlm_model_name=str((root / "vlm").resolve()), load_vlm_weights=False, device=device)
    cfg = SmolVLAConfig(**args)
    need(not cfg.add_image_special_tokens and cfg.prefix_length == 0, "Change cached prefix construction")
    with init_empty_weights():
        flow = VLAFlowMatching(cfg)
    weights = load_file(str(root / "policy/model.safetensors"), device="cpu")
    counts = Counter(k.split(".", 1)[0] for k in weights)
    need(
        counts == {"model": 500, "normalize_inputs": 6, "normalize_targets": 6, "unnormalize_outputs": 6},
        f"Unexpected SmolVLA groups {counts}",
    )
    loaded = {k.removeprefix("model._orig_mod."): v for k, v in weights.items() if k.startswith("model.")}
    flow.load_state_dict(loaded, strict=True, assign=True)
    need(not any(p.is_meta for p in list(flow.parameters()) + list(flow.buffers())), "Incomplete model load")
    need(
        len(flow.vlm_with_expert.lm_expert.layers) == 16
        and flow.vlm_with_expert.lm_expert.layers[15].self_attn.k_proj.in_features == 320
        and flow.vlm_with_expert.lm_expert.layers[14].self_attn.k_proj.in_features == 720,
        "Unexpected expert alternation",
    )
    flow.requires_grad_(False)
    flow.eval()
    return flow.to(device)


def texts(flow, prompts):
    tokenizer = flow.vlm_with_expert.processor.tokenizer
    tokenizer.padding_side = "right"
    batch = tokenizer(
        [s.rstrip("\n") + "\n" for s in prompts],
        return_tensors="pt",
        padding="max_length",
        max_length=flow.config.tokenizer_max_length,
        truncation=True,
    )
    device = flow.state_proj.weight.device
    return batch.input_ids.to(device), batch.attention_mask.bool().to(device)


def visual_inputs(images):
    need(
        images.ndim == 5 and images.shape[1:] == (2, 3, 128, 128) and images.dtype == torch.uint8,
        "Expected two original LIBERO views",
    )
    return [resize_with_pad(x.float().div(255), 512, 512, pad_value=0) * 2 - 1 for x in images.unbind(1)]


def vision(flow, images):
    return torch.stack([flow.vlm_with_expert.embed_image(view) for view in visual_inputs(images)], dim=1)


def embeddings(flow, features, tokens, state):
    ids, valid = tokens
    visual = features.flatten(1, 2)
    batch, length, dim = visual.shape
    visual = visual * torch.tensor(dim**0.5, device=visual.device, dtype=visual.dtype)
    language = flow.vlm_with_expert.embed_language_tokens(ids)
    language = language * dim**0.5
    projected = flow.state_proj(F.pad(state, (0, 24)))[:, None]
    x = torch.cat([visual, language, projected], dim=1)
    pad = F.pad(valid, (length, 1), value=True)
    order = torch.zeros_like(pad)
    order[:, -1] = True
    return x, pad, order


def prefix(flow, features, tokens, state):
    x, pad, order = embeddings(flow, features, tokens, state)
    (out, _), keys = flow.vlm_with_expert.forward(
        attention_mask=make_att_2d_masks(pad, order),
        position_ids=pad.cumsum(1) - 1,
        past_key_values=None,
        inputs_embeds=[x, None],
        use_cache=True,
        fill_kv_cache=True,
    )
    return keys, pad, out


def velocity(flow, cache, x, time, cross_only=True):
    keys, pad, _ = cache
    suffix, valid, order = flow.embed_suffix(x, time)
    own = (
        torch.zeros((x.shape[0], x.shape[1], x.shape[1]), device=x.device, dtype=torch.bool)
        if cross_only
        else make_att_2d_masks(valid, order)
    )
    mask = torch.cat((pad[:, None].expand(-1, valid.shape[1], -1), own), dim=-1)
    positions = pad.sum(dim=-1, keepdim=True) + valid.cumsum(1) - 1
    (_, output), _ = flow.vlm_with_expert.forward(
        attention_mask=mask,
        position_ids=positions,
        past_key_values=keys,
        inputs_embeds=[None, suffix],
        use_cache=True,
        fill_kv_cache=False,
    )
    return flow.action_out_proj(output.float())


def sample(flow, cache, noise, cross_only=True):
    x = noise
    dt = -1.0 / flow.config.num_steps
    for i in range(flow.config.num_steps):
        t = torch.full((x.shape[0],), 1.0 + i * dt, device=x.device, dtype=torch.float32)
        x = x + dt * velocity(flow, cache, x, t, cross_only)
    return x[:, :, :ACTION_SIZE]


def routing_features(cache, n_visual, token_mask):
    _, _, z = cache
    visual = z[:, :n_visual].float().mean(1)
    text = z[:, n_visual:-1].float()
    need(text.shape[:2] == token_mask.shape, "Language span mismatch")
    text = (text * token_mask.unsqueeze(-1)).sum(1) / token_mask.sum(1, keepdim=True).clamp(min=1)
    return F.normalize(torch.cat((F.normalize(visual), F.normalize(text)), 1))


def check_core(device):
    torch.manual_seed(828)
    flow = backbone(device=device)
    print(
        "model weights",
        len(flow.state_dict()),
        "parameters",
        sum(p.numel() for p in flow.parameters()),
        "last",
        sum(p.numel() for p in flow.vlm_with_expert.lm_expert.layers[15].parameters()),
    )
    raw = torch.randint(256, (1, 2, 3, 128, 128), dtype=torch.uint8, device=device)
    ids, valid = texts(flow, ["put the box into the basket"])
    s = torch.zeros((1, 8), device=device, dtype=torch.float32)
    eps = torch.randn(1, 50, 32, device=device)
    time = torch.tensor([0.75], device=device)
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
        vis = vision(flow, raw)
        emb = embeddings(flow, vis, (ids, valid), s)
        expected = flow.embed_prefix(
            visual_inputs(raw),
            [torch.ones(1, dtype=torch.bool, device=device)] * 2,
            ids,
            valid,
            F.pad(s, (0, 24)),
        )
        for a, b in zip(emb, expected, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        cache = prefix(flow, vis, (ids, valid), s)
        reference = flow.denoise_step(cache[1], cache[0], eps, time)
        regular = velocity(flow, cache, eps, time, cross_only=False)
        torch.testing.assert_close(reference, regular, rtol=0, atol=0)
        changed = eps.clone()
        changed[:, 0] += 2
        y = velocity(flow, cache, eps, time)
        other = velocity(flow, cache, changed, time)
        baseline = velocity(flow, cache, changed, time, cross_only=False)
        need(torch.isfinite(y).all() and (other[:, 0] != y[:, 0]).any(), "No response at perturbed action")
        torch.testing.assert_close(y[:, 1:], other[:, 1:], rtol=0, atol=0)
        need((regular[:, 1:] != baseline[:, 1:]).any(), "Native causal control did not respond")
        print(
            "verified model, RGB normalization, cached prefix, native flow step, cross-only independence",
            tuple(vis.shape),
            float((regular[:, 1:] - baseline[:, 1:]).abs().max()),
        )
    return flow


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    check_core(parser.parse_args().device)
