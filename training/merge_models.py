"""Merge five final specialists using pinned author functions and architecture.

Merge arithmetic is explicit in the experiment. Author functions are selected unchanged from
hash-verified source, avoiding its four-suite CLI globals and eager imports.
No source or input checkpoint is modified. Output manifest is written last.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
AUTHOR_REVISION = '5ef0e0d09af166d6e6c7128e0189cc0c5896737c'
SOURCE_HASHES = {
    'prismatic/models/action_heads.py': '80a731102629c59f91100db61b69fa44fe138e37bebf43243c25d021f6752628',
    'prismatic/models/moe_model.py': 'e754810d35bf03ddaca3539e7d0f8fccfe0c7842197e2c2798b02284463ea6b4',
    'prismatic/extern/hf/modeling_prismatic.py': '03b79e899bdf40c70ccec485e60244c0cd8649cf458a03e4646e22619b8b3cd8',
    'model_merging/mergy.py': 'bb7469ca99c69868209051e3e3daee920b2aeadb4ea3768d5f26bb256d55772b',
    'fusion_bench/fusion_bench/method/ties_merging/ties_merging_utils.py': '85ec89836b464c83596162fee5a7510c93f6ccd60a5bdfd5c240ae314570ef5a',
    'experiments/robot/openvla_utils.py': 'e280e671fb821571366826a84a0038d4616238572fdfbfadde9a5c58c5b463e2',
    'experiments/robot/robot_utils.py': '6c80ec446a586c9cccbb0a609f70788aa74974a9e3a8f240e3465b04af814e53',
    'experiments/robot/libero/run_libero_eval.py': 'd65535d89dd4db2aed259bc54c9729bfe6c78a3df3fdac6bebebc7e856ba92b8',
    'experiments/robot/libero/libero_utils.py': '4daf1e04232ada70cecda615dcdeaedb3f4c0acc6104c7dc763adc555a656ad2',
    'prismatic/models/projectors.py': '3ac1ef82215b30792bdaf9c980cf8b93046dec1b220597cfc0f536bfe5ebdf42',
    'prismatic/extern/hf/configuration_prismatic.py': '87092aca7c0b91674bd837def049d9bf833beb1a99baf71a56a6c00628424dc4',
    'prismatic/extern/hf/processing_prismatic.py': '2474a5c3fdd4ff15234924636dc0ead6419c89f49699193be47dbb87510a5425',
    'prismatic/vla/constants.py': '01051a3c700b03b87bc214271449739b93167b06a180319ebf0a65b0c3395bcc',
}


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def verify_author_source(source):
    source = Path(source).resolve()
    actual = {name: sha256_file(source / name) for name in SOURCE_HASHES}
    if actual != SOURCE_HASHES:
        raise ValueError(f'Unreviewed author implementation: {[k for k in actual if actual[k] != SOURCE_HASHES[k]]}')
    return actual


def _extract_functions(path, names, namespace):
    tree = ast.parse(Path(path).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != set(names): raise ValueError('Author function selection mismatch')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return {name: namespace[name] for name in names}


def load_author_ties_functions(source):
    import torch
    path = Path(source) / 'fusion_bench/fusion_bench/method/ties_merging/ties_merging_utils.py'
    if sha256_file(path) != SOURCE_HASHES[str(path.relative_to(source))]: raise ValueError('Unreviewed TIES source')
    names = ['topk_values_mask', 'resolve_zero_signs', 'resolve_sign', 'disjoint_merge', 'ties_merging']
    return _extract_functions(path, names, {'torch': torch, 'Tensor': torch.Tensor})


def load_author_moe_builder(source, *, llm_dim=896):
    import torch
    from tqdm import tqdm
    from prismatic.models.moe_model import svd
    path = Path(source) / 'model_merging/mergy.py'
    if sha256_file(path) != SOURCE_HASHES['model_merging/mergy.py']: raise ValueError('Unreviewed MoE builder')
    return _extract_functions(path, ['create_gate', 'load_moe_model'],
                              {'torch': torch, 'tqdm': tqdm, 'svd': svd, 'LLM_DIM': llm_dim})['load_moe_model']


def is_private_head_key(key):
    return bool(re.match(r'^model\.(?:mlp_resnet_blocks\.23\.|layer_norm2\.|fc2\.)', key))


def verify_moe_assembly(state, mean_head, experts):
    """Check every shared and private parameter, including the fifth expert."""
    import torch
    for key, value in mean_head.items():
        if not is_private_head_key(key) and not torch.equal(state[key], value):
            raise ValueError(f'Author MoE assembly changed a shared parameter: {key}')
    for index, head in enumerate(experts):
        for key, value in head.state_dict().items():
            if not is_private_head_key(key): continue
            if key.startswith('model.mlp_resnet_blocks.23.'):
                tail = key.removeprefix('model.mlp_resnet_blocks.23.')
                if tail == 'gating_factor':
                    actual = state['model.mlp_resnet_moe_blocks.0.gating_factor'][index:index+1]
                else:
                    module, parameter = tail.rsplit('.', 1)
                    actual = state[f'model.mlp_resnet_moe_blocks.0.{module}.experts.{index}.{parameter}']
            else:
                module, parameter = key.rsplit('.', 1)
                actual = state[f'{module}.experts.{index}.{parameter}']
            if not torch.equal(actual, value): raise ValueError(f'Author MoE assembly lost expert {index}: {key}')
        dim = head.hidden_dim
        for stream in (0, 1):
            gate = state[f'model.gate.gate.{stream}.routers.{index}']
            if tuple(gate.shape) != (8, dim) or not torch.isfinite(gate).all(): raise ValueError('Invalid original specialist value subspace')
    if state['model.router_layer_idx'].item() != 22: raise ValueError('Author router uses the wrong hidden-state layer')


def _validate_states(states):
    import torch
    if not states: raise ValueError('No specialist states')
    keys = list(states[0])
    for state in states:
        if set(state) != set(keys): raise ValueError('State dictionary key mismatch')
        for key in keys:
            if state[key].shape != states[0][key].shape: raise ValueError(f'Shape mismatch: {key}')
            if state[key].dtype != states[0][key].dtype: raise ValueError(f'Dtype mismatch: {key}')
            if state[key].is_floating_point() and not torch.isfinite(state[key]).all():
                raise ValueError(f'Nonfinite parameter: {key}')
    return keys


def _validate_arithmetic(states, arithmetic):
    import torch
    if arithmetic not in {'float32', 'author-bfloat16'}:
        raise ValueError(f'Unsupported merge arithmetic: {arithmetic}')
    if arithmetic == 'author-bfloat16':
        for state in states:
            for key, value in state.items():
                if value.is_floating_point() and value.dtype != torch.bfloat16:
                    raise ValueError(f'Author merge arithmetic requires BF16 tensors: {key}')


def mean_state_dict(states, *, arithmetic='float32'):
    import torch
    _validate_arithmetic(states, arithmetic)
    result = {}
    for key in _validate_states(states):
        first = states[0][key]
        if first.is_floating_point():
            if arithmetic == 'author-bfloat16':
                # Author WeightedAverageAlgorithm multiplies each BF16 state,
                # then adds in expert order; every operation rounds to BF16.
                weight = 1 / len(states)
                value = weight * first.detach().cpu()
                for state in states[1:]: value = value + weight * state[key].detach().cpu()
            else:
                value = torch.zeros_like(first, dtype=torch.float32, device='cpu')
                for state in states: value.add_(state[key].detach().cpu().float(), alpha=1 / len(states))
            result[key] = value.to(first.dtype)
        else:
            if not all(torch.equal(first, state[key]) for state in states):
                raise ValueError(f'Cannot average differing nonfloat buffers: {key}')
            result[key] = first.detach().cpu().clone()
    return result


def reference_disjoint_sum(v, merge_func, sign_to_mult):
    """Small numerical reference used by unit tests; production uses author code."""
    import torch
    if merge_func != 'sum': raise ValueError('Only frozen sum merge supported')
    keep = torch.where(sign_to_mult.unsqueeze(0) > 0, v > 0, v < 0)
    return (v * keep).sum(dim=0)


def merge_vlm_ties(base, experts, *, merge_func, arithmetic='float32'):
    """Exact no-trim TIES, global zero-sign resolution, then TALL masks.

Two passes avoid flattening five entire VLMs into one enormous allocation.
The global sign majority is shared across all leaves, including tied-zero
coordinates. LoRA-unchanged leaves and the scratch action queries are excluded.
"""
    import torch
    _validate_arithmetic([base] + experts, arithmetic)
    keys = _validate_states([base] + experts)
    keys = [k for k in keys if k != 'action_queries.weight'
            and any(not torch.equal(base[k], expert[k]) for expert in experts)]
    def deltas(key):
        if not base[key].is_floating_point(): raise ValueError(f'Nonfloat update: {key}')
        if arithmetic == 'author-bfloat16':
            return torch.stack([(expert[key] - base[key]).reshape(-1) for expert in experts])
        return torch.stack([(expert[key].float() - base[key].float()).reshape(-1) for expert in experts])
    sign_sum = sum(int(torch.sign(deltas(k).sum(dim=0)).sum(dtype=torch.int64)) for k in keys)
    majority = (sign_sum > 0) - (sign_sum < 0)
    delta, masks = {}, [{} for _ in experts]
    for key in keys:
        tv = deltas(key)
        signs = torch.sign(tv.sum(dim=0))
        signs[signs == 0] = majority
        merged = merge_func(tv, 'sum', signs)
        delta[key] = merged.reshape(base[key].shape)
        for i in range(len(experts)):
            masks[i][key] = (tv[i].abs() > 0.6 * (merged - tv[i]).abs()).reshape(base[key].shape)
    return delta, masks
