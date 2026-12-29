"""Read the pinned Prismatic base weights on CPU without constructing a model.

The author accepts checkpoints without vision weights, obtaining those weights
from pretrained TIMM models. For that case the caller must explicitly supply
the original author's vision state from verified pretrained assets. Only the
new OpenVLA action queries are initialized here; every other template key must
be supplied by these source states, including any persistent buffers.
"""
from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Mapping
from pathlib import Path


CHECKPOINT = 'checkpoints/step-020792-epoch-01-loss=0.5268.pt'
COMPONENTS = {'vision_backbone', 'llm_backbone', 'projector'}
REPLACEMENTS = (
    ('vision_backbone.dino_featurizer', 'vision_backbone.featurizer'),
    ('vision_backbone.siglip_featurizer', 'vision_backbone.fused_featurizer'),
    ('llm_backbone.llm', 'language_model'),
    ('projector.projector.0', 'projector.fc1'),
    ('projector.projector.2', 'projector.fc2'),
    ('projector.projector.4', 'projector.fc3'),
    ('gamma', 'scale_factor'),
)


def load_base_state(base_path, template, expected_sha, *, expected_size=None, vision_state=None):
    """Return independent CPU tensors with the template's keys, shapes and dtypes.

``expected_sha`` identifies the complete checkpoint before deserialization;
``expected_size`` optionally adds an independent byte-count check. Floating
weights use the author's FP32 module loading followed by the template dtype
conversion. ``vision_state`` supplies the original, untrained vision state only
when the checkpoint omits that component. The caller verifies its provenance;
this helper validates its tensors identically to checkpoint component tensors.
Unsupported dtype/layout changes fail instead of guessing.
"""
    import torch

    if not isinstance(expected_sha, str) or not re.fullmatch(r'[0-9a-f]{64}', expected_sha):
        raise ValueError('Expected a lowercase SHA256 digest for the base checkpoint')
    if expected_size is not None and (type(expected_size) is not int or expected_size <= 0):
        raise ValueError('Expected size must be a positive byte count')
    floating = {torch.float16, torch.bfloat16, torch.float32}
    integral = {torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}

    def validate_tensor(value, name):
        if not isinstance(value, torch.Tensor):
            raise ValueError(f'Expected tensor for base parameter: {name}')
        if value.device.type != 'cpu' or value.layout != torch.strided:
            raise ValueError(f'Expected dense CPU tensor for base parameter: {name}')
        if value.dtype not in floating | integral:
            raise ValueError(f'Unsupported dtype for base parameter {name}: {value.dtype}')

    if not isinstance(template, Mapping) or 'action_queries.weight' not in template:
        raise ValueError('Base template must include action_queries.weight')
    for name, value in template.items():
        if not isinstance(name, str) or not name:
            raise ValueError('Base template parameter names must be nonempty strings')
        validate_tensor(value, name)
    if template['action_queries.weight'].dtype not in floating:
        raise ValueError('Invalid dtype for action_queries.weight')

    checkpoint = Path(base_path) / CHECKPOINT
    with checkpoint.open('rb') as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size <= 0:
            raise ValueError('Base checkpoint must be a regular file with positive size')
        if expected_size is not None and before.st_size != expected_size:
            raise ValueError('Base checkpoint size mismatch')
        sha, count = hashlib.sha256(), 0
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            sha.update(chunk)
            count += len(chunk)
        if count != before.st_size:
            raise ValueError('Base checkpoint size changed during hashing')
        if sha.hexdigest() != expected_sha:
            raise ValueError('Base checkpoint SHA256 mismatch')
        stream.seek(0)
        payload = torch.load(stream, map_location='cpu', weights_only=True)
        after = os.fstat(stream.fileno())
        attributes = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
        if any(getattr(before, field) != getattr(after, field) for field in attributes):
            raise ValueError('Base checkpoint changed during verification/loading')

    if not isinstance(payload, Mapping) or not isinstance(payload.get('model'), Mapping):
        raise ValueError('Base checkpoint must contain a model component dictionary')
    components = dict(payload['model'])
    if vision_state is not None:
        if 'vision_backbone' in components:
            raise ValueError('Ambiguous base vision: both checkpoint and explicit vision_state supplied')
        components['vision_backbone'] = vision_state
    if set(components) != COMPONENTS:
        raise ValueError(f'Expected exactly the base components: {sorted(COMPONENTS)}')
    result = {}
    for component, state in components.items():
        if not isinstance(state, Mapping) or not state:
            raise ValueError(f'Malformed or empty base component: {component}')
        for source_name, value in state.items():
            if not isinstance(source_name, str) or not source_name:
                raise ValueError(f'Invalid base parameter name in component: {component}')
            name = f'{component}.{source_name}'
            for before_name, after_name in REPLACEMENTS:
                name = name.replace(before_name, after_name)
            if name in result:
                raise ValueError(f'Duplicate renamed base parameter: {name}')
            if name not in template:
                raise ValueError(f'Unexpected base parameter: {name}')
            validate_tensor(value, name)
            target = template[name]
            if value.shape != target.shape:
                raise ValueError(f'Shape mismatch for base parameter {name}: {value.shape} != {target.shape}')
            if (value.dtype in floating) != (target.dtype in floating) or (
                    value.dtype in integral and value.dtype != target.dtype):
                raise ValueError(f'Dtype mismatch for base parameter {name}: {value.dtype} -> {target.dtype}')
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError(f'Nonfinite base parameter: {name}')
            converted = value.detach().float() if value.is_floating_point() else value.detach()
            converted = converted.to(dtype=target.dtype).clone()
            if converted.is_floating_point() and not torch.isfinite(converted).all():
                raise ValueError(f'Nonfinite converted base parameter: {name}')
            result[name] = converted
    result['action_queries.weight'] = torch.zeros_like(template['action_queries.weight'], device='cpu')
    if set(result) != set(template):
        raise ValueError(f'Incomplete base mapping: {sorted(set(template) - set(result))}')
    return result
