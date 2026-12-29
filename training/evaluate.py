"""Shared MergeVLA inference routines for the two simulation suites."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import merge_models

OBSERVATION_KEYS = {'full_image', 'wrist_image', 'state'}


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b''): h.update(data)
    return h.hexdigest()


def _json_default(value):
    if hasattr(value, 'tolist'): return value.tolist()
    if hasattr(value, 'item'): return value.item()
    raise TypeError(f'Cannot serialize {type(value)}')


def digest(value):
    return hashlib.sha256(json.dumps(value, default=_json_default, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class AuthorPolicyBank:
    """One GPU VLM; original author forward and MoE gate; CPU candidate storage."""
    def __init__(self, source, bundle, variant, config, manifest):
        import torch
        self.torch = torch
        self.bundle, self.variant, self.manifest = Path(bundle), variant, manifest
        self.merge_arithmetic = config.get('runtime', {}).get('merge_arithmetic', 'float32')
        self.experts = manifest['expert_order']
        self.merge = merge_models
        self.merge.verify_author_source(source)
        sys.path.insert(0, str(Path(source).resolve()))
        from transformers import AutoConfig, AutoImageProcessor, AutoProcessor
        from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
        from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
        from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
        from prismatic.models.action_heads import L1RegressionActionHead, L1RegressionMoEActionHead
        from prismatic.models.projectors import ProprioProjector
        from experiments.robot.openvla_utils import get_vla_action
        self.get_vla_action = get_vla_action
        AutoConfig.register('openvla', OpenVLAConfig, exist_ok=True)
        AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor, exist_ok=True)
        AutoProcessor.register(OpenVLAConfig, PrismaticProcessor, exist_ok=True)
        self.processor = PrismaticProcessor.from_pretrained(str(self.bundle / 'assets'), local_files_only=True)
        self.cfg = SimpleNamespace(model_family='mergevla', num_images_in_input=2, num_open_loop_steps=8,
                                   center_crop=True, use_minivlm=True, unnorm_key=None, expert_name=None)
        self.norms = json.loads((self.bundle / 'normalization.json').read_text())
        if set(self.norms) != {manifest['specialists'][n]['norm_key'] for n in self.experts}:
            raise ValueError('Normalization set includes non-training statistics')
        self.selected = None
        self.active_mask = None
        if variant != 'mergevla-routed':
            raise ValueError(variant)
        model_config = OpenVLAConfig.from_pretrained(str(self.bundle / 'assets'), local_files_only=True)
        if config.get('runtime', {}).get('attention_implementation'):
            model_config._attn_implementation = config['runtime']['attention_implementation']
        self.model = OpenVLAForActionPrediction(model_config).to(dtype=torch.bfloat16)
        self.model.vision_backbone.set_num_images_in_input(2)
        def load(name): return torch.load(self.bundle / name, map_location='cpu', weights_only=True)
        self.base = load('base_vla.pt'); self.delta = load('merged_delta.pt')
        self.masks = load('masks.pt'); self.queries = load('merged_queries.pt')
        self.router_head = L1RegressionMoEActionHead(input_dim=896, hidden_dim=896, action_dim=7,
            num_experts=len(self.experts), k_gate=8, action_head_layer_num=1, use_router=True).to(dtype=torch.bfloat16)
        self.router_head.load_state_dict(load('merged_action_head.pt'), strict=True)
        self.proprio = ProprioProjector(llm_dim=896, proprio_dim=8).to(dtype=torch.bfloat16)
        self.proprio.load_state_dict(load('mean_proprio.pt'), strict=True)
        self.action_head = self.router_head
        self.model.norm_stats = self.norms
        for module in (self.model, self.action_head, self.proprio, self.router_head):
            if module is not None: module.eval().to('cuda', dtype=torch.bfloat16)

    def _norm(self, expert):
        if expert not in self.experts: raise ValueError('Unknown normalization expert')
        self.cfg.expert_name = expert
        self.cfg.unnorm_key = self.manifest['specialists'][expert]['norm_key']

    def _score(self, expert, observation, prompt):
        self._activate_mask(expert); self._norm(expert)
        self.router_head.expert_idx = self.experts.index(expert)
        self.router_head.model.use_router = True
        value = self.get_vla_action(self.cfg, self.model, self.processor, observation, prompt,
                                   action_head=self.router_head, proprio_projector=self.proprio, use_minivlm=True)
        if not isinstance(value, dict) or set(value) != {expert}: raise ValueError('Author router did not return one expert score')
        return float(value[expert].detach().float().cpu().item())

    def actions(self, observation, prompt):
        if self.selected is None: raise RuntimeError('begin_episode must run before action inference')
        return self.get_vla_action(self.cfg, self.model, self.processor, observation, prompt,
                                  action_head=self.action_head, proprio_projector=self.proprio, use_minivlm=True)
