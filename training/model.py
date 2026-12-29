"""Prismatic bootstrap and fresh, shared initialization of individual LoRA experts."""
import os, json, random
from pathlib import Path
import numpy as np
import torch
from merge_models import sha256_file, verify_author_source
from base_state import load_base_state

ROOT=Path(os.environ['W'])
SRC=Path('author').resolve()
CONFIG=SRC/'pretrained_models/configs'
INIT_SEED=2176
BASE_SHA='d86525b8d21865b2e83d4a403ee9d1b641579bb41259111d7e3cc7f7ed46564a'


def seed(x):
    random.seed(x)
    np.random.seed(x)
    torch.manual_seed(x)
    torch.cuda.manual_seed_all(x)


def read(p):
    return json.loads(Path(p).read_text())


def write(p,obj):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(p)


def processor():
    from transformers import AutoConfig,AutoImageProcessor,AutoProcessor
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor,PrismaticProcessor
    AutoConfig.register('openvla',OpenVLAConfig,exist_ok=True)
    AutoImageProcessor.register(OpenVLAConfig,PrismaticImageProcessor,exist_ok=True)
    AutoProcessor.register(OpenVLAConfig,PrismaticProcessor,exist_ok=True)
    return PrismaticProcessor.from_pretrained(str(CONFIG),local_files_only=True,trust_remote_code=False)


def empty():
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    cfg=OpenVLAConfig.from_pretrained(str(CONFIG),local_files_only=True)
    cfg._attn_implementation='eager'
    model=OpenVLAForActionPrediction._from_config(cfg,torch_dtype=torch.bfloat16,attn_implementation='eager')
    model.vision_backbone.set_num_images_in_input(2)
    return model


def initialize():
    from prismatic.models.materialize import get_vision_backbone_and_transform
    from prismatic.vla.datasets import RLDSBatchTransform
    from experiments.robot.openvla_utils import get_vla_action
    verify_author_source(SRC)
    seed(INIT_SEED)
    assert read(ROOT/'aux.json')['file_count']==9
    print('processor',processor().tokenizer.pad_token_id)
    cfg=read(ROOT/'base/config.json')['model']
    assert cfg['vision_backbone_id']=='dinosiglip-vit-so-224px' and cfg['image_resize_strategy']=='resize-naive'
    vision,_=get_vision_backbone_and_transform(cfg['vision_backbone_id'],cfg['image_resize_strategy'],1)
    print('vision ready')
    model=empty()
    print('constructing base')
    base=load_base_state(ROOT/'base',model.state_dict(),BASE_SHA,expected_size=2630986501,vision_state=vision.state_dict())
    model.load_state_dict(base,strict=True)
    path=ROOT/'base_vla.pt'
    assert not path.exists()
    torch.save(base,path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)
    write(ROOT/'base.json',dict(sha256=sha256_file(path), source=BASE_SHA,keys=len(base)))
    print('BASE_OK',len(base))


def base_state():
    path=ROOT/'base_vla.pt'
    assert sha256_file(path)==read(ROOT/'base.json')['sha256']
    return torch.load(path,weights_only=True,map_location='cpu',mmap=True)


def specialist(device='cuda'):
    from peft import get_peft_model,LoraConfig
    from prismatic.models.action_heads import L1RegressionActionHead
    from prismatic.models.projectors import ProprioProjector
    verify_author_source(SRC)
    seed(INIT_SEED)
    vlm=empty()
    state=base_state()
    del state['action_queries.weight']
    assert vlm.load_state_dict(state,strict=False)==(['action_queries.weight'],[])
    del state
    vlm=vlm.to(device)
    vlm=get_peft_model(vlm,LoraConfig(r=64,lora_alpha=128,lora_dropout=0.,target_modules='all-linear',
                                    init_lora_weights='gaussian'))
    vlm.base_model.model.action_queries.weight.requires_grad_(True)
    prop=ProprioProjector(llm_dim=896,proprio_dim=8).to(device,torch.bfloat16)
    head=L1RegressionActionHead(input_dim=896,hidden_dim=896,action_dim=7).to(device,torch.bfloat16)
    models=dict(vlm=vlm,proprio=prop,action_head=head)
    params={f'{name}.{k}':v for name,m in models.items() for k,v in m.named_parameters() if v.requires_grad}
    assert len(params)==1235 and sum(x.numel() for x in params.values())==264660255
    assert all(v.dtype==torch.bfloat16 for v in params.values())
    return models,params


if __name__=='__main__':
    initialize()
