"""One independent TIES-Sum/TALL bundle per suite. No LIBERO specialists."""
import os, sys
from pathlib import Path
from types import SimpleNamespace
import torch
import merge_models as merge
from model import ROOT,SRC,CONFIG,base_state,seed,read,write
from sims import TASKS

EXPERTS=[f'sft-{i}' for i in range(5)]
ARITH='author-bfloat16'


def part(weights,prefix):
    return {k.removeprefix(prefix):v for k,v in weights.items() if k.startswith(prefix)}


def checkpoint(suite,t):
    folder=ROOT/'training'/suite/str(t)
    progress=read(folder/'progress.json')
    assert progress['step']==1000 and merge.sha256_file(folder/'final.pt')==progress['sha']
    item=torch.load(folder/'final.pt',map_location='cpu',weights_only=True,mmap=True)
    contract=item['contract']
    assert contract==progress['contract'] and not contract['smoke']
    assert contract['suite']==suite and contract['task']==t and contract['name']==TASKS[suite][t][0]
    assert contract['data']==merge.sha256_file(ROOT/'data'/suite/str(t)/'manifest.json')
    assert contract['base']==read(ROOT/'base.json')
    assert len(item['history'])==1000 and len(item['weights'])==1235
    assert all(v.dtype==torch.bfloat16 and torch.isfinite(v).all() for v in item['weights'].values())
    return item['weights'],progress


def expand(base,weights):
    """Fold adapters as W + BF16(BA) * alpha/r. Keep the queries separate in TIES."""
    state=dict(base)
    adapter=part(weights,'vlm.base_model.model.')
    state['action_queries.weight']=adapter.pop('action_queries.weight')
    keys=[key.removesuffix('.lora_A.default.weight') for key in adapter if key.endswith('.lora_A.default.weight')]
    assert len(keys)*2==len(adapter)>0
    for name in keys:
        a,b=[adapter[f'{name}.lora_{side}.default.weight'] for side in ('A','B')]
        target=name+'.weight'
        assert a.shape[0]==b.shape[1]==64
        # PEFT also targets the vision patch projections, which are Conv2d layers.
        # B is 1x1 there. Flatten spatial dimensions of A before folding.
        assert a.ndim==b.ndim and (a.ndim==2 or (a.ndim==4 and b.shape[2:]==(1,1)))
        update=(b.flatten(1).float() @ a.flatten(1).float()).view_as(base[target]).to(torch.bfloat16)*2
        assert state[target].shape==update.shape
        state[target]=base[target]+update
    return state


@torch.no_grad()
def combine(suite):
    from prismatic.models.action_heads import L1RegressionActionHead
    from prismatic.models.projectors import ProprioProjector
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK',4)))
    seed(42)
    merge.verify_author_source(SRC)
    path=ROOT/'bundle'/suite
    path.mkdir(parents=True,exist_ok=True)
    assert not (path/'manifest.json').exists()
    for name,src in (('assets',CONFIG),('base_vla.pt',ROOT/'base_vla.pt')):
        if not (path/name).exists():
            (path/name).symlink_to(src)
        assert (path/name).resolve()==src.resolve()
    base=base_state()
    experts,heads,props,queries,progress,norms=[],{},[],[],{},{}
    for t,name in enumerate(EXPERTS):
        w,p=checkpoint(suite,t)
        progress[name]=p
        vlm=expand(base,w)
        queries.append({'q':vlm['action_queries.weight']})
        experts.append(vlm)
        head=part(w,'action_head.')
        heads[name]=SimpleNamespace(hidden_dim=896,state_dict=lambda sd=head:sd)
        props.append(part(w,'proprio.'))
        norms[name]=read(ROOT/'data'/suite/str(t)/'manifest.json')['statistics']
        print('expanded',name)
    assert len({p['contract']['init_sha'] for p in progress.values()})==1
    assert len({p['contract']['train_sha'] for p in progress.values()})==1
    ties=merge.load_author_ties_functions(SRC)['disjoint_merge']
    delta,masks=merge.merge_vlm_ties(base,experts,merge_func=ties,arithmetic=ARITH)
    del experts
    size=sum(v.numel() for v in delta.values())
    counts=[sum(int(x.sum()) for x in m.values()) for m in masks]
    assert size>0 and all(0<n<size for n in counts)
    assert all(torch.isfinite(v).all() for v in delta.values())
    print('masks',size,counts)
    torch.save(delta,path/'merged_delta.pt')
    torch.save(dict(zip(EXPERTS,masks)),path/'masks.pt')
    del delta,masks
    mean=lambda values: merge.mean_state_dict(values,arithmetic=ARITH)
    mean_head=mean([h.state_dict() for h in heads.values()])
    trunk=L1RegressionActionHead(input_dim=896,hidden_dim=896,action_dim=7).to(torch.bfloat16)
    trunk.load_state_dict(mean_head,strict=True)
    moe=merge.load_author_moe_builder(SRC)(trunk,heads,k_gate=8,action_head_layer_num=1)
    merge.verify_moe_assembly(moe.state_dict(),mean_head,list(heads.values()))
    torch.save(moe.state_dict(),path/'merged_action_head.pt')
    torch.save(mean(queries)['q'],path/'merged_queries.pt')
    mean_prop=mean(props)
    ProprioProjector(llm_dim=896,proprio_dim=8).to(torch.bfloat16).load_state_dict(mean_prop,strict=True)
    torch.save(mean_prop,path/'mean_proprio.pt')
    write(path/'normalization.json',norms)
    files={p.name:merge.sha256_file(p) for p in path.iterdir() if p.is_file()}
    write(path/'manifest.json',dict(suite=suite,expert_order=EXPERTS,files=files,
          specialists={name:dict(norm_key=name,**p) for name,p in progress.items()},
          coordinates=size,nonzeros=counts,mask_density=[n/size for n in counts],
          algorithm='TIES sum, untrimmed, scale 1, TALL 0.6, last block and readout private, SVD rank 8',
          arithmetic=ARITH, code=merge.sha256_file(__file__)))
    print('BUNDLE_OK',suite)


if __name__=='__main__':
    combine(sys.argv[1])
