"""One independent Slurm element per held-out task, all six policies paired within it."""
import os
import time
import numpy as np
import torch

from model import ROOT, seed
from rollouts import Bank
from router_action_only.policy import ActionOnlyRouter
from sims import decode
from unseen_spec import (EXPERTS, MODES, N, RUN, TEST, HeldOut, photo,
                         read, save, selection, sha, source_ids, start_seed)


def init_run(t):
    spec=TEST[t]
    sel=selection(ROOT,spec.suite)
    root=ROOT/RUN
    path=root/'controls'/f'{t}.json'
    ref=read(path)
    assert ref['task']==spec._asdict() and len(ref['rows'])==N
    assert ref['source']==source_ids('unseen_controls.py')
    out=root/'eval'/str(t)
    out.mkdir(parents=True,exist_ok=True)
    job_spec=dict(task=spec._asdict(),bundle=sel['bundle'],selector=sha(ROOT/'eval'/spec.suite/'selection.json'),
                  controls=sha(path),n=N,modes=list(MODES),source=source_ids(
                  'unseen_rollouts.py','model.py','rollouts.py','combine.py','merge_models.py',
                  'evaluate.py','router_action_only/policy.py','router_repair/policy.py','router_repair/scores.py'))
    manifest=out/'protocol.json'
    if manifest.exists():
        assert read(manifest)==job_spec
    else:
        save(manifest,job_spec)
    return sel,ref['rows'],out,sha(manifest)


@torch.inference_mode()
def run(t):
    seed(42)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    sel,controls,out,identity=init_run(t)
    task=TEST[t]
    print('UNSEEN',t,task.name,task.prompt,torch.cuda.get_device_name(),identity)
    with torch.inference_mode(False):
        bank=Bank(task.suite)
    assert bank.identity==sel['bundle'] and list(EXPERTS)==bank.experts
    paired={}
    for mode in MODES:
        router=None
        env=None
        try:
            if mode=='routed':
                router=ActionOnlyRouter(bank,sel)
            else:
                bank.use_sft(EXPERTS.index(mode))
            successes=0
            for i,control in enumerate(controls):
                path=out/f'{mode}-{i:02d}.json'
                seed(42)
                if env is None:
                    env=HeldOut(t)
                start=start_seed(t,i)
                physical=env.reset(start)
                obs=env.observe()
                initial=photo(obs)
                assert (i,start,physical)==(control['episode'],control['seed'],control['physical']),(t,i,'physical')
                assert paired.setdefault(i,initial)==initial,(t,i,mode,'camera mismatch')
                if i==0:
                    print('ready',t,mode,'frame matches CPU control',initial==control['obs'],flush=True)
                header=dict(identity=identity,task=t,episode=i,mode=mode,seed=start,physical=physical,
                            obs=initial,prompt=task.prompt,name=task.name)
                if path.exists():
                    row=read(path)
                    assert all(row[k]==v for k,v in header.items())
                else:
                    route=router.begin_episode(obs,task.prompt) if router else None
                    chosen=bank.selected
                    if router:
                        assert route['selected_expert']==chosen and route['route_count']==1
                    else:
                        assert chosen==mode
                    assert chosen in EXPERTS and bank.cfg.unnorm_key==chosen
                    history=[]
                    for step in range(task.horizon):
                        if step%8==0:
                            if step:
                                obs=env.observe()
                            chunk=np.asarray(bank.actions(dict(obs),task.prompt),dtype=np.float32)
                            assert chunk.shape==(8,7) and np.isfinite(chunk).all()
                        action=chunk[step%8]
                        history.append(decode(action,env.dim).tolist())
                        success=env.step(action)
                        if success:
                            break
                    row=dict(**header,route=route,selected=chosen,success=success,steps=len(history),
                             actions=history,job=os.environ['SLURM_JOB_ID'])
                    save(path,row)
                successes+=int(row['success'])
                if i==0 or (i+1)%5==0:
                    print('progress',t,mode,i+1,'successes',successes,time.ctime(),flush=True)
                if not env.mw:
                    env.close()
                    env=None
        finally:
            if router:
                router.collector.handle.remove()
            if env is not None:
                env.close()
        print('POLICY_OK',task.name,mode,successes,N)
    assert len(paired)==N
    print('TASK_OK',task.name,len(MODES)*N)


if __name__=='__main__':
    run(int(os.environ['SLURM_ARRAY_TASK_ID']))
