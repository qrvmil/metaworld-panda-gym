"""One routing decision per episode. Test cases have no influence on calibration."""
from pathlib import Path
import copy, hashlib, os, sys, time
from types import SimpleNamespace
import h5py
import numpy as np
import torch

import evaluate as ev
from combine import EXPERTS, checkpoint, expand, part
from model import ROOT, SRC, seed, read, write
from sims import TASKS, Scene, decode
from router_repair.scores import fit_calibration, candidate_scores
from router_repair.policy import ScoreCollector
from router_action_only.policy import ActionOnlyRouter

MODES=('sft','oracle','routed')
EVAL_SEED=100000


def metadata(suite,t):
    p=ROOT/'data'/suite/str(t)/'manifest.json'
    md=read(p)
    assert md['sim_sha']==ev.sha256_file('sims.py')
    assert md['name']==TASKS[suite][t][0]
    return md


def snapshot(obs):
    h=hashlib.sha256()
    for k in ('full_image','wrist_image','state'):
        h.update(obs[k].tobytes())
    return h.hexdigest()


class Bank(ev.AuthorPolicyBank):
    def __init__(self,suite):
        path=ROOT/'bundle'/suite
        manifest=read(path/'manifest.json')
        assert manifest['expert_order']==EXPERTS and manifest['suite']==suite
        for file,digest in manifest['files'].items():
            assert ev.sha256_file(path/file)==digest,file
        config={'runtime':{'attention_implementation':'eager','merge_arithmetic':'author-bfloat16'}}
        super().__init__(SRC,path,'mergevla-routed',config,manifest)
        self.suite=suite
        self.model.load_state_dict(self.base,strict=True)
        self.sd=self.model.state_dict()
        self.shared_prop=self.proprio
        self.masked={}
        cache = os.getenv('MASK_CACHE', 'cuda')
        if cache not in ('cuda', 'cpu'):
            raise ValueError('MASK_CACHE must be cuda or cpu')
        for name in EXPERTS:
            masks=self.masks.pop(name)
            assert masks.keys()==self.delta.keys()
            self.masked[name]={k:(self.base[k].cuda()+v.cuda()*masks[k].cuda()).to(cache) for k,v in self.delta.items()}
            self.masked[name]['action_queries.weight']=self.queries.to(cache)
        del self.delta,self.masks
        self.sft_head=None
        self.sft_prop=None
        self.identity=ev.sha256_file(path/'manifest.json')

    @torch.no_grad()
    def _activate_mask(self,expert):
        if self.active_mask!=expert:
            for k,v in self.masked[expert].items():
                self.sd[k].copy_(v)
            self.active_mask=expert
        self.action_head=self.router_head
        self.proprio=self.shared_prop

    def choose(self,index):
        name=EXPERTS[index]
        self._activate_mask(name)
        self._norm(name)
        self.selected=name
        self.action_head.expert_idx=index
        self.action_head.model.use_router=False

    @torch.no_grad()
    def use_sft(self,t):
        from prismatic.models.action_heads import L1RegressionActionHead
        from prismatic.models.projectors import ProprioProjector
        weights,progress=checkpoint(self.suite,t)
        assert progress['sha']==self.manifest['specialists'][EXPERTS[t]]['sha']
        self.model.load_state_dict(expand(self.base,weights),strict=True)
        self.sft_head=L1RegressionActionHead(input_dim=896,hidden_dim=896,action_dim=7).to(torch.bfloat16)
        self.sft_prop=ProprioProjector(llm_dim=896,proprio_dim=8).to(torch.bfloat16)
        self.sft_head.load_state_dict(part(weights,'action_head.'),strict=True)
        self.sft_prop.load_state_dict(part(weights,'proprio.'),strict=True)
        self.action_head=self.sft_head.eval().cuda()
        self.proprio=self.sft_prop.eval().cuda()
        self.active_mask=None
        self.selected=EXPERTS[t]
        self._norm(self.selected)


def train_starts(suite):
    rows=[]
    for t in range(5):
        d=ROOT/'data'/suite/str(t)
        md=metadata(suite,t)
        assert ev.sha256_file(d/'demos.h5')==md['data_sha']
        ids=np.random.default_rng(20261210+t).choice(50,30,replace=False)
        with h5py.File(d/'demos.h5') as f:
            for i in ids:
                obs={k:f[str(i)][k][0] for k in ev.OBSERVATION_KEYS}
                rows.append((t,int(i),md['prompt'],obs))
    return rows


@torch.inference_mode()
def calibrate(bank):
    rows=train_starts(bank.suite)
    collector=ScoreCollector(bank)
    profiles=np.empty((len(rows),5),dtype=float)
    for i,expert in enumerate(EXPERTS):
        for j,(_,_,prompt,obs) in enumerate(rows):
            collector.capture=None
            bank._score(expert,copy.deepcopy(obs),prompt)
            profiles[j,i]=collector.capture[0]
        print('calibration',expert,len(rows))
    collector.handle.remove()
    labels=np.array([r[0] for r in rows])
    cal=fit_calibration(profiles,labels)
    selection=dict(expert_order=EXPERTS,calibration=cal,fit=[[t,i] for t,i,_,_ in rows],
                   profiles=profiles.tolist(),bundle=bank.identity,mode='action-only-centroid')
    router=ActionOnlyRouter(bank,selection)
    sample=router.begin_episode(rows[0][3],rows[0][2])
    router.collector.handle.remove()
    actual=[r['action_score'] for r in sample['scores']]
    assert np.allclose(profiles[0],actual,atol=1e-6,rtol=0)
    assert EXPERTS[int(candidate_scores(profiles,'centroid',cal)[0].argmax())]==sample['selected_expert']
    return selection


@torch.inference_mode()
def run_task(bank,selection,t,out,episodes=50):
    md=metadata(bank.suite,t)
    env=Scene(bank.suite,t)
    router=ActionOnlyRouter(bank,selection)
    code={p:ev.sha256_file(p) for p in ['sims.py','rollouts.py','evaluate.py','combine.py',
          'router_repair/policy.py','router_repair/scores.py','router_action_only/policy.py']}
    identity=ev.digest(dict(bundle=bank.identity,selection=selection,code=code))
    pairs={}
    try:
        for mode in MODES:
            if mode=='sft':
                bank.use_sft(t)
            if mode=='oracle':
                bank.choose(t)
            for i in range(episodes):
                path=out/f'{t}-{i:02d}-{mode}.json'
                seed(42)
                # PyBullet restore_state can retain contact history across episodes.
                if bank.suite=='panda' and (mode!=MODES[0] or i):
                    env.close()
                    env=Scene(bank.suite,t)
                reset_seed=EVAL_SEED+t*1000+i
                physical=env.reset(reset_seed)
                obs=env.observe()
                initial=snapshot(obs)
                assert physical not in md['starts']
                if path.exists():
                    row=read(path)
                    assert row['identity']==identity and row['physical']==physical and row['obs']==initial
                else:
                    route=router.begin_episode(obs,env.prompt) if mode=='routed' else None
                    selected=EXPERTS.index(bank.selected)
                    if mode!='routed':
                        assert selected==t
                    else:
                        assert route['selected_expert']==bank.selected and route['route_count']==1
                    history=[]
                    for step in range(env.horizon):
                        if step%8==0:
                            if step:
                                obs=env.observe()
                            chunk=np.asarray(bank.actions(dict(obs),env.prompt),dtype=np.float32)
                            assert chunk.shape==(8,7) and np.isfinite(chunk).all()
                        action=chunk[step%8]
                        history.append(decode(action,env.dim).tolist())
                        success=env.step(action)
                        if success:
                            break
                    row=dict(suite=env.suite,task=t,name=env.name,prompt=env.prompt,
                             mode=mode,seed=reset_seed,episode=i,physical=physical,obs=initial,
                             route=route,selected=selected,success=success,steps=len(history),
                             actions=history,identity=identity,bundle=bank.identity,
                             job=os.environ['SLURM_JOB_ID'])
                    write(path,row)
                if i not in pairs:
                    pairs[i]=(row['physical'],row['obs'])
                assert pairs[i]==(row['physical'],row['obs'])
                if i%5==4 or i==0:
                    print('episode',bank.suite,t,mode,i,row['selected'],row['success'],time.ctime())
        assert len(set(pairs.values()))==episodes
    finally:
        router.collector.handle.remove()
        env.close()


def main(suite, calibrate_only=False):
    seed(42)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    bank=Bank(suite)
    out=ROOT/'eval'/suite
    out.mkdir(parents=True,exist_ok=True)
    sel=out/'selection.json'
    if not sel.exists():
        write(sel,calibrate(bank))
    selection=read(sel)
    assert selection['bundle']==bank.identity
    from unseen_spec import selection as validated_selection
    validated_selection(ROOT,suite)
    if calibrate_only:
        print('CALIBRATION_OK',sel)
        return
    for t in range(5):
        run_task(bank,selection,t,out)
    print('ROLLOUTS_OK',suite)


if __name__=='__main__':
    main(sys.argv[1], '--calibrate-only' in sys.argv)
