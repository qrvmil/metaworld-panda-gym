"""One independently initialized optimizer per task. Resume only from matching checkpoints."""
import ast, fcntl, hashlib, json, os, random, sys, time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Tuple
import numpy as np
import h5py
import torch
import merge_models as merge
from model import ROOT, SRC, INIT_SEED, read, write, specialist, processor, seed
from train_input import TrainInput
from sims import TASKS

FORWARD_SHA = '42ea0965c63b562178df57e0df506fd03ec4717678afba60766e9cdbf0796912'
RECIPE = dict(steps=1000, batch=8, accumulation=2, lr=2e-4, weight_decay=.01,
              adam_betas=[.9, .999], adam_eps=1e-8, lr_milestone=200000, lora_rank=64, lora_alpha=128,
              lora_dropout=0., action_chunk=8, action_dim=7, vision_inputs=2, image_augmentation=True,
              loss='author continuous L1', phase='Training', attention_implementation='eager')


def author_forward(source):
    import torch
    from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
    path = source / 'vla-scripts' / 'finetune.py'
    content = path.read_text()
    node = next(n for n in ast.parse(content).body if getattr(n, 'name', None) == 'run_forward_pass')
    if hashlib.sha256(ast.get_source_segment(content, node).encode()).hexdigest() != FORWARD_SHA:
        raise ValueError('Different author training forward pass')
    return merge._extract_functions(path, ['run_forward_pass'], dict(torch=torch, Tuple=Tuple, Dict=Dict,
                    NUM_TOKENS=64, get_current_action_mask=get_current_action_mask,
                    get_next_actions_mask=get_next_actions_mask))['run_forward_pass']


def initialize_runtime(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import numpy as np
    import tensorflow as tf
    import torch
    tf.config.set_visible_devices([], 'GPU')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Training requires a BF16-capable CUDA device')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # All TensorFlow augmentation ops use explicit stateless seeds.
    tf.random.set_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def rng_state():
    import numpy as np
    import torch
    kind, keys, pos, cached, value = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, keys.tolist(), pos, cached, value),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def restore_rng(saved):
    import numpy as np
    import torch
    random.setstate(saved['python'])
    kind, keys, pos, cached, value = saved['numpy']
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), pos, cached, value))
    torch.set_rng_state(saved['torch'])
    torch.cuda.set_rng_state(saved['cuda'])


def atomic_checkpoint(path, payload):
    import torch
    tmp = path.with_suffix('.partial')
    if path.exists():
        raise FileExistsError(f'Checkpoint already exists: {path}')
    with tmp.open('wb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def init_digest(params):
    h=hashlib.sha256()
    for k in sorted(params):
        p=params[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(p.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def train(index, smoke=False):
    suite,t=('mw','panda')[index//5],index%5
    folder=ROOT/'data'/suite/str(t)
    out=ROOT/('smoke' if smoke else 'training')/suite/str(t)
    if smoke:
        out=out/os.environ['SLURM_JOB_ID']
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    md=read(folder/'manifest.json')
    assert (md['name'],md['prompt'])==TASKS[suite][t] and md['suite']==suite and md['task']==t
    assert len(md['lengths'])==50 and md['sim_sha']==merge.sha256_file('sims.py')
    assert md['data_sha']==merge.sha256_file(folder/'demos.h5')
    initialize_runtime(INIT_SEED)
    print('GPU',torch.cuda.get_device_name(),suite,t)
    proc=processor()
    modules,params=specialist()
    for m in modules.values():
        m.train()
    initial=init_digest(params)
    print('initial',initial)
    contract=dict(suite=suite, task=t, name=md['name'], data=merge.sha256_file(folder/'manifest.json'),
                  init_seed=INIT_SEED,init_sha=initial, sample_seed=t+7, base=read(ROOT/'base.json'),
                  recipe=RECIPE, train_sha=merge.sha256_file(__file__), input_sha=merge.sha256_file('train_input.py'),
                  model_sha=merge.sha256_file('model.py'),smoke=smoke)
    seed(t+7)
    forward=author_forward(SRC)
    optimizer=torch.optim.AdamW(params.values(),lr=2e-4,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=[200000],gamma=.1)
    vision=modules['vlm'].vision_backbone
    patches=vision.get_num_patches()*vision.get_num_images_in_input()
    assert patches==512
    limit=2 if smoke else 1000
    history=[]
    if (out/'resume.pt').exists():
        state=torch.load(out/'resume.pt',map_location='cpu',weights_only=True)
        assert state['contract']==contract
        history=state['history']
        with torch.no_grad():
            for k,v in params.items():
                v.copy_(state['weights'][k])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        restore_rng(state['rng'])
        del state
    start=time.monotonic()
    with h5py.File(folder/'demos.h5') as stream:
        samples=TrainInput(stream,md,md['statistics'],proc,t+7)
        for step in range(len(history)+1,limit+1):
            optimizer.zero_grad(set_to_none=True)
            losses=[]
            for micro in range(2):
                batch=samples.batch(step,micro)
                assert batch['actions'].shape==(8,8,7)
                for k in ('proprio','labels'):
                    batch[k]=batch[k].cuda()
                loss,metrics=forward(modules['vlm'],SimpleNamespace(module=modules['action_head']),modules['proprio'],
                                     batch,None,torch.device('cuda'),True,True,False,patches,
                                     cfg=SimpleNamespace(phase='Training'))
                assert torch.isfinite(loss),step
                (loss/2).backward()
                losses.append(metrics['loss_value'])
            torch.nn.utils.clip_grad_norm_(list(params.values()),float('inf'),error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            history.append(sum(losses)/2)
            assert scheduler.last_epoch==step
            if step<=2 or step%20==0:
                print('update',step,'l1',history[-1],'elapsed',round(time.monotonic()-start,2),
                      'peak_MiB',torch.cuda.max_memory_allocated()//2**20,flush=True)
            if step%200==0 or step==limit:
                weights={k:v.detach().cpu() for k,v in params.items()}
                assert all(torch.isfinite(v).all() for v in weights.values())
                state=dict(contract=contract,history=history,weights=weights)
                if step!=limit:
                    state.update(optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),rng=rng_state())
                    dest=out/'resume.pt'
                else:
                    dest=out/'final.pt'
                tmp=out/'checkpoint.tmp'
                torch.save(state,tmp)
                check=torch.load(tmp,map_location='cpu',mmap=True,weights_only=True)
                assert check['contract']==contract and check['history']==history
                assert all(torch.equal(v,check['weights'][k]) for k,v in weights.items())
                del check,state,weights
                tmp.replace(dest)
                write(out/'progress.json',dict(contract=contract,step=step,loss=history[-1],
                         last50=float(np.mean(history[-50:])),sha=merge.sha256_file(dest),
                         job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name()))
    print('TRAIN_OK',suite,t,len(history))


if __name__=='__main__':
    train(int(os.environ.get('SLURM_ARRAY_TASK_ID','5')), '--smoke' in sys.argv)
