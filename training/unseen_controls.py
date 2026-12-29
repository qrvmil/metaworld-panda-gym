"""Make a paired bank of 50 unfiltered starts per task. Never pass privileged state to the VLA."""
from pathlib import Path
import os
import numpy as np
from PIL import Image
from unseen_spec import HeldOut, N, RUN, TEST, photo, save, selection, source_ids, start_seed


def run(t):
    root=Path(os.environ['W'])
    task=TEST[t]
    selection(root,task.suite)
    out=root/RUN/'controls'
    out.mkdir(parents=True,exist_ok=True)
    path=out/f'{t}.json'
    assert not path.exists()
    rows=[]
    for mode in ('zero','teacher' if task.suite=='mw' else 'repeat'):
        env=None
        try:
            for i in range(N):
                if env is None:
                    env=HeldOut(t)
                seed=start_seed(t,i)
                physical=env.reset(seed)
                obs=env.observe()
                initial=photo(obs)
                if mode=='zero':
                    assert all(obs[k].std()>1 for k in ('full_image','wrist_image'))
                    row=dict(episode=i,seed=seed,physical=physical,obs=initial)
                    if not env.mw:
                        row['goal']=env.obs['desired_goal'].tolist()
                        row['initial_success']=bool(env.env.task.is_success(
                            env.obs['achieved_goal'],env.obs['desired_goal']))
                    rows.append(row)
                    if i in (0,1):
                        Image.fromarray(np.hstack([obs['full_image'],obs['wrist_image']])).save(out/f'{t}-{i}.png')
                else:
                    row=rows[i]
                    assert row['physical']==physical and row['obs']==initial,(task.name,i,'reset mismatch')
                if mode=='teacher':
                    teacher=env.demos()
                for step in range(1,env.horizon+1):
                    action=next(teacher) if mode=='teacher' else np.zeros(7,np.float32)
                    if env.step(action):
                        row[mode]=step
                        break
                else:
                    row[mode]=0
                if not env.mw:
                    env.close()
                    env=None
                if (i+1)%10==0:
                    print('progress',t,mode,i+1)
        finally:
            if env is not None:
                env.close()
    assert len({r['physical'] for r in rows})==N
    if task.suite=='panda':
        assert all(r['zero']==r['repeat'] for r in rows)
        assert len({tuple(r['goal']) for r in rows})==N
    counts={m:sum(r[m]>0 for r in rows) for m in ['zero','teacher','repeat'] if m in rows[0]}
    save(path,dict(task=task._asdict(),rows=rows,counts=counts,source=source_ids('unseen_controls.py')))
    print('CONTROL_OK',task.name,counts,'distinct inputs',len({r['obs'] for r in rows}))


if __name__=='__main__':
    run(int(os.environ['SLURM_ARRAY_TASK_ID']))
