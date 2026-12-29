"""Fresh-world controls, with a second world for exact action replay in PyBullet."""
from pathlib import Path
import os,json
import numpy as np
from merge_models import sha256_file
from sims import Scene


def run(t):
    root=Path(os.environ['W'])
    out=root/'fresh'/'panda'
    out.mkdir(parents=True,exist_ok=True)
    reference=json.loads((root/'controls'/'panda'/f'{t}.json').read_text())
    rows=[]
    for previous in reference['rows']:
        seed=previous['seed']
        row=dict(episode=previous['episode'],seed=seed,physical=previous['physical'])
        for mode in ('teacher','zero','replay'):
            env=Scene('panda',t)
            try:
                assert env.reset(seed)==row['physical']
                if mode=='teacher':
                    teacher=env.demos()
                    actions=[]
                for step in range(1,env.horizon+1):
                    if mode=='teacher':
                        a=next(teacher)
                        actions.append(a)
                    elif mode=='zero':
                        a=np.zeros(7)
                    else:
                        a=actions[step-1]
                    if env.step(a):
                        row[mode]=step
                        break
                else:
                    row[mode]=0
            finally:
                env.close()
        assert row['teacher']==row['replay']
        rows.append(row)
    result=dict(reference,rows=rows,code_sha=sha256_file(__file__),
                counts={mode:sum(r[mode]>0 for r in rows) for mode in ('teacher','zero')})
    tmp=out/f'{t}.partial'
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(out/f'{t}.json')
    print('FRESH_OK',reference['name'],result['counts'],flush=True)


if __name__=='__main__':
    run(int(os.environ['SLURM_ARRAY_TASK_ID']))
