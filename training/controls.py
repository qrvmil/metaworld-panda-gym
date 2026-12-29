"""Privileged teacher and no-motion checks. No learned policy calls or calibration data."""
from pathlib import Path
import os,json
import numpy as np
from merge_models import sha256_file
from sims import Scene


def run(suite,t):
    out=Path(os.environ['W'])/'controls'/suite
    out.mkdir(parents=True,exist_ok=True)
    env=Scene(suite,t)
    rows=[]
    try:
        for i in range(50):
            seed=100000+t*1000+i
            key=env.reset(seed)
            row=dict(episode=i,seed=seed,physical=key)
            for mode in ('teacher','zero'):
                assert env.reset(seed)==key
                teacher=env.demos() if mode=='teacher' else None
                for step in range(1,env.horizon+1):
                    action=next(teacher) if teacher else np.zeros(7)
                    if env.step(action):
                        row[mode]=step
                        break
                else:
                    row[mode]=0
            rows.append(row)
    finally:
        env.close()
    assert len({r['physical'] for r in rows})==50
    result=dict(suite=suite,task=t,name=env.name,prompt=env.prompt,horizon=env.horizon,rows=rows,
                sim_sha=sha256_file('sims.py'), code_sha=sha256_file(__file__),
                counts={mode:sum(r[mode]>0 for r in rows) for mode in ('teacher','zero')})
    tmp=out/f'{t}.partial'
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(out/f'{t}.json')
    print('CONTROLS_OK',env.name,result['counts'],flush=True)


if __name__=='__main__':
    i=int(os.environ['SLURM_ARRAY_TASK_ID'])
    run(('mw','panda')[i//5],i%5)
