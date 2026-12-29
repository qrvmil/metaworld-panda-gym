"""Privileged Meta-World control and replay in the unmodified VLA simulator."""
import os
from pathlib import Path
import numpy as np
from unseen_spec import HeldOut, N, RUN, read, save, sha, start_seed


def run(t):
    env=HeldOut(t)
    assert env.mw
    base=Path(os.environ['W'])/RUN/'controls'
    ref=read(base/f'{t}.json')
    out=base/f'privileged-{t}.json'
    assert not out.exists()
    # Mirror Meta-World's set_task(): invalidate the cached partially observed bounds.
    # No VLA receives this privileged observation. Replay the actions in the VLA env.
    env.env.__dict__.pop('sawyer_observation_space',None)
    replay=HeldOut(t)
    rows=[]
    try:
        for i,row in enumerate(ref['rows']):
            seed=start_seed(t,i)
            assert env.reset(seed)==replay.reset(seed)==row['physical']
            ctl=env.demos()
            end=0
            for j in range(1,env.horizon+1):
                a=next(ctl)
                ok=env.step(a)
                assert ok==replay.step(a)
                assert not env.env._did_see_sim_exception and not replay.env._did_see_sim_exception
                assert np.array_equal(env.obs[:-3],replay.obs[:-3])
                if j==1:
                    assert np.linalg.norm(env.obs[-3:])>0
                if ok:
                    end=j
                    break
            rows.append(dict(seed=seed,physical=row['physical'],teacher=end))
            if i%10==0:
                print('replay',i,end,flush=True)
    finally:
        env.close()
        replay.close()
    total=sum(r['teacher']>0 for r in rows)
    assert len(rows)==N and total>0
    save(out,dict(rows=rows,teacher=total,source=sha(__file__),controls=sha(base/f'{t}.json')))
    print('PRIVILEGED_OK',t,total)


if __name__=='__main__':
    run(int(os.environ['SLURM_ARRAY_TASK_ID']))
