"""Generate the first 50 successful replayable demonstrations with full eight-step windows."""
import json, os, hashlib, argparse
from pathlib import Path
import h5py
import numpy as np
from PIL import Image
from sims import Scene
def sha256_file(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()




def stats(x):
    return {k: a.tolist() for k, a in dict(mean=x.mean(0), std=x.std(0), min=x.min(0),
            max=x.max(0), q01=np.quantile(x,.01,axis=0), q99=np.quantile(x,.99,axis=0)).items()}


def generate(suite, task, root):
    scene = Scene(suite,task)
    dest = root / 'data' / suite / str(task)
    dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'manifest.json').exists()
    attempts, starts, lengths, samples, commands = [], [], [], [], []
    path = dest/'demos.h5'
    tmp = dest/f"{os.getpid()}.partial"
    try:
        with h5py.File(tmp,'x') as stream:
            for i in range(1000):
                seed=10000+task*1000+i
                start = scene.reset(seed)
                actions=[]
                for _, a in zip(range(scene.horizon), scene.demos()):
                    actions.append(a)
                    if scene.step(a):
                        break
                else:
                    attempts.append([seed,'failed'])
                    continue
                if len(actions)<8:
                    attempts.append([seed,'short'])
                    continue
                assert start==scene.reset(seed) and start not in starts
                obs=[]
                for j,a in enumerate(actions):
                    obs.append(scene.observe())
                    if scene.step(a)!=(j==len(actions)-1):
                        attempts.append([seed,'nonrepeat'])
                        break
                else:
                    if not starts:
                        Image.fromarray(np.hstack([obs[0]['full_image'],obs[0]['wrist_image']])).save(dest/'start.png')
                    group=stream.create_group(str(len(starts)))
                    for key in obs[0]:
                        values=np.stack([o[key] for o in obs])
                        if key=='state':
                            samples.append(values)
                        else:
                            assert values[0].std()>1
                        group.create_dataset(key,data=values,chunks=(1,*values.shape[1:]),compression='lzf')
                    group.create_dataset('actions',data=np.stack(actions))
                    starts.append(start)
                    lengths.append(len(actions))
                    commands.append(np.stack(actions))
                    attempts.append([seed,'accepted'])
                    print(suite,task,len(starts),seed,len(actions),flush=True)
                    if len(starts)==50:
                        break
    finally:
        scene.close()
    assert len(starts)==50, (len(starts),len(attempts))
    tmp.replace(path)
    state, action = np.concatenate(samples), np.concatenate(commands)
    assert np.isfinite(state).all() and np.isfinite(action).all()
    statistics = dict(proprio=stats(state),action=stats(action),num_trajectories=50,num_transitions=len(state))
    statistics['action']['mask']=[True]*6+[False]
    # Constant proprio dimensions are zero in the training transform and at inference.
    statistics['proprio']['mask']=(state.max(0)!=state.min(0)).tolist()
    with h5py.File(path) as f:
        assert len(f)==50 and all(np.array_equal(f[str(i)]['actions'][:],commands[i]) for i in range(50))
    row=dict(suite=suite, task=task, name=scene.name,prompt=scene.prompt, lengths=lengths, attempts=attempts,
             starts=starts, statistics=statistics, dim=scene.dim, horizon=scene.horizon, data_sha=sha256_file(path),
             sim_sha=sha256_file(Path(__file__).with_name('sims.py')), collect_sha=sha256_file(__file__))
    tmp.write_text(json.dumps(row,indent=2,allow_nan=False))
    tmp.replace(dest/'manifest.json')
    print('DATA_OK',suite,task,len(attempts),sum(lengths))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('suite',choices=['mw','panda'])
    parser.add_argument('task',type=int,choices=range(5))
    parser.add_argument('--out',type=Path,default=Path('runs'))
    args = parser.parse_args()
    generate(args.suite,args.task,args.out)
