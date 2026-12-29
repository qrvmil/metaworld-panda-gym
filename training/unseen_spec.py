"""Held-out tasks only. No optimizer, demonstrations, calibration fit or task-ID routing."""
import hashlib
import json
import os
from pathlib import Path
from typing import NamedTuple
import numpy as np
from sims import TASKS, Scene

HERE = Path(__file__).resolve().parent
RUN = 'unseen'
N = 50
EXPERTS = tuple(f'sft-{i}' for i in range(5))
MODES = ('routed', *EXPERTS)
TEXTURE = '6d7a1dc3691f7a42b1b227b68f3d59dc66381f691e62e51fb296602135ba340b'


class Task(NamedTuple):
    suite: str
    group: str
    name: str
    prompt: str
    horizon: int


TEST = (
    Task('mw','near','window-close-v3','close the window',150),
    Task('mw','near','faucet-close-v3','turn off the faucet',150),
    Task('mw','near','button-press-topdown-v3','press the button from above',150),
    Task('mw','far','door-open-v3','open the door',150),
    Task('mw','far','push-v3','push the puck to the target',150),
    Task('mw','far','pick-place-v3','pick up the puck and place it at the target',150),
    Task('panda','flip','PandaFlip-v3','flip the cube to match the target orientation',50),
)
assert len({t.name for t in TEST})==len(TEST)
assert all(t.name not in {n for n,_ in TASKS[t.suite]} for t in TEST)


def start_seed(t,i):
    assert 0<=t<len(TEST) and 0<=i<N
    return 200000 + t*1000 + i


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path,row):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f'.{os.getpid()}.partial')
    tmp.write_text(json.dumps(row,sort_keys=True,allow_nan=False))
    tmp.replace(path)


def source_ids(*files):
    return {f:sha(HERE/f) for f in ('sims.py','unseen_spec.py',*files)}


def selection(root,suite):
    manifest=root/'bundle'/suite/'manifest.json'
    path=root/'eval'/suite/'selection.json'
    models,sel=read(manifest),read(path)
    assert models['suite']==suite and sel['bundle']==sha(manifest)
    assert models['expert_order']==sel['expert_order']==list(EXPERTS)
    assert sel['mode']=='action-only-centroid'
    for k,e in enumerate(EXPERTS):
        spec=models['specialists'][e]['contract']
        assert (spec['suite'],spec['task'],spec['name'])==(suite,k,TASKS[suite][k][0])
    # Verify the original labelled training subset without changing any parameters.
    expected=[[k,int(i)] for k in range(5)
              for i in np.random.default_rng(20261210+k).choice(50,30,replace=False)]
    assert sel['fit']==expected
    from router_repair.scores import fit_calibration
    fitted=fit_calibration(sel['profiles'], [t for t,i in expected])
    for key,value in fitted.items():
        np.testing.assert_allclose(sel['calibration'][key],value,atol=1e-10,rtol=0)
    return sel


def photo(obs):
    h=hashlib.sha256()
    for key in ('full_image','wrist_image','state'):
        h.update(obs[key].tobytes())
    return h.hexdigest()


class HeldOut(Scene):
    """Reuse the seen observation/action adapters without changing their task registry."""
    def __init__(self,t):
        self.task=t
        self.suite,_,self.name,self.prompt,self.horizon=TEST[t]
        self.mw=self.suite=='mw'
        self.renderer=None
        if self.mw:
            from metaworld.env_dict import ALL_V3_ENVIRONMENTS
            from metaworld.policies import ENV_POLICY_MAP
            self.env=ALL_V3_ENVIRONMENTS[self.name]()
            self.env._set_task_called=True
            self.env._partially_observable=False
            self.env._freeze_rand_vec=False
            self.env.seeded_rand_vec=True
            self.expert=ENV_POLICY_MAP[self.name]()
        else:
            import gymnasium
            import panda_gym.assets
            from unittest.mock import patch
            assets=HERE.parent/'unseen_assets'
            assert sha(assets/'colored_cube.png')==TEXTURE
            # The 3.0.7 wheel omits the upstream texture. Supply it only for construction.
            with patch.object(panda_gym.assets,'get_data_path',return_value=str(assets)):
                self.env=gymnasium.make(self.name,render_mode='rgb_array',renderer='Tiny').unwrapped
            # TinyRenderer multiplies the texture by the body's tint. Preserve the face colours.
            sim=self.env.sim
            sim.physics_client.changeVisualShape(sim._bodies_idx['object'],-1,rgbaColor=[1.,1.,1.,1.])
            self.initial=self.env.save_state()
        self.dim=self.env.action_space.shape[0]
        assert self.dim==4

    def reset(self,seed):
        if self.mw:
            return super().reset(seed)
        # Flip uses SciPy Rotation.random() in addition to the Gymnasium RNG.
        saved=np.random.get_state()
        try:
            np.random.seed(seed)
            return super().reset(seed)
        finally:
            np.random.set_state(saved)
