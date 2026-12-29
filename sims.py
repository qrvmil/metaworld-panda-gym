"""Two independent native physics backends. Only demos() gets privileged state."""
import hashlib
import numpy as np

from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
CONFIG = {d['suite']:d for d in (json.loads(f.read_text()) for f in (HERE/'configs').glob('*.json'))}
TASKS = {s:[(k,r['prompt']) for k,r in d['tasks'].items() if r['split']=='seen'] for s,d in CONFIG.items()}
HORIZONS = {s:[d['tasks'][k]['horizon'] for k,_ in TASKS[s]] for s,d in CONFIG.items()}

def encode(a):
    # XYZ, three unused rotations, continuous native gripper if present.
    assert len(a) in (3, 4)
    return np.array([*a[:3],0,0,0,a[3] if len(a)==4 else 0], np.float32)


def decode(a, dim):
    assert dim in (3,4) and len(a)==7 and np.isfinite(a).all()
    return np.clip(np.asarray(a, np.float32)[[0,1,2,6]][:dim],-1,1)


class Scene:
    def __init__(self, suite, task):
        self.suite, self.task = suite, task
        self.name, self.prompt = TASKS[suite][task]
        self.horizon = HORIZONS[suite][task]
        self.mw = suite == 'mw'
        self.renderer = None
        if self.mw:
            from metaworld.env_dict import ALL_V3_ENVIRONMENTS
            from metaworld.policies import ENV_POLICY_MAP
            self.env = ALL_V3_ENVIRONMENTS[self.name]()
            self.env._set_task_called = True
            self.env._partially_observable = False
            self.env._freeze_rand_vec = False
            self.env.seeded_rand_vec = True
            self.expert = ENV_POLICY_MAP[self.name]()
        else:
            import gymnasium, panda_gym
            self.env = gymnasium.make(self.name, render_mode='rgb_array', renderer='Tiny').unwrapped
            # TinyRenderer ignores translucency. Make the native goal markers distinguishable.
            sim = self.env.sim
            for name, body in sim._bodies_idx.items():
                if name.startswith('target'):
                    sim.physics_client.changeVisualShape(body, -1, rgbaColor=[1.,.4,.03,1.])
            self.initial = self.env.save_state()
        self.dim = self.env.action_space.shape[0]

    def reset(self, seed):
        e = self.env
        if self.mw:
            import mujoco
            mujoco.mj_resetData(e.model, e.data)
            e.seed(seed)
            self.obs, _ = e.reset()
            physical = np.r_[e.data.qpos, e.data.qvel, e.data.mocap_pos.flatten(), self.obs, e._last_rand_vec]
        else:
            e.restore_state(self.initial)
            self.obs, _ = e.reset(seed=seed)
            physical = np.concatenate([self.obs[k] for k in ('observation','achieved_goal','desired_goal')])
        assert np.isfinite(physical).all()
        return hashlib.sha256(physical.astype('<f8').tobytes()).hexdigest()

    def observe(self):
        e = self.env
        N = CONFIG[self.suite]['resolution']
        cameras = CONFIG[self.suite]['cameras']
        if self.mw:
            import mujoco
            if self.renderer is None:
                self.renderer = mujoco.Renderer(e.model, height=N, width=N)
            def cam(name):
                self.renderer.update_scene(e.data, camera=name)
                return self.renderer.render().copy()
            full, wrist = cam(cameras['overview']), cam(cameras['wrist'])
            if cameras['rotate_overview_180']:
                full = full[::-1,::-1].copy()
            xyz, opening = self.obs[:3], self.obs[3]
        else:
            xyz, opening = e.robot.get_ee_position(), e.robot.get_fingers_width()
            overview = cameras['overview']
            wrist_cam = cameras['wrist'].copy()
            wrist_cam['target_position'] = xyz + wrist_cam.pop('offset')
            full = e.sim.render(width=N, height=N, **dict(overview, target_position=np.array(overview['target_position'])))
            wrist = e.sim.render(width=N, height=N, **wrist_cam)
        # Native controllers fix the orientation. Avoid inputting task state or goal coordinates.
        state = np.array([*xyz,0,0,0,opening/2,opening/2],dtype=np.float32)
        assert np.isfinite(state).all()
        assert all(x.shape==(N,N,3) and x.dtype==np.uint8 for x in (full,wrist))
        return dict(full_image=full, wrist_image=wrist, state=state)

    def step(self, action):
        self.obs, _, done, timeout, info = self.env.step(decode(action,self.dim))
        success = bool(info['success' if self.mw else 'is_success'])
        if (done or timeout) and not success:
            raise RuntimeError('Unexpected termination')
        return success

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
        self.env.close()

    def demos(self):
        if self.mw:
            while True:
                yield encode(np.clip(self.expert.get_action(self.obs),-1,1))
        else:
            yield from self.panda_demo()

    def panda_demo(self):
        goal = self.obs['desired_goal'].copy()
        def xyz():
            return self.obs['observation'][:3]
        def obj(which=0):
            return self.obs['achieved_goal'][3*which:3*which+3]
        def move(target, grip=0., speed=.48, tol=.009, limit=16):
            for _ in range(limit):
                d = np.asarray(target)-xyz()
                if np.linalg.norm(d) < tol:
                    return
                yield encode([*(d*min(24.,speed/np.linalg.norm(d))),grip])
        if self.task == 0:
            yield from move(goal, speed=.13, limit=50)
        elif self.task in (1,2):
            slide = self.task == 2
            d = goal[:2]-obj()[:2]
            unit = d/max(1e-8,np.linalg.norm(d))
            start = obj()[:2] - .083*unit
            z = .011 if slide else .019
            yield from move([*start,.14])
            yield from move([*start,z], speed=.32)
            while True:
                vector = goal[:2]-obj()[:2]
                dist = np.linalg.norm(vector)
                normal = vector/max(dist,1e-8)
                corr = obj()[:2]-xyz()[:2]
                lateral = corr - normal*normal.dot(corr)
                speed = min(.78, max(.3, dist*1.6)) if slide else .28
                yield encode([*(speed*normal+22*lateral), 20*(z-xyz()[2])])
        else:
            for i in range(len(goal)//3):
                g = goal[i*3:i*3+3]
                yield from move([*obj(i)[:2],.14],1.)
                yield from move([*obj(i)[:2],.019],1.,speed=.35,tol=.005)
                for _ in range(4):
                    yield encode([0,0,0,-1])
                yield from move([*xyz()[:2],max(.14,g[2])],-1.,speed=.31)
                yield from move([*g[:2],max(.14,g[2])],-1.,speed=.37)
                yield from move([*g[:2],g[2]+.006],-1.,speed=.28)
                for _ in range(3):
                    yield encode([0,0,0,1])
                yield from move([*xyz()[:2],.16],1.)
        while True:
            yield encode([0,0,0,0])




TEXTURE = '6d7a1dc3691f7a42b1b227b68f3d59dc66381f691e62e51fb296602135ba340b'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

TEST = [(s,r['group'],k,r['prompt'],r['horizon']) for s in ('mw','panda')
        for k,r in CONFIG[s]['tasks'].items() if r['split']=='unseen']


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
            assets=HERE/'unseen_assets'
            if not (assets/'colored_cube.png').exists():
                raise FileNotFoundError('Follow the PandaFlip texture setup in README.md')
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

    def demos(self):
        if not self.mw:
            raise ValueError('PandaFlip has no teacher')
        return super().demos()
