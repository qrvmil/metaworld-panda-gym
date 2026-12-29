"""Render one recorded start or one image per task."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from sims import CONFIG, TASKS, TEST, Scene, HeldOut


def preview(name, split, index, out):
    suite = next(s for s in CONFIG if name in CONFIG[s]['tasks'])
    task = CONFIG[suite]['tasks'][name]
    if split + '_seeds' not in task:
        raise ValueError(f'{name} has no training split')
    seed = task[split + '_seeds'][index]
    if task['split'] == 'seen':
        scene = Scene(suite, [k for k, _ in TASKS[suite]].index(name))
    else:
        scene = HeldOut([r[2] for r in TEST].index(name))
    try:
        physical = scene.reset(seed)
        obs = scene.observe()
        out.mkdir(parents=True, exist_ok=True)
        path = out / f'{name}-{split}-{seed}.png'
        Image.fromarray(np.hstack([obs['full_image'], obs['wrist_image']])).save(path)
        print(path, physical, flush=True)
    finally:
        scene.close()


if __name__ == '__main__':
    tasks = [n for c in CONFIG.values() for n in c['tasks']]
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=tasks+['all'])
    parser.add_argument('--split', choices=['train','eval'], default='eval')
    parser.add_argument('--index', type=int, choices=range(50), default=0)
    parser.add_argument('--out', type=Path, default=Path('frames'))
    args = parser.parse_args()
    for name in (tasks if args.task == 'all' else [args.task]):
        if args.task == 'all' and args.split == 'train' and name in [r[2] for r in TEST]:
            continue
        preview(name, args.split, args.index, args.out)
