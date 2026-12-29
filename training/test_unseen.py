"""Audit tests. Build synthetic matched episodes in a temporary directory."""
import csv
from pathlib import Path
import tempfile
import unittest
import numpy as np
from unseen_spec import (EXPERTS, MODES, N, TEST, read, save, selection,
                         sha, source_ids, start_seed, TASKS)
from unseen_report import check_calibration, check_route, report, summarize

DATA=Path(__file__).resolve().parent/'reference'


def fake_route(cal):
    mean,scale,centroids=cal
    x=centroids[1]*scale+mean
    scores=-np.square((x-mean)/scale-centroids).mean(1)
    return dict(selected_expert='sft-1',normalization_key='sft-1',route_count=1,mode='action-only-centroid',
        observation_sha256='fixture',scores=[dict(expert=e,action_score=float(x[i]),score=float(scores[i]),
        observation_sha256='fixture') for i,e in enumerate(EXPERTS)])


class Tests(unittest.TestCase):
    def test_bad_route(self):
        cal=check_calibration(read(DATA/'mw.json'))
        record=dict(selected='sft-1',route=fake_route(cal))
        check_route(record,cal)
        record['route']['scores'][0]['action_score']+=1
        with self.assertRaises(AssertionError):
            check_route(record,cal)

    def test_full_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'unseen'
            for suite in TASKS:
                manifest=root.parent/'bundle'/suite/'manifest.json'
                specs={e:dict(contract=dict(suite=suite,task=t,name=TASKS[suite][t][0]))
                       for t,e in enumerate(EXPERTS)}
                save(manifest,dict(suite=suite,expert_order=list(EXPERTS),specialists=specs))
                sel=read(DATA/f'{suite}.json')
                sel['bundle']=sha(manifest)
                save(root.parent/'eval'/suite/'selection.json',sel)
            source=source_ids('unseen_rollouts.py','model.py','rollouts.py','combine.py','merge_models.py',
                  'evaluate.py','router_action_only/policy.py','router_repair/policy.py','router_repair/scores.py')
            for t,task in enumerate(TEST):
                path=root/'eval'/str(t)
                ctrl=root/'controls'/f'{t}.json'
                rows=[dict(episode=i,seed=start_seed(t,i),physical=f'p{i}',obs=f'x{i}',
                           zero=0,repeat=0,goal=[i],teacher=1) for i in range(N)]
                save(ctrl,dict(source=source_ids('unseen_controls.py'),task=task._asdict(),
                               rows=rows,counts=dict(zero=0)))
                if task.suite=='mw':
                    save(root/'controls'/f'privileged-{t}.json',dict(controls=sha(ctrl),
                         source=sha(Path(__file__).with_name('unseen_teacher.py')),rows=rows,teacher=N))
                sel=selection(root.parent,task.suite)
                route=fake_route(check_calibration(sel))
                protocol=path/'protocol.json'
                save(protocol,dict(task=task._asdict(),n=N,source=source,modes=list(MODES),controls=sha(ctrl),
                                   bundle=sel['bundle'],selector=sha(root.parent/'eval'/task.suite/'selection.json')))
                identity=sha(protocol)
                for i,c in enumerate(read(ctrl)['rows']):
                    for m in MODES:
                        hit=(i==0 and m=='routed') or (i==1 and m=='sft-1')
                        length=1 if hit else task.horizon
                        save(path/f'{m}-{i:02d}.json',dict(task=t,name=task.name,identity=identity,prompt=task.prompt,
                            mode=m,episode=i,seed=c['seed'],physical=c['physical'],obs=c['obs'],success=hit,steps=length,
                            actions=[[0]*4]*length,route=route if m=='routed' else None,selected='sft-1' if m=='routed' else m))
            report(root,True)
            s=read(root/'summary.json')
            self.assertTrue(s['complete'])
            self.assertEqual((s['episodes'],s['paired']),(2100,350))
            mw=s['results'][-1]
            self.assertEqual((mw['routed_only'],mw['sft_only'],mw['routes']['sft-1']),(6,6,300))
            self.assertEqual((mw['paired']['sft-1']['wins'],mw['paired']['sft-1']['losses']),(6,6))
            for f,n in [('paired',350),('routes',10),('comparisons',60),('counts',10)]:
                with (root/f'{f}.csv').open() as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))),n)
            p=root/'eval'/'0'/'sft-0-00.json'
            record=read(p)
            record['obs']='mismatch'
            save(p,record)
            with self.assertRaises(AssertionError):
                report(root,True)


if __name__=='__main__':
    unittest.main()
