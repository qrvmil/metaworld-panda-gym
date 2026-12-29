"""Small regression fixtures. Never write into a real campaign."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from report import evaluate,paired,reference,sha,MODES
from sims import TASKS,encode,decode
from train_input import frame_indices,normalize
from router_repair.scores import fit_calibration
from router_action_only.policy import route_scores


def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj))


class TestProtocol(unittest.TestCase):
    def test_isolated_controls(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            name,prompt=TASKS['panda'][0]
            rows=[dict(seed=100000+i,physical=str(i),teacher=10,zero=0) for i in range(50)]
            control=dict(name=name,prompt=prompt,rows=rows,counts=dict(teacher=50,zero=0))
            save(root/'controls/panda/0.json',control)
            path=root/'fresh/panda/0.json'
            rows[0]['teacher']=0
            for r in rows:
                r['replay']=r['teacher']
            control['counts']['teacher']=49
            save(path,control)
            self.assertEqual(reference(root,'panda',0)[0]['counts']['teacher'],49)
            rows[0]['replay']=1
            save(path,control)
            with self.assertRaises(AssertionError):
                reference(root,'panda',0)

    def test_paired(self):
        a,b=np.zeros(250),np.zeros(250)
        a[:3]=1
        b[4]=1
        result=paired(a,b)
        self.assertEqual((result['wins'],result['losses'],result['delta_pp']),(3,1,.8))

    def test_action_and_windows(self):
        for d in (3,4):
            a=np.linspace(-1,1,d,dtype=np.float32)
            np.testing.assert_array_equal(decode(encode(a),d),a)
        self.assertEqual(frame_indices({'lengths':[8,9]},'train'),[('0',0),('1',0),('1',1)])
        norm=normalize(np.array([2.,0.,-.5]),dict(q01=[1,0,-.5],q99=[3,0,-.5],mask=[True,True,False],
                       min=[1,0,-.5],max=[3,0,-.5]))
        np.testing.assert_array_equal(norm,[0,0,-.5])

    def test_evaluation_contract(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            order=[f'sft-{i}' for i in range(5)]
            specs={}
            for t,(name,prompt) in enumerate(TASKS['mw']):
                md=root/'data'/'mw'/str(t)/'manifest.json'
                save(md,dict(name=name,prompt=prompt,sim_sha='test',dim=4,horizon=150,
                     starts=[f'train-{i}' for i in range(50)],attempts=[[i,'accepted'] for i in range(50)],lengths=[8]*50))
                specs[order[t]]=dict(contract=dict(data=sha(md)))
                save(root/'controls'/'mw'/f'{t}.json',dict(name=name,prompt=prompt,sim_sha='test',
                     counts=dict(teacher=50,zero=0),rows=[dict(seed=100000+t*1000+i,physical=str(i),
                     teacher=2,zero=0) for i in range(50)]))
            manifest=root/'bundle'/'mw'/'manifest.json'
            save(manifest,dict(specialists=specs))
            bundle=sha(manifest)
            fit=[[t,i] for t in range(5) for i in range(30)]
            labels=np.array([t for t,i in fit])
            x=np.eye(5)[labels]
            cal=fit_calibration(x,labels)
            folder=root/'eval'/'mw'
            save(folder/'selection.json',dict(bundle=bundle,expert_order=order,fit=fit,profiles=x.tolist(),calibration=cal))
            for t,(name,prompt) in enumerate(TASKS['mw']):
                for i in range(50):
                    for mode in MODES:
                        predicted=(t+1)%5 if mode=='routed' and i==0 else t
                        profile=np.eye(5)[predicted]
                        streams=np.stack((profile,-100*profile),axis=1)
                        self.assertEqual(route_scores(streams,cal).argmax(),predicted)
                        route=dict(route_count=1,scores=[dict(expert=e,action_score=v) for e,v in zip(order,profile)],
                                   normalization_key=order[predicted],selected_expert=order[predicted])
                        save(folder/f'{t}-{i:02d}-{mode}.json',dict(suite='mw',task=t,episode=i,mode=mode,name=name,
                             prompt=prompt,seed=100000+t*1000+i,physical=str(i),obs=str(i),bundle=bundle,success=True,
                             steps=1,actions=[[0]*4],identity='fixture',selected=predicted,route=route))
            self.assertEqual(evaluate(root,'mw')['counts']['correct'],245)
            p=folder/'1-03-routed.json'
            data=json.loads(p.read_text())
            data['physical']='different'
            save(p,data)
            with self.assertRaises(AssertionError):
                evaluate(root,'mw')


if __name__=='__main__':
    unittest.main()
