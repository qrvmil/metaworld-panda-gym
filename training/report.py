"""Recompute the control rates and, once complete, paired policy comparisons."""
import csv,json,hashlib,sys
from pathlib import Path
import numpy as np
from sims import TASKS,HORIZONS
from router_repair.scores import fit_calibration,candidate_scores

MODES=('sft','oracle','routed')
SUITES={'mw':'Meta-World','panda':'Panda-Gym'}


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def reference(root,suite,t):
    control=read(root/'controls'/suite/f'{t}.json')
    if suite=='panda':
        fresh=read(root/'fresh'/suite/f'{t}.json')
        assert all(r['teacher']==r['replay'] for r in fresh['rows'])
        assert [(r['seed'],r['physical']) for r in fresh['rows']]==[(r['seed'],r['physical']) for r in control['rows']]
        control=fresh
    data=root/'data'/suite/str(t)/'manifest.json'
    md=read(data) if data.exists() else None
    assert (control['name'],control['prompt'])==TASKS[suite][t]
    rows=control['rows']
    assert [r['seed'] for r in rows]==list(range(100000+t*1000,100050+t*1000))
    assert len({r['physical'] for r in rows})==50
    for mode in ('teacher','zero'):
        assert all(0<=r[mode]<=HORIZONS[suite][t] for r in rows)
        assert sum(r[mode]>0 for r in rows)==control['counts'][mode]
    if md:
        assert len(md['starts'])==len(md['lengths'])==len(set(md['starts']))==50
        accepted=[s for s,result in md['attempts'] if result=='accepted']
        assert len(accepted)==50 and max(accepted)<100000 and min(md['lengths'])>=8
        assert set(md['starts']).isdisjoint(r['physical'] for r in rows)
        assert md['sim_sha']==control['sim_sha']
        assert (md['name'],md['prompt'])==TASKS[suite][t]
    return control,md


def paired(a,b):
    # Stratified bootstrap of paired starts. Tasks are fixed, not resampled.
    d=np.array(a,dtype=int)-np.array(b,dtype=int)
    rng=np.random.default_rng(42)
    reps=np.zeros(10000)
    for task in d.reshape(5,50):
        reps+=rng.choice(task,size=(10000,50),replace=True).sum(1)
    return dict(delta_pp=round(100*d.mean(),2),wins=int((d>0).sum()),losses=int((d<0).sum()),
                ci95_pp=np.round(np.quantile(reps*100/d.size,[.025,.975]),2).tolist())


def evaluate(root,suite):
    folder=root/'eval'/suite
    sel=read(folder/'selection.json')
    bundle=root/'bundle'/suite/'manifest.json'
    assert sel['bundle']==sha(bundle)
    assert sel['expert_order']==[f'sft-{i}' for i in range(5)]
    assert len(sel['fit'])==len(set(map(tuple,sel['fit'])))==150
    labels=np.array([t for t,i in sel['fit'] if 0<=i<50])
    assert np.array_equal(np.bincount(labels),[30]*5)
    cal=fit_calibration(sel['profiles'],labels)
    for k in cal:
        assert np.allclose(cal[k],sel['calibration'][k],rtol=0,atol=1e-10)
    results,flat,identities=[],[],set()
    matrix=np.zeros((5,5),dtype=int)
    for t in range(5):
        ctl,md=reference(root,suite,t)
        assert md
        assert sha(root/'data'/suite/str(t)/'manifest.json')==read(bundle)['specialists'][f'sft-{t}']['contract']['data']
        for i in range(50):
            rows={v:read(folder/f'{t}-{i:02d}-{v}.json') for v in MODES}
            assert len({(r['physical'],r['obs'],r['seed']) for r in rows.values()})==1
            r=rows['routed']
            assert r['physical'] not in md['starts'] and r['seed']==ctl['rows'][i]['seed']
            assert r['physical']==ctl['rows'][i]['physical']
            for v,row in rows.items():
                assert (row['suite'],row['task'],row['episode'],row['mode'])==(suite,t,i,v)
                assert (row['name'],row['prompt'])==TASKS[suite][t] and row['bundle']==sel['bundle']
                assert isinstance(row['success'],bool) and 1<=row['steps']<=md['horizon']
                assert row['success'] or row['steps']==md['horizon']
                actions=np.asarray(row['actions'])
                assert actions.shape==(row['steps'],md['dim']) and np.isfinite(actions).all() and np.abs(actions).max()<=1
                identities.add(row['identity'])
            assert rows['sft']['selected']==rows['oracle']['selected']==t
            route=r['route']
            assert route['route_count']==1 and [v['expert'] for v in route['scores']]==sel['expert_order']
            profile=[v['action_score'] for v in route['scores']]
            idx=int(candidate_scores([profile],'centroid',cal)[0].argmax())
            assert r['selected']==idx and route['normalization_key']==route['selected_expert']==f'sft-{idx}'
            matrix[t,idx]+=1
            flat.append(dict(task=t,episode=i,seed=r['seed'],selected=idx,correct=int(idx==t),
                             start=r['physical'],zero=int(ctl['rows'][i]['zero']>0),**{v:int(rows[v]['success']) for v in MODES}))
        assert len({r['start'] for r in flat if r['task']==t})==50
        results.append(dict(task=md['name'],**{v:sum(r[v] for r in flat if r['task']==t) for v in (*MODES,'correct')}))
    assert len(identities)==1 and len(flat)==250
    with (root/f'{suite}-paired.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=flat[0]);writer.writeheader();writer.writerows(flat)
    def comparison(a,b):
        return paired([r[a] for r in flat],[r[b] for r in flat])
    moving=[r for r in flat if not r['zero']]
    return dict(suite=suite,per_task=results,
                excluding_zero_successes={'n':len(moving),**{v:sum(r[v] for r in moving) for v in MODES}},
                counts={v:sum(r[v] for r in flat) for v in (*MODES,'correct')},
                routing=matrix.tolist(),oracle_minus_sft=comparison('oracle','sft'),
                routed_minus_oracle=comparison('routed','oracle'),routed_minus_sft=comparison('routed','sft'),
                correct_route_different_outcomes=sum(r['correct'] and r['routed']!=r['oracle'] for r in flat))


def report(root,suites):
    lines=['# Перенос MergeVLA на две среды','',
           'Для каждой среды обучаем пять специалистов с общей инициализацией. Внутри каждой пятёрки используем TIES Sum без обрезки, TALL с λ = 0,6 и выбор ближайшего центроида по пяти признакам action-потока. Каждый вариант получает одинаковые 50 стартов на задачу.','']
    for suite in suites:
        lines.extend([f'## {SUITES[suite]}','',
                      '| Задача | Собрано демо / попыток | Шагов в демо | Сценарный эксперт / 50 | Нулевое действие / 50 |',
                      '|---|---:|---:|---:|---:|'])
        total=np.zeros(2,dtype=int)
        for t in range(5):
            control,md=reference(root,suite,t)
            n=control['counts']
            total+=[n['teacher'],n['zero']]
            demos=f"50 / {len(md['attempts'])}" if md else 'идёт сбор'
            steps=sum(md['lengths']) if md else '—'
            name=control['name']
            if (root/'data'/suite/str(t)/'start.png').exists():
                name=f'[{name}](data/{suite}/{t}/start.png)'
            lines.append(f"| {name} | {demos} | {steps} | {n['teacher']} | {n['zero']} |")
        lines+=['',f'На 250 стартах сценарный эксперт выполнил задачу {total[0]} раз, нулевое действие дало {total[1]} успехов. Эти контроли используют отдельные от обучения старты. Сценарный эксперт имеет доступ к состоянию объектов.','']
        if len(list((root/'eval'/suite).glob('?-??-*.json')))<750:
            lines+=['Для оценки VLA требуются 750 проверенных эпизодов. Итоговый показатель успеха пока не рассчитан.','']
            continue
        r=evaluate(root,suite)
        (root/f'{suite}-summary.json').write_text(json.dumps(r,indent=2))
        lines+=['| Задача | Специалист | Мердж с верной ветвью | Мердж с роутером | Верная ветвь |',
                '|---|---:|---:|---:|---:|']
        for d in r['per_task']+[dict(task='Всего из 250',**r['counts'])]:
            lines.append(f"| {d['task']} | {d['sft']} | {d['oracle']} | {d['routed']} | {d['correct']} |")
        lines.append('')
        z=r['excluding_zero_successes']
        lines+= [f"Если исключить старты, на которых сработало нулевое действие, остаётся {z['n']} эпизодов на вариант. Специалисты добились {z['sft']} успехов, принудительный выбор ветви дал {z['oracle']}, автоматический — {z['routed']}. Основная оценка включает все старты.",'']
        for k,title in [('oracle_minus_sft','Вклад мерджа при заданной ветви'),('routed_minus_oracle','Вклад автоматического выбора'),('routed_minus_sft','Суммарное изменение относительно специалистов')]:
            p=r[k]
            lines.append(f"- {title} составляет {p['delta_pp']:+.1f} п.п. Парный 95% интервал от {p['ci95_pp'][0]:+.1f} до {p['ci95_pp'][1]:+.1f} п.п. Выиграно {p['wins']} стартов, потеряно {p['losses']}.")
        lines+=['',f"При верно выбранной ветви исход отличался от принудительного выбора в {r['correct_route_different_outcomes']} эпизодах.",'']
    lines+=['## Как читать результаты','',
            'Успех засчитывается при первом штатном сигнале успеха среды в пределах горизонта. Стартовые конфигурации для оценки выбираются без фильтра по успешности. Сценарные и нулевые действия служат контролями. Для сбора данных сохраняются первые 50 успешно воспроизведённых демонстраций длиной от восьми шагов на задачу.','',
            'Горизонт в Meta-World равен 150 шагам. В Panda-Gym он составляет 50 шагов, для Stack — 100. Для каждого тестового эпизода Panda-Gym заново создаётся мир PyBullet. Для всех 250 стартов проверено воспроизведение действий сценарного эксперта до того же шага успеха или до лимита. Цели Panda-Gym выделены оранжевым, вторая камера следует за захватом. Метрика Stack проверяет допуск среды по положениям кубиков. Она не требует устойчивой башни после отпускания.','',
            'В каждой ветви одна инициализация. Интервалы отражают разброс по стартам при фиксированных пяти задачах и весах. Это проверка переноса метода с повторным обучением, без переноса обученных навыков LIBERO.']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    root=Path(sys.argv[1])
    suites=sys.argv[2:] or list(SUITES)
    result=report(root,suites)
    out=root/('REPORT.md' if len(suites)>1 else suites[0]+'-report.md')
    out.write_text(result)
    print(result)
