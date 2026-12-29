"""Audit matched unseen episodes and compare the routed model with each specialist."""
import argparse
import csv
from pathlib import Path
import numpy as np
from sims import TASKS
from unseen_spec import (EXPERTS, MODES, N, TEST, read, save, selection,
                         sha, source_ids, start_seed)


def check_calibration(sel):
    x=np.asarray(sel['profiles'],dtype=float)
    assert x.shape==(150,5) and np.isfinite(x).all()
    # Independent reconstruction. The frozen selection is never updated.
    mean=x.mean(0)
    scale=x.std(0).clip(1e-8)
    centroids=((x-mean)/scale).reshape(5,30,5).mean(1)
    for k,v in dict(mean=mean,scale=scale,centroids=centroids).items():
        np.testing.assert_allclose(sel['calibration'][k],v,rtol=0,atol=1e-10)
    return mean,scale,centroids


def check_route(record,cal):
    r=record['route']
    assert r['route_count']==1 and r['mode']=='action-only-centroid'
    assert [s['expert'] for s in r['scores']]==list(EXPERTS)
    assert all(s['observation_sha256']==r['observation_sha256'] for s in r['scores'])
    x=np.array([s['action_score'] for s in r['scores']])
    mean,scale,c=cal
    scores=-np.square((x-mean)/scale-c).mean(1)
    assert np.isfinite(scores).all()
    np.testing.assert_allclose(scores,[s['score'] for s in r['scores']],rtol=1e-10,atol=1e-9)
    assert EXPERTS[int(scores.argmax())]==record['selected']==r['normalization_key']==r['selected_expert']


def check_controls(root,t):
    task=TEST[t]
    p=root/'controls'/f'{t}.json'
    c=read(p)
    assert c['source']==source_ids('unseen_controls.py') and c['task']==task._asdict()
    rows=c['rows']
    assert len(rows)==len({r['physical'] for r in rows})==len({r['obs'] for r in rows})==N
    for i,r in enumerate(rows):
        assert (r['episode'],r['seed'])==(i,start_seed(t,i))
        assert 0<=r['zero']<=task.horizon
    assert sum(r['zero']>0 for r in rows)==c['counts']['zero']
    teacher=None
    if task.suite=='mw':
        # Use the verified goal-observable controller only. Raw teacher trials are retained for audit.
        q=read(root/'controls'/f'privileged-{t}.json')
        assert q['source']==sha(Path(__file__).with_name('unseen_teacher.py'))
        assert q['controls']==sha(p) and len(q['rows'])==N
        for a,b in zip(rows,q['rows']):
            assert (a['seed'],a['physical'])==(b['seed'],b['physical'])
            assert 0<=b['teacher']<=task.horizon
        teacher=sum(x['teacher']>0 for x in q['rows'])
        assert teacher==q['teacher']
    else:
        assert len({tuple(r['goal']) for r in rows})==N
        assert all(r['zero']==r['repeat'] for r in rows)
    return rows,teacher


def audit_task(root,t,cal):
    task=TEST[t]
    controls,teacher=check_controls(root,t)
    folder=root/'eval'/str(t)
    path=folder/'protocol.json'
    records={p for p in folder.glob('*.json') if p!=path}
    assert records<={folder/f'{m}-{i:02d}.json' for m in MODES for i in range(N)}
    if not path.exists():
        assert not records
        return [],0,teacher,controls
    manifest=read(path)
    assert manifest['controls']==sha(root/'controls'/f'{t}.json')
    assert manifest['source']==source_ids('unseen_rollouts.py','model.py','rollouts.py','combine.py',
            'merge_models.py','evaluate.py','router_action_only/policy.py','router_repair/policy.py','router_repair/scores.py')
    assert manifest['task']==task._asdict() and manifest['n']==N and manifest['modes']==list(MODES)
    assert manifest['bundle']==sha(root.parent/'bundle'/task.suite/'manifest.json')
    assert manifest['selector']==sha(root.parent/'eval'/task.suite/'selection.json')
    identity=sha(path)
    paired=[]
    for i,c in enumerate(controls):
        group={}
        for m in MODES:
            p=folder/f'{m}-{i:02d}.json'
            if p not in records:
                continue
            r=read(p)
            assert r['identity']==identity and (r['task'],r['episode'],r['mode'])==(t,i,m)
            assert (r['prompt'],r['name'])==(task.prompt,task.name)
            assert (r['physical'],r['seed'])==(c['physical'],c['seed'])
            assert isinstance(r['success'],bool) and 1<=r['steps']<=task.horizon
            assert r['success'] or r['steps']==task.horizon
            a=np.asarray(r['actions'])
            assert a.shape==(r['steps'],4) and np.isfinite(a).all() and np.abs(a).max()<=1
            if m=='routed':
                check_route(r,cal)
            else:
                assert r['route'] is None and r['selected']==m
            group[m]=r
        assert len({r['obs'] for r in group.values()})<=1
        if len(group)==len(MODES):
            route=group['routed']
            hits={m:int(group[m]['success']) for m in MODES}
            paired.append(dict(suite=task.suite,task=task.name,group=task.group,episode=i,seed=c['seed'],
                        physical=c['physical'],observation=route['obs'],cpu_rgb_match=int(route['obs']==c['obs']),
                        zero=int(c['zero']>0),selected=route['selected'],**hits,
                        any_sft=max(hits[e] for e in EXPERTS),selected_sft=hits[route['selected']]))
    return paired,len(records),teacher,controls


def paired_stats(rows,expert):
    # Fixed tasks, resample matched starts within tasks. Intervals are pointwise.
    diff=np.array([r['routed']-r[expert] for r in rows],dtype=int)
    rng=np.random.default_rng(42)
    reps=np.zeros(10000,dtype=int)
    for task in diff.reshape(-1,N):
        reps+=rng.choice(task,size=(10000,N)).sum(1)
    return dict(delta_pp=round(100*diff.mean(),3),wins=int((diff>0).sum()),losses=int((diff<0).sum()),
                ci95_pp=np.quantile(reps*100/len(rows),[.025,.975]).round(3).tolist())


def summarize(label,rows):
    assert rows and len(rows)%N==0
    def totals(rs):
        return {k:sum(r[k] for r in rs) for k in (*MODES,'any_sft','selected_sft')}
    moving=[r for r in rows if not r['zero']]
    return dict(name=label,n=len(rows),counts=totals(rows),excluding_zero=dict(n=len(moving),counts=totals(moving)),
                routed_only=sum(r['routed'] and not r['any_sft'] for r in rows),
                sft_only=sum(r['any_sft'] and not r['routed'] for r in rows),
                routes={e:sum(r['selected']==e for r in rows) for e in EXPERTS},
                paired={e:paired_stats(rows,e) for e in (*EXPERTS,'selected_sft')})


def export(path,rows):
    if rows:
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def report(root,require_complete=False):
    cals={s:check_calibration(selection(root.parent,s)) for s in TASKS}
    results=[audit_task(root,t,cals[task.suite]) for t,task in enumerate(TEST)]
    count=sum(v[1] for v in results)
    all_rows=[r for rs,_,_,_ in results for r in rs]
    complete=count==len(TEST)*len(MODES)*N and len(all_rows)==len(TEST)*N
    if require_complete:
        assert complete,(count,len(all_rows))
    lines=['# Перенос на новые задачи без дообучения','',
           f"Проверено {count} из 2 100 эпизодов. Полных сравнений шести моделей на одном старте — {len(all_rows)} из 350.",
           '','| Задача | Эпизоды из 300 | Полные старты из 50 | Нулевое действие | Сценарный контроллер |',
           '|---|---:|---:|---:|---:|']
    summaries=[]
    for t,(rows,n,teacher,ctrl) in enumerate(results):
        name=TEST[t].name
        lines.append(f"| [{name}](controls/{t}-0.png) | {n} | {len(rows)} | {sum(r['zero']>0 for r in ctrl)} | {teacher if teacher is not None else '—'} |")
        if len(rows)==N:
            summaries.append(summarize(name,rows))
    lines+=['','Сценарный контроллер Meta-World видит координаты цели. На PandaFlip нулевое действие повторено в отдельном мире PyBullet. Модели видят только две камеры, состояние захвата и одну и ту же инструкцию для задачи.','']
    if (root/'status.txt').exists():
        lines+=['[Статусы Slurm](status.txt) · [Номера заданий](jobs) · [Протокол](PROTOCOL.md)','']
    if complete:
        for g in ('near','far','mw'):
            subset=[r for r in all_rows if r['group']==g or r['suite']==g]
            summaries.append(summarize(g,subset))
        assert len(summaries)==10
        export(root/'paired.csv',all_rows)
        export(root/'counts.csv',[dict(group=s['name'],n=s['n'],**s['counts'],routed_only=s['routed_only'],
          sft_only=s['sft_only'],zero=s['n']-s['excluding_zero']['n']) for s in summaries])
        export(root/'routes.csv',[dict(group=s['name'],**s['routes']) for s in summaries])
        export(root/'comparisons.csv',[dict(group=s['name'],expert=e,delta_pp=v['delta_pp'],wins=v['wins'],
          losses=v['losses'],lo95=v['ci95_pp'][0],hi95=v['ci95_pp'][1]) for s in summaries for e,v in s['paired'].items()])
        lines+=['[Все старты](paired.csv) · [Число успехов](counts.csv) · [Парные сравнения](comparisons.csv) · [Выбор ветвей](routes.csv)','']
    lines+=['## Доля успехов на полностью проверенных задачах','',
            'В каждой строке один и тот же набор стартов для шести политик. «Только мердж» означает число стартов, на которых мердж добился успеха, а все пять специалистов потерпели неудачу. Столбец «Любой SFT» показывает долю стартов, на которых справился хотя бы один специалист. Чтобы так выбирать специалиста, пришлось бы знать исходы заранее.','']
    for suite,title in [('mw','Meta-World'),('panda','Panda-Gym')]:
        names={task.name for task in TEST if task.suite==suite}
        if suite=='mw':
            names.update({'near','far','mw'})
        subset=[s for s in summaries if s['name'] in names]
        lines+=['### '+title,'','Порядок SFT 0–4 соответствует задачам '+', '.join(a for a,b in TASKS[suite])+'.','']
        if not subset:
            lines+=['Оценка продолжается.','']
            continue
        lines+=['| Задача | Стартов | Мердж | SFT 0 | SFT 1 | SFT 2 | SFT 3 | SFT 4 | Любой SFT | Только мердж |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for s in subset:
            vals=' | '.join(f"{100*s['counts'][m]/s['n']:.1f}%".replace('.',',') for m in (*MODES,'any_sft'))
            lines.append(f"| {s['name']} | {s['n']} | {vals} | {s['routed_only']} |")
        lines+=['','Число выборов каждой ветви по порядку SFT 0–4','']
        for s in subset:
            lines.append(f"- {s['name']} — "+', '.join(str(s['routes'][e]) for e in EXPERTS))
        lines.append('')
        if suite=='panda':
            z=subset[0]['excluding_zero']
            lines+=[f"Без стартов, решаемых нулевым действием, остаётся {z['n']} стартов. Успехи мерджа и пяти специалистов по порядку — "+', '.join(str(z['counts'][m]) for m in MODES)+'.','']
    lines+=['## Ограничения','',
        'Unseen относится к пяти задачам дообучения в каждой среде. Состав предобучения не проверялся. Все шесть политик получают исходную инструкцию новой задачи. Удержанные задачи не имеют своей ветви, поэтому точность классификации для них не определена. Веса, маски, нормализация и калибровка роутера зафиксированы до этой серии.','',
        'Основная метрика включает все 50 стартов, в том числе успешные при нулевом действии. Разности вычислены как успех мерджа минус успех специалиста. Для интервалов использованы 10 000 парных бутстреп-выборок внутри задач при одном обучении. Интервалы не скорректированы на множественные сравнения. При отсутствии различающихся исходов вырожденный интервал не доказывает равенство моделей.','']
    save(root/'summary.json',dict(complete=complete,episodes=count,paired=len(all_rows),results=summaries))
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('UNSEEN_AUDIT',count,len(all_rows),'complete',complete)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--complete',action='store_true')
    args=p.parse_args()
    report(args.root,args.complete)
