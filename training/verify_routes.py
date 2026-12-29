"""Recompute the published routing decisions from logged features without a GPU."""
import json
import sys
from pathlib import Path
import numpy as np
from router_action_only.policy import route_scores
from router_repair.scores import fit_calibration
from unseen_report import check_calibration, check_route

HERE = Path(__file__).resolve().parent


def reference(suite):
    record = json.loads((HERE / 'reference' / f'{suite}.json').read_text())
    ids = [[t, int(i)] for t in range(5)
           for i in np.random.default_rng(20261210 + t).choice(50, 30, replace=False)]
    assert record['fit'] == ids
    cal = fit_calibration(record['profiles'], [t for t, i in ids])
    for key, values in cal.items():
        np.testing.assert_allclose(values, record['calibration'][key], rtol=0, atol=1e-10)
    return cal, check_calibration(record)


def verify(path):
    import pyarrow.parquet as pq
    refs = {s: reference(s) for s in ('mw', 'panda')}
    for split, expected in [('eval', 500), ('unseen', 350)]:
        table = pq.read_table(path / split / 'episodes.parquet',
                              columns=['suite','task','seed','selected','route_json'],
                              filters=[('mode', '=', 'routed')])
        starts = set()
        for row in table.to_pylist():
            route = json.loads(row['route_json'])
            cal, independent = refs[row['suite']]
            streams = [[r['action_score'], r['visual_score']] for r in route['scores']]
            scores = route_scores(streams, cal)
            np.testing.assert_allclose(scores, [r['score'] for r in route['scores']], atol=1e-9, rtol=1e-10)
            assert f'sft-{int(scores.argmax())}' == row['selected']
            check_route(dict(route=route, selected=row['selected']), independent)
            starts.add((row['suite'], row['task'], row['seed']))
        assert table.num_rows == len(starts) == expected
        print(split, expected, 'routes verified')


if __name__ == '__main__':
    verify(Path(sys.argv[1]))
