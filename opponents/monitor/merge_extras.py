"""Merge 4090 prefix rows (extras/from4090) + laptop resumed rows (extras/<arm>) -> extras/merged/<arm>/.
Run on the laptop in q1fill/ with the same env vars as the slices. Usage: merge_extras.py check|write
Per (arm,seed,scene): rows = 4090 prefix + laptop rows must be exactly cases 20000..20499, each
(case,yields,v_pref) equal to profiles. summary.json uses the same fields/summarize as evaluate.run."""
import json, sys
import extras as X
e, r = X.e, X.r
batch = X.batch
mode = sys.argv[1]
plan = batch.prepare(); e.OUT = X.out
rd = lambda f: list(map(json.loads, f.read_text().splitlines())) if f.exists() else []
bad, complete = [], []
for job in ('ab1', 'ab2'):
    for m, seed in plan[job]:
        name = f'{m}-s{seed}'; data = {}
        for sc in X.scenes:
            refs = e.refs('l2b', seed, sc)[0]
            rows = rd(X.out/'from4090'/name/(sc+'.jsonl')) + rd(X.out/name/(sc+'.jsonl'))
            ok = [x['case'] for x in rows] == [x['case'] for x in refs] and all(
                x['yields'] == y['yields'] and x['v_pref'] == y['v_pref'] for x, y in zip(rows, refs))
            if ok: data[sc] = rows
            else: bad.append((name, sc, len(rows)))
        if len(data) == len(X.scenes): complete.append(name)
        if mode == 'write' and len(data) == len(X.scenes):
            d = X.out/'merged'/name; d.mkdir(parents=True)
            w = e.sources('l2b', seed)[1]/'rl_model.pth'
            summ = dict(arm=m, policy=m, cases=[e.CASES.start, e.CASES.stop], device='cpu', threads=2,
                        weights_sha256=e.sha(w), scenes={})
            for sc, rows in data.items():
                with (d/(sc+'.jsonl')).open('x') as f:
                    for x in rows: print(json.dumps(x, allow_nan=False), file=f)
                summ['scenes'][sc] = e.H.eb.summarize(rows, e.CASES)
            with (d/'summary.json').open('x') as f: json.dump(summ, f, indent=2, allow_nan=False)
print('complete arms', complete); print('incomplete cells (arm,scene,rows)', bad)
