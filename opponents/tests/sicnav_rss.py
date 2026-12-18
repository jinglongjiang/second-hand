"""School only. Run before and after in separate interpreters, same empty output root.
Use --dry for a wiring check (stationary robot, no MPC solve)."""
import gc
import json
import os
import sys
import time
import weakref
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_opp as eo

root, phase = Path(sys.argv[1]), sys.argv[2]
dry = '--dry' in sys.argv
assert phase in ('before', 'after')
scene = 'y05_v15'
old = []
episode, act = eo.eb.episode, eo.SICNav.act


def memory():
    return {line.split(':')[0]: int(line.split()[1]) for line in Path('/proc/self/status').read_text().splitlines()
            if line.startswith(('VmRSS:', 'VmHWM:'))}


def gate(start=False):
    load = os.getloadavg()[0]
    free = int(next(l for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')).split()[1])
    if load + int(start) > 10.5 or free < (6 + (6.3 if start else 0)) * 1048576:
        raise RuntimeError(('resource gate', load, free))
    return [load, free]


def measured_act(self, state):
    gate()
    if dry:
        return eo.ActionXY(0, 0)
    action = act(self, state)
    if self.env.global_time == 0:
        print('after first act', os.getpid(), memory(), flush=True)
        old.append(weakref.ref(self.policy.opti_dict['opti']))
    return action


def measured_episode(env, case):
    assert os.nice(0) == 19 and not eo.torch.is_grad_enabled()
    print('begin', case, os.getpid(), memory(), gate(), flush=True)
    record = episode(env, case)
    record['_diag'] = dict(pid=os.getpid(), previous_opti_alive=sum(ref() is not None for ref in old[:-1]),
                           **memory())
    return record


eo.eb.episode, eo.SICNav.act = measured_episode, measured_act


def measured_records(args, ec, cases):
    run = eo.scene_records if phase == 'before' else isolated
    rows = iter(run(args, ec, cases))
    with (root / (phase + '.rss.jsonl')).open('x', buffering=1) as log:
        for case in cases:
            resources = gate(True)
            t = time.monotonic()
            row = next(rows)
            diag = row.pop('_diag')
            diag.update(case=case, seconds=time.monotonic()-t, idle_kib=memory()['VmRSS'], resources=resources)
            print(json.dumps(diag), file=log)
            assert row['case'] == case
            yield row
    assert next(rows, None) is None


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


if __name__ == '__main__':
    isolated = eo.isolated_sicnav
    eo.isolated_sicnav = measured_records
    argv = ['sicnav', str(root/phase), '--cases', '20000:20003', '--scenes', scene]
    with eo.torch.no_grad():
        eo.main(argv)
    rss = read_rows(root/(phase+'.rss.jsonl'))
    assert len(rss) == 3 and len({r['pid'] for r in rss}) == (1 if phase == 'before' else 3)
    if phase == 'before':
        gc.collect()
        print('after final gc', memory(), 'live Opti wrappers', [r() is not None for r in old])
    else:
        before, after = [read_rows(root/k/(scene+'.jsonl')) for k in ('before','after')]
        def signature(row):
            return {**row, 'step_ns': len(row['step_ns'])}
        assert list(map(signature,before)) == list(map(signature,after))
        base = read_rows(root/'before.rss.jsonl')
        for label, values in [('baseline end', [r['VmRSS'] for r in base]), ('worker end', [r['VmRSS'] for r in rss]),
                              ('worker peak', [r['VmHWM'] for r in rss]), ('after exit', [r['idle_kib'] for r in rss])]:
            print(label, 'KiB', values, 'deltas', [b-a for a,b in zip(values,values[1:])])
        print('outcomes, hits, steps and human attributes match', 'dry', dry, 'seconds', [r['seconds'] for r in rss])
