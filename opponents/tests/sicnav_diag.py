"""School diagnostic only. Log executed steps in the isolated eval_opp path, excluding CAMPC's dummy solve."""
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_opp as eo

episode, act = eo.eb.episode, eo.SICNav.act
LIMIT = 'Maximum_Iterations_Exceeded'


def gate(start=False):
    load = os.getloadavg()[0]
    free = int(next(s for s in Path('/proc/meminfo').read_text().splitlines()
                    if s.startswith('MemAvailable:')).split()[1]) / 1048576
    if load + int(start) > 10.5 or free < 6 + (4 if start else 0):
        raise RuntimeError(('school resource gate', load, free))


def source(status, debug, accepted):
    if debug.endswith('USING WARMSTART GUESS') or debug == 'Solution worse than warmstart':
        return 'warmstart'
    if debug.endswith('PREV. SOLN. FWDED'):
        return 'previous_forward'
    if debug.endswith('EMER. BRAKE'):
        return 'brake'
    assert accepted and debug == status, (status, debug, accepted)
    return 'last_feasible' if status == LIMIT else 'solution'


def trace(self, state):
    gate()
    a = act(self, state)
    p = self.policy
    m, ss = p.mpc_env, p.solver_summary
    stats = p.opti_dict['opti'].debug.stats()
    status, ok = stats['return_status'], bool(ss['sol_success'][-1])
    step = ss['traj_step'][-1]
    assert self.env.global_time == step * .25 and len(ss['traj_step']) == step + 1
    assert p.time_step == m.time_step == m.casadi_orca.time_step == m.callback_orca.time_step == .25
    assert m.human_max_speed == p.human_max_speed == p.dummy_human.v_pref == self.cap
    assert all(v == self.cap for v in m.casadi_orca.v_max_prefs[:-1])
    row = dict(case=self.case, step=step, status=status, iterations=int(stats['iter_count']),
               ipopt_ok=bool(stats['success']), campc_ok=ok, action=source(status, ss['debug_text'][-1], ok),
               x=state.self_state.px, y=state.self_state.py, theta=self.theta,
               v=p.prev_lvel, omega=p.u_prev[1, 0], vx=a.vx, vy=a.vy, dt=m.time_step, cap=self.cap)
    print(json.dumps(row, allow_nan=False), file=self.trace_file)
    return a


def traced_episode(env, case):
    gate(True)
    assert os.nice(0) == 19 and os.environ['OMP_NUM_THREADS'] == '1'
    assert env.time_step == .25 and env.p_yield == .5
    adapter = env.robot.policy
    adapter.case, adapter.cap = case, env.human_speed[1]
    assert env.human_speed[0] == adapter.cap
    print('case', case, 'pid', os.getpid(), 'cap', adapter.cap, flush=True)
    with (out/'steps.jsonl').open('a', buffering=1) as f:
        adapter.trace_file = f
        if probe:
            ob = env.reset('test', case)
            a = env.robot.act(ob)
            env.step(a)
            return dict(case=case, xy=env.robot.get_position())
        return episode(env, case)


def summary(rows):
    assert rows
    failures = sum(not r['ipopt_ok'] for r in rows)
    limits = sum(r['status'] == LIMIT for r in rows)
    rejected = sum(not r['campc_ok'] for r in rows)
    return dict(steps=len(rows), statuses=Counter(r['status'] for r in rows),
                actions=Counter(r['action'] for r in rows),
                failed_actions=Counter(r['action'] for r in rows if not r['ipopt_ok']),
                ipopt_failure_rate=failures/len(rows), iteration_limit_rate=limits/len(rows),
                campc_failure_rate=rejected/len(rows))


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify(directory, name, cases):
    records = load_rows(directory/(name+'.jsonl'))
    rows = load_rows(directory/'steps.jsonl')
    assert [r['case'] for r in records] == list(cases)
    assert [(r['case'], r['step']) for r in rows] == [
        (r['case'], i) for r in records for i in range(len(r['step_ns']))]
    cap = float(eo.eb.SCENES[name][1])
    assert all(r['cap'] == cap for r in rows)
    assert all(r['v_pref'] == [cap]*20 for r in records)
    return rows


eo.SICNav.act, eo.eb.episode = trace, traced_episode
if __name__ in ('__main__', '__mp_main__'):
    out = Path(sys.argv[1])
    probe = sys.argv[2] == 'probe'

if __name__ == '__main__':
    gate(True)
    with eo.torch.no_grad():
        if probe:
            out.mkdir()
            ec = eo.configparser.RawConfigParser()
            ec.read(eo.ENV_CONFIG)
            ec.set('sim', 'human_speed', '0.5')
            args = eo.SimpleNamespace(opp='sicnav')
            record, = eo.isolated_sicnav(args, ec, [20000])
            row, = load_rows(out/'steps.jsonl')
            assert record['xy'] == (row['x']+.25*row['vx'], row['y']+.25*row['vy'])
            print(record, row)
        else:
            scene, start = sys.argv[2], int(sys.argv[3])
            assert scene in ('y05_v15', 'y05_v05') and start in (20000, 20005)
            eo.main(['sicnav', str(out), '--scenes', scene, '--cases', f'{start}:{start+5}'])
            stats = summary(verify(out, scene, range(start, start+5)))
            (out/'solver.json').write_text(json.dumps(stats, indent=2)+'\n')
            print(stats)
