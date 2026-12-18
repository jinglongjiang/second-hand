"""RNG isolation check: with the adapter swap, a case's humans evolve exactly as when the same robot actions are replayed
by an RNG-free policy (humans react to the robot, so 'same as TT' only holds for the same robot actions). Control: the
un-swapped opponent (adapter.act called directly) must diverge somewhere, else the check is blind.
usage: python tests/test_rng.py [mprgl sgd3qn ...]  (random-init nets, y05_v15, cases 20000-20003)"""
import configparser
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_opp as eo  # noqa: E402


class Replay(eo.Adapter):
    def __init__(self, actions):
        self.actions = iter(actions)

    def predict(self, state):
        return next(self.actions)


class Unswapped:  # opponent without the RNG swap: draws from the env's global stream
    kinematics, multiagent_training, time_step = 'holonomic', True, None

    def __init__(self, adapter):
        self.predict = adapter.act


def run(env, policy, case):
    env.robot.set_policy(policy)
    done, actions, humans = False, [], []
    ob = env.reset('test', case)
    while not done:
        a = env.robot.act(ob)
        ob, _, done, info = env.step(a)
        actions.append(a)
        humans.append([(h.px, h.py, h.vx, h.vy, h.gx, h.gy) for h in env.humans])
    return actions, np.array(humans), type(info).__name__


def main(opps):
    torch.set_num_threads(1)
    ec = configparser.RawConfigParser()
    ec.read(eo.ENV_CONFIG)
    prob, speed = eo.eb.SCENES['y05_v15']
    ec.set('sim', 'p_yield', prob)
    ec.set('sim', 'human_speed', speed)
    env = eo.eb.CrowdSim()
    env.configure(ec)
    env.set_robot(eo.eb.Robot(ec, 'robot'))
    for opp in opps:
        diverged = 0
        for case in range(20000, 20004):
            adapter = eo.GraphRL(opp, None, 0, env.time_step)
            acts, hum, end = run(env, adapter, case)
            _, hum_r, end_r = run(env, Replay(acts), case)
            assert end == end_r and np.array_equal(hum, hum_r), (opp, case, 'swapped run differs from replay')
            acts_u, hum_u, _ = run(env, Unswapped(eo.GraphRL(opp, None, 0, env.time_step)), case)
            _, hum_ur, _ = run(env, Replay(acts_u), case)
            d = hum_u.shape != hum_ur.shape or not np.array_equal(hum_u, hum_ur)
            diverged += d
            print(opp, case, end, 'steps', len(acts), 'swapped==replay OK', 'unswapped diverges' if d else 'unswapped same')
        # direct check (trajectory control can be blind when episodes end before any human goal reassignment)
        adapter = eo.GraphRL(opp, None, 0, env.time_step)
        ob = env.reset('test', 20000)
        from crowd_sim.envs.utils.state import JointState
        state = JointState(env.robot.get_full_state(), ob)
        g0, p0 = np.random.get_state(), adapter.rng
        adapter.predict(state)
        same = lambda a, b: all(np.array_equal(x, y) for x, y in zip(a, b))
        assert same(np.random.get_state(), g0), (opp, 'predict changed the global RNG')
        assert not same(adapter.rng, p0), (opp, 'policy RNG did not advance')
        adapter.act(state)
        assert not same(np.random.get_state(), g0), (opp, 'bare act draws no RNG: direct control blind')
        print(opp, 'direct: global RNG untouched by predict, policy stream advances, bare act draws; trajectory control',
              'diverged on %d/4 cases' % diverged)
    print('ALL OK')


if __name__ == '__main__':
    with torch.no_grad():
        main(sys.argv[1:] or ['mprgl', 'sgd3qn'])
