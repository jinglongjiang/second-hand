"""Opponents (MP-RGL, SG-D3QN, SICNav-np) on the q1nav protocol: B2/v2 code-snap CrowdSim, the same env.config
(sha 9fccdf60, 20 humans, mixed yielding), SCENES / TEST cases / episode / summarize from eval_broadnet (byte-identical
to broadnet/seeds/eval_broadnet.py), same jsonl records. Each opponent sits behind a small adapter: our JointState ->
its own state classes, its action -> our ActionXY (env robot stays holonomic so collided_human works).
usage: eval_opp.py OPP OUT_DIR [--weights W] [--cases A:B] [--scenes s1,s2] [--init-seed N]
  OPP = mprgl | sgd3qn | sicnav.  mprgl / sgd3qn without --weights run random-init networks (pipeline smoke only)."""
import argparse
import configparser
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
B2 = HERE.parent / 'arch' / 'B2' / 'v2'
sys.path[:0] = [str(B2 / 'code-snap'), str(B2)] + [str(HERE / 'src' / d) for d in ('rgl', 'sg', 'sicnav')]
import eval_broadnet as eb  # noqa: E402
from crowd_sim.envs.utils.action import ActionXY  # noqa: E402

ENV_CONFIG = B2 / 'arms' / 'sgel2b' / 'A1cv' / 'env.config'
ENV_SHA = '9fccdf60169515d731cf588960e91a07a00bf05eab9d6b7332f6dcfd99c6c968'
CPU = torch.device('cpu')


def load_config_module(path):
    spec = importlib.util.spec_from_file_location('config', path)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    return config


class Adapter:
    """Own NumPy RNG stream: CrowdSim draws from the global np.random during step() (human goal reassignment), and
    MP-RGL / SG-D3QN draw np.random.random() in every predict, so without the swap the opponent would change the
    humans of a case. Swap env state out / policy state in around act(), then back; the policy stream keeps advancing."""
    kinematics = 'holonomic'  # what our env executes; the opponent's own model may differ (SICNav: unicycle)
    multiagent_training = True
    time_step = None

    def __init__(self, rng_seed):
        self.rng = np.random.RandomState(rng_seed).get_state()

    def predict(self, state):
        env_rng = np.random.get_state()
        np.random.set_state(self.rng)
        try:
            return self.act(state)
        finally:
            self.rng = np.random.get_state()
            np.random.set_state(env_rng)


class GraphRL(Adapter):
    """MP-RGL (model_predictive_rl, configs/icra_benchmark/mp_separate_dp.py) or SG-D3QN (tree_search_rl, ts_separate.py)."""

    def __init__(self, opp, weights, init_seed, time_step):
        super().__init__(init_seed)
        if opp == 'mprgl':
            from rgl_nav.policy.policy_factory import policy_factory
            import rgl_sim.envs.utils.state as st
            config = load_config_module(HERE / 'src/rgl/rgl_nav/configs/icra_benchmark/mp_separate_dp.py')
        else:
            from sg_nav.policy.policy_factory import policy_factory
            from sg_nav.policy.reward_estimate import Reward_Estimator
            import sg_sim.envs.utils.state as st
            config = load_config_module(HERE / 'src/sg/sg_nav/configs/icra_benchmark/ts_separate.py')
        self.st = st
        pc = config.PolicyConfig()
        pc.action_space.kinematics = 'holonomic'  # SG-D3QN default is unicycle; q1nav robot is holonomic (README)
        torch.manual_seed(init_seed)
        policy = policy_factory[pc.name]()
        if opp == 'mprgl':
            policy.configure(pc)
        else:
            policy.reward_estimator = Reward_Estimator()  # as in SG-D3QN test.py
            policy.reward_estimator.configure(config.EnvConfig())
            policy.configure(pc, CPU)
        policy.set_time_step(time_step)
        if weights:
            policy.load_state_dict(torch.load(weights, map_location='cpu'))
        policy.set_epsilon(config.TrainConfig().train.epsilon_end)  # as test.py
        policy.set_phase('test')
        policy.set_device(CPU)
        self.policy, self.tuple_out = policy, opp == 'sgd3qn'

    def act(self, state):
        r, st = state.self_state, self.st
        js = st.JointState(st.FullState(r.px, r.py, r.vx, r.vy, r.radius, r.gx, r.gy, r.v_pref, r.theta),
                           [st.ObservableState(h.px, h.py, h.vx, h.vy, h.radius) for h in state.human_states])
        action = self.policy.predict(js)
        if self.tuple_out:
            action = action[0]  # tree_search_rl returns (action, index)
        return ActionXY(action.vx, action.vy)


class SICNav(Adapter):
    """SICNav-np (campc, sicnav/configs/policy.config unchanged). Unicycle: heading tracked here exactly as crowd_sim_plus
    steps it (theta += r, v along the new heading), executed in our env as the equivalent world-frame ActionXY.
    human_vmax: the scene's public human speed cap (protocol parameter, no per-human truth); sets the internal human
    model's max / preferred speed (the official np config assumes 0.5)."""

    def __init__(self, env, human_vmax, rng_seed=0):
        super().__init__(rng_seed)
        from sicnav.policy.policy_factory import policy_factory
        pc, ec = configparser.RawConfigParser(), configparser.RawConfigParser()
        pc.read(HERE / 'src/sicnav/sicnav/configs/policy.config')
        ec.read(HERE / 'src/sicnav/sicnav/configs/env.config')  # only its [humans] section is used (dummy ORCA human)
        pc.set('mpc_env', 'human_v_max_assumption', str(human_vmax))
        ec.set('humans', 'v_pref', str(human_vmax))
        self.policy = policy_factory['campc']()
        self.policy.configure(pc)
        self.policy.set_phase('test')
        self.policy.set_device(CPU)
        self.env = env

        class Shim:  # the env attributes campc reads
            config, sim_env = ec, 'circle_crossing'
            time_step, time_limit = env.time_step, env.time_limit
            global_time = property(lambda _: env.global_time)

            def set_human_observability(self, privileged):
                assert not privileged

        self.policy.set_env(Shim())
        from crowd_sim_plus.envs.utils.state_plus import FullState
        self.FullState = FullState

    def act(self, state):
        r = state.self_state
        if self.env.global_time == 0.0:
            self.theta = r.theta
        s = self.FullState(r.px, r.py, r.vx, r.vy, r.radius, r.gx, r.gy, r.v_pref, self.theta)
        action = self.policy.predict(SimpleNamespace(self_state=s, human_states=state.human_states, static_obs=[]))
        self.theta = (self.theta + action.r + np.pi) % (2 * np.pi) - np.pi
        return ActionXY(action.v * np.cos(self.theta), action.v * np.sin(self.theta))


def scene_records(args, ec, cases):
    env = eb.CrowdSim()
    env.configure(ec)
    robot = eb.Robot(ec, 'robot')
    if args.opp == 'sicnav':
        robot.set_policy(SICNav(env, max(map(float, ec.get('sim', 'human_speed').split(',')))))
    else:
        robot.set_policy(GraphRL(args.opp, args.weights, args.init_seed, env.time_step))
    env.set_robot(robot)
    for case in cases:
        yield eb.episode(env, case)


@torch.no_grad()
def sicnav_case(args, ec, case):
    torch.set_num_threads(2)
    return next(scene_records(args, ec, [case]))


def isolated_sicnav(args, ec, cases):
    import gc
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    # CAMPC rebuilds the solver at t=0. Reap all native solver memory before starting another case.
    for case in cases:
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn')) as pool:
            record = pool.submit(sicnav_case, args, ec, case).result()
        del pool
        gc.collect()  # Release cyclic references to executor resources between cases.
        yield record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('opp', choices=('mprgl', 'sgd3qn', 'sicnav'))
    ap.add_argument('out', type=Path)
    ap.add_argument('--weights', type=Path)
    ap.add_argument('--cases', default='%d:%d' % (eb.TEST.start, eb.TEST.stop))
    ap.add_argument('--scenes', default=','.join(eb.SCENES))
    ap.add_argument('--init-seed', type=int, default=0)
    args = ap.parse_args(argv)
    if args.opp == 'sicnav' and args.weights:
        ap.error('sicnav has no weights')
    assert hashlib.sha256(ENV_CONFIG.read_bytes()).hexdigest() == ENV_SHA
    cases = range(*map(int, args.cases.split(':')))
    torch.set_num_threads(2)
    args.out.mkdir()
    summary = dict(opp=args.opp, cases=[cases.start, cases.stop], env_config_sha256=ENV_SHA,
                   weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest() if args.weights else None,
                   random_init=args.opp != 'sicnav' and not args.weights, scenes={})
    ec = configparser.RawConfigParser()
    ec.read(ENV_CONFIG)
    for name in args.scenes.split(','):
        prob, speed = eb.SCENES[name]
        ec.set('sim', 'p_yield', prob)
        ec.set('sim', 'human_speed', speed)
        records = isolated_sicnav if args.opp == 'sicnav' else scene_records
        raw = args.out / (name + '.jsonl')
        with raw.open('x', buffering=1) as f:
            for record in records(args, ec, cases):
                f.write(json.dumps(record, allow_nan=False) + '\n')
        with raw.open() as f:
            summary['scenes'][name] = row = eb.summarize([json.loads(line) for line in f], cases)
        print(name, row, flush=True)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')


if __name__ == '__main__':
    with torch.no_grad():
        main()
