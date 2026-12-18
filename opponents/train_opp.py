"""Train MP-RGL / SG-D3QN with their own unmodified train.py main() (IL/RL loop, trainer, explorer, memory, val-based
best_val.pth) on our CrowdSim: the TT base env.config (sha 9fccdf60: 20 humans, circle_crossing, p_yield 0.5, human
speed U(0.5,1.5), goal reassignment; train/val case seeds as for TT). Patched in from outside, nothing in src/ edited:
  gym.make -> OppEnv (our CrowdSim; reward recomputed with the opponent's own formula and constants on our transition,
              info mapped to the opponent's info classes; human generation/dynamics untouched)
  Robot    -> OppRobot (their Robot API; state synced from our env robot; action handed to our env as our ActionXY;
              act under torch.no_grad, as their test.py/our eval)
  tensorboardX.SummaryWriter -> no-op (not installed; output.log keeps the same numbers)
  MP-RGL graph_model.relu -> relu(x).clone() (in-place skip add vs newer autograd; same values and gradients)
  MP-RGL --gpu: Tensor.__array__ copies to host first (their numpy calls on cuda tensors break the official GPU path)
Config: their icra_benchmark config copied with overrides appended (SG-D3QN: holonomic; --smoke: tiny run).
usage: train_opp.py OPP OUT_DIR [--gpu] [--seed 42] [--smoke RL_EPISODES]   (OPP = mprgl | sgd3qn)"""
import argparse
import configparser
import sys
import types
from pathlib import Path

import numpy as np
import torch
from numpy.linalg import norm

import eval_opp as eo  # sets sys.path (B2/v2 code-snap first, then src/rgl, src/sg)
from crowd_sim.envs.crowd_sim import segment_origin_dists
from crowd_sim.envs.utils.action import ActionXY

CFG = {'mprgl': 'src/rgl/rgl_nav/configs/icra_benchmark/mp_separate_dp.py',
       'sgd3qn': 'src/sg/sg_nav/configs/icra_benchmark/ts_separate.py'}


class _NoWriter:
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, name):
        return lambda *a, **k: None


class OppEnv:
    """Our CrowdSim seen through the opponent's env interface."""

    def __init__(self, opp, info, smoke):
        ec = configparser.RawConfigParser()
        ec.read(eo.ENV_CONFIG)  # eval_opp asserted its sha at import
        self.env = eo.eb.CrowdSim()
        self.env.configure(ec)
        if smoke:
            self.env.case_size['val'] = self.env.case_size['test'] = smoke  # val/test only select and report: tiny here
        self.opp, self.info = opp, info
        self.action_space = types.SimpleNamespace(shape=(2,), high=np.ones(2), low=-np.ones(2))  # SG train.py reads it (td3 only)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def configure(self, config):  # their EnvConfig: ignored, ours is fixed
        self.their_reward = config.reward

    def set_robot(self, robot):
        self.robot = robot
        self.env.set_robot(robot.inner)

    def reset(self, phase='test', test_case=None):
        return self.env.reset(phase, test_case)

    def step(self, action):
        e, r = self.env, self.env.robot
        # same per-human closest distance as our step() (human velocity before the step, robot action over one dt)
        rel = np.array([(h.px - r.px, h.py - r.py) for h in e.humans])
        vel = np.array([(h.vx - action.vx, h.vy - action.vy) for h in e.humans])
        end = rel + vel * e.time_step
        dist = segment_origin_dists(rel[:, 0], rel[:, 1], end[:, 0], end[:, 1]) - \
            np.array([h.radius for h in e.humans]) - r.radius
        goal = np.array(r.get_goal_position())
        progress = norm(np.array(r.get_position()) - goal) - norm(np.array(r.compute_position(action, e.time_step)) - goal)
        ob, _, done, info = e.step(action)
        kind, I, R = type(info).__name__, self.info, self.their_reward
        dmin = dist.min()
        if kind in ('Timeout', 'Collision', 'ReachGoal'):
            new = getattr(I, kind)()
        elif dmin < R.discomfort_dist:
            new = I.Discomfort(dmin)
            new.num = int((dist < R.discomfort_dist).sum())
        else:
            new = I.Nothing()
        if self.opp == 'mprgl':  # rgl_sim crowd_sim.step
            reward = {'Timeout': 0, 'Collision': R.collision_penalty, 'ReachGoal': R.success_reward}.get(
                kind, (dmin - R.discomfort_dist) * R.discomfort_penalty_factor * e.time_step if dmin < R.discomfort_dist else 0)
        else:  # sg_sim crowd_sim.step: terminal + goal_factor * progress + factor * sum of (d - discomfort_dist) inside it
            terminal = {'Collision': R.collision_penalty, 'ReachGoal': R.success_reward}.get(kind, 0)
            safety = float((dist[dist < R.discomfort_dist] - R.discomfort_dist).sum())
            reward = terminal + R.goal_factor * progress + R.discomfort_penalty_factor * safety
        return ob, reward, done, new


def make_robot_class(opp):
    if opp == 'mprgl':
        from rgl_sim.envs.utils.robot import Robot
        import rgl_sim.envs.utils.state as st
    else:
        from sg_sim.envs.utils.robot import Robot
        import sg_sim.envs.utils.state as st

    class OppRobot(Robot):
        def __init__(self, config, section):
            super().__init__(config, section)
            ec = configparser.RawConfigParser()
            ec.read(eo.ENV_CONFIG)
            self.inner = eo.eb.Robot(ec, 'robot')
            self.visible = self.inner.visible
            self.radius, self.v_pref = self.inner.radius, self.inner.v_pref

        def set_policy(self, policy):
            self.inner.time_step = self.time_step
            super().set_policy(policy)
            self.inner.set_policy(policy)  # our env reads robot.kinematics, policy.multiagent_training / time_step

        def _sync(self, ob):
            i = self.inner
            self.set(i.px, i.py, i.gx, i.gy, i.vx, i.vy, i.theta, i.radius, i.v_pref)
            return [st.ObservableState(h.px, h.py, h.vx, h.vy, h.radius) for h in ob]

        def act(self, ob):
            with torch.no_grad():  # acting is inference only; MP-RGL action_clip calls np.array on grad tensors (newer torch refuses)
                out = super().act(self._sync(ob))
            if not hasattr(out, 'vx'):  # SG-D3QN: (action, index); ActionXY itself is a namedtuple
                return ActionXY(out[0].vx, out[0].vy), out[1]
            return ActionXY(out.vx, out.vy)

        def get_state(self, ob):
            return super().get_state(self._sync(ob))

    return OppRobot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('opp', choices=CFG)
    ap.add_argument('out')
    ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--smoke', type=int, default=0, help='speed test: IL 10 ep / 1 epoch, val N ep, RL N episodes')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True)  # their main() would rmtree an existing dir: refuse instead
    cfg = (eo.HERE / CFG[a.opp]).read_text()
    # their classes call super(PolicyConfig, self) by global name, so wrap instead of subclassing
    wrap = lambda name, lines: ['_%s = %s' % (name, name), 'def %s(debug=False):' % name, '    global %s' % name,
                                '    f, %s = %s, _%s' % (name, name, name), '    try:', '        c = _%s(debug)' % name,
                                '    finally:', '        %s = f' % name] + ['    ' + l for l in lines] + ['    return c']
    over = ['', '# ---- q1nav overrides (train_opp.py) ----']
    if a.opp == 'sgd3qn':
        over += wrap('PolicyConfig', ["c.action_space.kinematics = 'holonomic'  # q1nav robot is holonomic"])
    if a.smoke:
        over += wrap('TrainConfig', ['c.imitation_learning.il_episodes = 10', 'c.imitation_learning.il_epochs = 1',
                                     f'c.train.train_episodes = {a.smoke}', f'c.train.evaluation_interval = {a.smoke}',
                                     f'c.train.checkpoint_interval = {a.smoke}'])
    cfg_file = out.parent / (out.name + '.config.py')
    cfg_file.write_text(cfg + '\n'.join(over) + '\n')

    sys.modules['tensorboardX'] = types.SimpleNamespace(SummaryWriter=_NoWriter)
    if a.opp == 'mprgl':
        import rgl_sim.envs.utils.info as info
        import rgl_nav.train as T
        import rgl_nav.policy.graph_model as gm
        # RGL.forward does `next_H += H` on a relu output; torch >= 1.x saves relu's output for backward and refuses
        # (old torch saved the input). A clone keeps the same values and gradients.
        gm.relu = lambda x: torch.relu(x).clone()
        if a.gpu:  # MP-RGL calls numpy on lists of cuda tensors (action_clip, argmax): official GPU path breaks; host copy, same values
            arr = torch.Tensor.__array__
            torch.Tensor.__array__ = lambda self, *k: arr(self.detach().cpu(), *k)
    else:
        import sg_sim.envs.utils.info as info
        import sg_nav.train as T
    T.gym = types.SimpleNamespace(make=lambda name: OppEnv(a.opp, info, a.smoke))
    T.Robot = make_robot_class(a.opp)
    T.git = types.SimpleNamespace(Repo=lambda **k: types.SimpleNamespace(
        head=types.SimpleNamespace(object=types.SimpleNamespace(hexsha=(eo.HERE / CFG[a.opp]).parents[3].joinpath('COMMIT').read_text().strip()))))
    # their __main__ block (argparse defaults) as a Namespace; SG main() also reads the module-global sys_args
    args = argparse.Namespace(policy=None, config=str(cfg_file), output_dir=str(out), overwrite=True, weights=None,
                              resume=False, gpu=a.gpu, debug=False, test_after_every_eval=False, randomseed=a.seed,
                              human_num=20, safe_weight=1.0, goal_weight=0.2, re_collision=-0.25, re_arrival=0.25)
    T.sys_args = args
    T.main(args)

if __name__ == '__main__':
    main()
