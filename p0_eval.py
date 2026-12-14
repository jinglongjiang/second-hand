"""q1nav P0 test runner: the test.py path (same policy/env setup, same per-case seeds) on a case range, with
explicit weights/configs, optional env overrides, and one JSON line per episode with failure features.
Run from this directory: python p0_eval.py --weights W --policy_config P --env_config E --cases 0:100 --out X.jsonl"""
import argparse
import configparser
import json
import logging
import numpy as np
import torch
from crowd_nav.policy.policy_factory import policy_factory
from crowd_sim.envs.crowd_sim import CrowdSim
from crowd_sim.envs.utils.robot import Robot
from crowd_sim.envs.utils.info import ReachGoal, Collision, Timeout, Danger
from crowd_sim.envs.utils.utils import segment_origin_dists


def collided_human(env, r_pre, h_pre, action):
    # same test as env.step(): segment distance on pre-step positions, human pre-step velocity minus robot action
    rel = np.array([(hx - r_pre[0], hy - r_pre[1], hvx - action.vx, hvy - action.vy) for hx, hy, hvx, hvy, _ in h_pre])
    d = segment_origin_dists(rel[:, 0], rel[:, 1], rel[:, 0] + rel[:, 2] * env.time_step,
                             rel[:, 1] + rel[:, 3] * env.time_step) - np.array([h[4] for h in h_pre]) - env.robot.radius
    neg = np.flatnonzero(d < 0)
    return int(neg[0]) if neg.size else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', default='sarl')
    ap.add_argument('--weights', required=True)
    ap.add_argument('--policy_config', required=True)
    ap.add_argument('--env_config', required=True)
    ap.add_argument('--cases', required=True, help='a:b, test cases a..b-1')
    ap.add_argument('--p_yield', default=None)
    ap.add_argument('--human_speed', default=None)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s, %(levelname)s: %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    device = torch.device('cpu')

    policy = policy_factory[args.policy]()
    policy_config = configparser.RawConfigParser()
    policy_config.read(args.policy_config)
    env_config = configparser.RawConfigParser()
    env_config.read(args.env_config)
    policy.time_feat = env_config.getboolean('tm', 'time_feat', fallback=False)
    policy.cpa_feat = env_config.getboolean('tm', 'cpa_feat', fallback=False)
    policy.configure(policy_config)
    policy.get_model().load_state_dict(torch.load(args.weights, map_location='cpu'))
    if args.p_yield is not None:
        env_config.set('sim', 'p_yield', args.p_yield)
    if args.human_speed is not None:
        env_config.set('sim', 'human_speed', args.human_speed)
    env = CrowdSim()  # what gym.make('CrowdSim-v0') returns under gym 0.15 (no wrapper); avoids newer gym wrappers
    env.configure(env_config)
    robot = Robot(env_config, 'robot')
    robot.set_policy(policy)
    env.set_robot(robot)
    policy.set_phase('test')
    policy.set_device(device)
    policy.set_env(env)
    a, b = map(int, args.cases.split(':'))
    gamma = 0.9
    with open(args.out, 'w') as f:
        for case in range(a, b):
            ob = env.reset('test', case)
            done, t, rewards, path, danger, min_sep = False, 0, [], 0.0, 0, float('inf')
            gx, gy = robot.gx, robot.gy
            traj = []  # per step: robot x,y,vx,vy and every human x,y,vx,vy
            while not done:
                action = robot.act(ob)
                r_pre = (robot.px, robot.py)
                h_pre = [(h.px, h.py, h.vx, h.vy, h.radius) for h in env.humans]
                traj.append([robot.px, robot.py, action.vx, action.vy] + [v for h in h_pre for v in h[:4]])
                ob, reward, done, info = env.step(action)
                rewards.append(reward)
                path += float(np.hypot(robot.px - r_pre[0], robot.py - r_pre[1]))
                if isinstance(info, Danger):
                    danger += 1
                    min_sep = min(min_sep, info.min_dist)
            if isinstance(info, ReachGoal):
                outcome = 'success'
            elif isinstance(info, Collision):
                outcome = 'collision'
            elif isinstance(info, Timeout):
                outcome = 'timeout'
            else:
                raise ValueError('Invalid end signal from environment')
            rec = dict(case=case, outcome=outcome, time=env.global_time, path=path, danger=danger,
                       min_sep=None if min_sep == float('inf') else min_sep,
                       ret=sum(pow(gamma, k * robot.time_step * robot.v_pref) * r for k, r in enumerate(rewards)),
                       goal=[gx, gy], yields=[bool(getattr(h, 'yields', robot.visible)) for h in env.humans],
                       v_pref=[h.v_pref for h in env.humans], radius=[h.radius for h in env.humans])
            if outcome == 'collision':
                rec['hit'] = collided_human(env, r_pre, h_pre, action)
            if outcome != 'success':
                rec['traj'] = np.round(np.array(traj), 3).tolist()
            else:  # successes keep only the robot track (for motion statistics)
                rec['traj_robot'] = np.round(np.array(traj)[:, :4], 3).tolist()
            f.write(json.dumps(rec) + '\n')
            f.flush()
    logging.info('done cases %d:%d -> %s', a, b, args.out)


if __name__ == '__main__':
    main()
