import configparser
import math
from pathlib import Path
import numpy as np
import torch
from crowd_sim.envs.crowd_sim import CrowdSim
from crowd_sim.envs.utils.robot import Robot
from crowd_sim.envs.utils.action import ActionXY
from crowd_sim.envs.utils.state import JointState
from crowd_sim.envs.utils.info import Collision, Danger, ReachGoal, Timeout
from crowd_nav.policy.policy_factory import policy_factory

root = Path(__file__).parent
pc = configparser.RawConfigParser(); pc.read(root / 'crowd_nav/configs/policy.config')
ec = configparser.RawConfigParser(); ec.read(root / 'crowd_nav/configs/env_p1.config')
env = CrowdSim(); env.configure(ec)
robot = Robot(ec, 'robot'); env.set_robot(robot)
policy = policy_factory['sarl'](); policy.configure(pc); policy.set_device(torch.device('cpu')); policy.set_phase('test'); policy.set_env(env)
robot.set_policy(policy)
env.reset('val', test_case=7)
assert len(env.humans) == 5
assert all(0.1 <= h.radius <= 0.3 and 0.5 <= h.v_pref <= 1.8 and h.gait in (0.45, 0.65, 0.8) for h in env.humans)
h = env.humans[0]; env.humans = [h]; env.human_times = [0]
h.act = lambda ob: ActionXY(h.vx, h.vy)
h.radius = 0.2; h.gait = 0.8
robot.radius = 0.3

def setup(gap, human_speed=0):
    robot.set(0, 0, 0, 4, 0, 0, 0)
    h.set(0.5 + gap, 0, 5, 0, human_speed, 0, 0)
    env.global_time = 0

def run(gap, action=ActionXY(0, 0), speed=0):
    setup(gap, speed)
    predicted = env.onestep_lookahead(action)
    actual = env.step(action)
    assert np.isclose(predicted[1], actual[1]) and predicted[2] == actual[2] and type(predicted[3]) is type(actual[3])
    return actual

assert isinstance(run(-0.01)[3], Collision)
r = run(0.1); assert isinstance(r[3], Danger) and np.isclose(r[1], -0.025 * env.time_step)
assert np.isclose(env.p1_reward(0.2, [(0.2, h)], np.array([0., 0.]))[0], (0.2 * math.exp(0.2 - 0.8 - 0.2) - 0.3) * env.time_step)
r = run(0.21); assert np.isclose(r[1], (0.2 * math.exp(0.21 - 0.8 - 0.2) - 0.3) * env.time_step)
assert env.p1_warning_reward == r[1]
setup(1.0); env.onestep_lookahead(ActionXY(0, 0))
assert env.p1_warning_reward == r[1]
r = run(1.0); assert env.p1_warning_reward is None
r = run(1.0, ActionXY(0, 1)); assert np.isclose(r[1], 0.0025)
# Eq.(10) sector: a human walking away (robot behind) gives no warning; one walking toward the robot does.
r = run(0.5, speed=1); assert env.p1_warning_reward is None and np.isclose(r[1], 0)
r = run(1.0, speed=-1); assert np.isclose(r[1], (0.2 * math.exp(0.75 - 1.6 - 0.2) - 0.3) * env.time_step)
# Collision uses current velocity on both paths; observation uses the human action.
for mode in ('p1_wz', 'p1_r1'):
    env.reward_mode = mode
    setup(0.3); calls = []
    h.act = lambda ob: calls.append(1) or ActionXY(-1.8, 0)
    predicted = env.onestep_lookahead(ActionXY(0, 0))
    assert len(calls) == 1 and np.isclose(predicted[0][0].px, 0.35) and not predicted[2]
    actual = env.step(ActionXY(0, 0))
    assert len(calls) == 2 and np.isclose(h.px, 0.35) and not actual[2]
    setup(0.3, human_speed=-1.8); h.act = lambda ob: ActionXY(0, 0)
    predicted = env.onestep_lookahead(ActionXY(0, 0))
    actual = env.step(ActionXY(0, 0))
    assert np.isclose(predicted[0][0].px, 0.8) and isinstance(predicted[3], Collision)
    assert np.isclose(h.px, 0.8) and isinstance(actual[3], Collision)
env.reward_mode = 'p1_wz'
h.act = lambda ob: ActionXY(h.vx, h.vy)
setup(3); robot.gy = 0.4
assert isinstance(env.step(ActionXY(0, 1))[3], ReachGoal)
# Multiple warning zones select the most negative reward regardless of ordering.
setup(0.3); h2 = type('Neighbor', (), dict(px=-0.8, py=0.0, vx=1.0, vy=0.0, gait=0.8, radius=0.2))()
a = env.p1_reward(0.3, [(0.3, h), (0.3, h2)], np.array([0., 0.]))[0]
b = env.p1_reward(0.3, [(0.3, h2), (0.3, h)], np.array([0., 0.]))[0]
assert np.isclose(a, b) and np.isclose(a, (0.2 * math.exp(0.3 - 1.6 - 0.2) - 0.3) * env.time_step)
# A real SARL action evaluates the configured environment reward.
setup(0.3)
calls = []
original = env.onestep_lookahead
def observe(action):
    result = original(action); calls.append(result[1]); return result
env.onestep_lookahead = observe
policy.time_step = env.time_step
policy.predict(JointState(robot.get_full_state(), [h.get_observable_state()]))
assert len(calls) == len(policy.action_space) and any(reward < -0.1 * env.time_step for reward in calls)
assert env.global_time == 0
policy.query_env = False
try:
    policy.predict(JointState(robot.get_full_state(), [h.get_observable_state()]))
    raise AssertionError('query_env=false was not rejected')
except ValueError as exc:
    assert 'query_env=true' in str(exc)
base = configparser.RawConfigParser(); base.read(root / 'crowd_nav/configs/env_p1_r1.config')
env.configure(base); setup(0.1)
assert np.isclose(env.onestep_lookahead(ActionXY(0, 0))[1], -0.05 * env.time_step)
assert env.success_reward == 1 and env.collision_penalty == -0.25
# Legacy square samples opposite-side goals and checks separations.
base.set('sim', 'train_val_sim', 'square_crossing'); base.set('sim', 'test_sim', 'square_crossing')
for mode in ('p1_r1', 'p1_wz'):
    for count in (5, 10):
        base.set('reward', 'mode', mode); base.set('sim', 'human_num', str(count)); env.configure(base)
        for seed in range(20):
            env.reset('val', test_case=seed)
            assert len(env.humans) == count
            for i, person in enumerate(env.humans):
                for other in [robot] + env.humans[:i]:
                    separation = person.radius + other.radius + env.discomfort_dist
                    assert np.hypot(person.px - other.px, person.py - other.py) >= separation
                    assert np.hypot(person.gx - other.gx, person.gy - other.gy) >= separation
# Legacy times out when a step starts at time_limit - 1.
env.humans = []; env.human_times = []; robot.set(0, 0, 0, 4, 0, 0, 0); env.global_time = 0
for step in range(97):
    predicted = env.onestep_lookahead(ActionXY(0, 0))
    actual = env.step(ActionXY(0, 0))
    assert predicted[2] == actual[2] == (step == 96)
    assert type(predicted[3]) is type(actual[3])
assert isinstance(actual[3], Timeout) and env.global_time == 24.25
print('PASS: P1 rewards, shared action path, legacy square and timeout')

# P1 sizes are diameters; the two reward arms must reset to the same scenes.
expected_groups = {0.45: (0.1, 0.15), 0.65: (0.155, 0.2), 0.8: (0.205, 0.3)}
scenes = []
for mode in ('p1_r1', 'p1_wz'):
    ec.set('reward', 'mode', mode)
    env.configure(ec)
    arm = []
    observed_groups = set()
    for case in range(20):
        env.reset('val', test_case=case)
        arm.append([(str(h.get_full_state()), h.gait) for h in env.humans])
        for h in env.humans:
            lo, hi = expected_groups[h.gait]
            assert lo <= h.radius <= hi and 0.5 <= h.v_pref <= 1.8
            assert h.time_step == h.policy.time_step == 0.25
            assert h.visible and h.sensor == 'coordinates' and h.kinematics == 'holonomic'
            observed_groups.add(h.gait)
    assert observed_groups == set(expected_groups)
    scenes.append(arm)
assert scenes[0] == scenes[1]
print('PASS: P1 age-group radius/gait mapping and 20 paired reward-arm resets')
