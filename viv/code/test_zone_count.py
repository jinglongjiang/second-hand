"""Run with python -B test_zone_count.py; no training or saved weights required."""
import configparser
import io
import logging
from pathlib import Path
from types import SimpleNamespace

from crowd_nav.utils.explorer import Explorer, in_static_zone
from crowd_sim.envs.crowd_sim import CrowdSim
from crowd_sim.envs.policy.orca import ORCA
from crowd_sim.envs.utils.robot import Robot


root = Path(__file__).parent
config = configparser.RawConfigParser()
config.read(str(root / 'pc2-h20.config'))
human = SimpleNamespace(px=0., py=0., vx=1., vy=0., radius=.2, gait=.65)
robot = SimpleNamespace(px=1., py=0., radius=.3)
scene = SimpleNamespace(config=config, robot=robot, humans=[human, human])
assert in_static_zone(scene) is True
robot.px = -1.
assert not in_static_zone(scene)
human.vx = 0.
robot.px = -.9
assert in_static_zone(scene)
robot.px = -1.
assert not in_static_zone(scene)
del human.gait
robot.px = .5
before = vars(human).copy()
assert in_static_zone(scene) and vars(human) == before
scene.humans = []
assert not in_static_zone(scene)


def rollout(mode, phase, enabled):
    ec = configparser.RawConfigParser()
    ec.read(str(root / 'pc2-h20.config'))
    if mode == 'p1_pwz':
        pwz = configparser.RawConfigParser()
        pwz.read(str(root / 'pwz.config'))
        for key, value in pwz.items('p1'):
            if key.startswith('pwz_'):
                ec.set('p1', key, value)
    ec.set('reward', 'mode', mode)
    # Keep legacy placement at its default crowd size; PC2's trained 20-human path has a separate regression.
    ec.set('sim', 'human_num', '5')
    ec.set('env', 'val_size', '3')
    ec.set('env', 'test_size', '3')
    env = CrowdSim()
    env.configure(ec)
    robot = Robot(ec, 'robot')
    policy = ORCA()
    policy.multiagent_training = True
    robot.set_policy(policy)
    env.set_robot(robot)
    trace = []
    original = env.step

    def record(action, update=True):
        result = original(action, update)
        if update:
            trace.append((tuple(action), result[1], result[2], type(result[3]),
                          str(robot.get_full_state()), tuple(str(h.get_full_state()) for h in env.humans)))
        return result

    env.step = record
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logger = logging.getLogger()
    logger.addHandler(handler)
    try:
        Explorer(env, robot, 'cpu', gamma=.9).run_k_episodes(3, phase, zone_count=enabled)
    finally:
        logger.removeHandler(handler)
        env.close()
    return trace, stream.getvalue().splitlines()


logging.getLogger().setLevel(logging.INFO)
for mode in ('legacy', 'p1_r1', 'p1_wz', 'p1_pwz', 'p1_c', 'p1_pbrs'):
    for phase in ('val', 'test'):
        off_trace, off_log = rollout(mode, phase, False)
        on_trace, on_log = rollout(mode, phase, True)
        assert off_trace == on_trace
        assert [line for line in on_log if ' zone steps: ' not in line] == off_log
        assert len([line for line in on_log if ' zone steps: ' in line]) == 1
        assert 'has success rate:' in on_log[0] and ' zone steps: ' in on_log[1]
        print('PASS:', mode, phase, '3 episodes; unchanged actions, states, rewards and existing log lines')
