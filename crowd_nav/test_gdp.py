# self-check for LiDAR occlusion + GDP-SARL: run from crowd_nav/ with PYTHONPATH=.. python test_gdp.py
import configparser
import numpy as np
import torch
from crowd_sim.envs.crowd_sim import CrowdSim
from crowd_sim.envs.utils.robot import Robot
from crowd_sim.envs.utils.state import ObservableState, JointState
from crowd_nav.policy.policy_factory import policy_factory

ec = configparser.RawConfigParser(); ec.read('configs/env.config')
ec.set('robot', 'sensor_range', '3'); ec.set('robot', 'occlusion', 'true')
env = CrowdSim(); env.configure(ec); robot = Robot(ec, 'robot'); env.set_robot(robot)
robot.set(0, 0, 0, 4, 0, 0, np.pi / 2)
a = ObservableState(0, 1, 0, 0, 0.3); b = ObservableState(0, 2, 0, 0.5, 0.3); c = ObservableState(0, 3.4, 0, 0, 0.3)
ob = env.observe([a, b, c])  # a blocks b, c is out of range
assert ob[0] is a and ob[1] is not b and ob[2] is not b and ob[1].py < 0 and ob[1].vy == 0
assert env.observe([ObservableState(1, 1, 0, 0, 0.3), b, c])[1] is b  # a stepped aside: b visible

pc = configparser.RawConfigParser(); pc.read('configs/policy.config'); pc.set('action_space', 'query_env', 'false')
pols = {}
for name in ('sarl', 'gdp_sarl'):
    torch.manual_seed(0); p = policy_factory[name](); p.configure(pc); p.set_device(torch.device('cpu')); p.set_phase('test')
    p.time_step = 0.25; pols[name] = p
s, g = pols['sarl'].model, pols['gdp_sarl'].model
g.load_state_dict(s.state_dict(), strict=False)  # shared trunk; gate stays fresh
x = torch.randn(4, 5, s.mlp1[0].in_features)
with torch.no_grad():
    g.gate.weight.zero_(); g.gate.bias.fill_(50)  # gate=1: pure attention pooling must reproduce SARL exactly
    assert torch.allclose(s(x), g(x), atol=1e-6)
    g.gate.bias.fill_(-50)  # gate=0: pure max pooling, invariant to human order
    assert torch.allclose(g(x), g(x[:, [0, 3, 1, 4, 2]]), atol=1e-5) and not torch.allclose(s(x), g(x))
    y = x.clone(); y[:, :, 11] = 1.0; y[:, 2:, 11] = 6.0  # humans 2..4 are placeholders
    z = y.clone(); z[:, 2:, 6:11] += 3  # moving placeholders must not change the max-pool value
    assert torch.allclose(g(y), g(z), atol=1e-6)
    y[:, :, 11] = 6.0; assert torch.isfinite(g(y)).all()  # nobody seen
robot.set_policy(pols['gdp_sarl'])
act = pols['gdp_sarl'].predict(JointState(robot.get_full_state(), ob))
print('ok', act, pols['gdp_sarl'].model.gate_values.shape)
