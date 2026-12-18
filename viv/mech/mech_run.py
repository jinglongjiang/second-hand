# Rollouts on test cases 0..N-1 with an optional test-time intervention on the value net's robot-velocity input.
# usage: mech_run.py CODE_ROOT MODEL_DIR POLICY_CFG COND N OUT.npz     COND in native|zero|fwd|rand
# Loads exactly as crowd_nav/test.py does (configs + rl_model.pth from MODEL_DIR); original code untouched.
import sys, os, configparser, pickle
code_root, model_dir, pcfg, cond, N, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
sys.path.insert(0, code_root)
import numpy as np, torch, gym
torch.set_num_threads(1)
from crowd_nav.policy.policy_factory import policy_factory
from crowd_sim.envs.utils.robot import Robot
from crowd_sim.envs.utils.info import ReachGoal, Collision, Timeout

policy = policy_factory['sarl']()
pc = configparser.RawConfigParser(); pc.read(os.path.join(model_dir, pcfg))
ec = configparser.RawConfigParser(); ec.read(os.path.join(model_dir, 'r1dyn-h20.config'))
policy.time_feat = ec.getboolean('tm', 'time_feat', fallback=False)
policy.cpa_feat = ec.getboolean('tm', 'cpa_feat', fallback=False)
policy.configure(pc)
policy.get_model().load_state_dict(torch.load(os.path.join(model_dir, 'rl_model.pth'), map_location='cpu'))
model = policy.get_model(); model.eval()
assert policy.input_dim() == 13 and policy.batch_predict and not policy.query_env and not policy.with_om
viv = getattr(model, 'drop_self_vel', False)
assert cond == 'native' or not viv, 'interventions are only meaningful for the parent model'

rng = np.random.RandomState(12345)  # separate RNG: env/human randomness keeps using the global np.random stream
orig_forward = model.forward
def patched(x):  # x: (actions, humans, 13) rotated rows; cols 4,5 = robot vx, vy in each row's goal frame
    x = x.clone()
    if cond == 'zero':
        x[..., 4:6] = 0
    elif cond == 'fwd':  # pretend every candidate moves straight to goal at v_pref
        x[..., 4] = x[..., 1]; x[..., 5] = 0
    elif cond == 'rand':  # one random velocity (|v|<=v_pref) per decision, shared by all candidates
        r, a = np.sqrt(rng.rand()), rng.rand() * 2 * np.pi
        x[..., 4] = float(r * np.cos(a)); x[..., 5] = float(r * np.sin(a))
    return orig_forward(x)
if cond != 'native':
    model.forward = patched

env = gym.make('CrowdSim-v0'); env.configure(ec)
robot = Robot(ec, 'robot'); robot.set_policy(policy); env.set_robot(robot)
policy.set_phase('test'); policy.set_device(torch.device('cpu')); policy.set_env(env)

eps, dumps = [], []
for i in range(N):
    ob = env.reset('test'); done = False
    pos, act = [(robot.px, robot.py)], []
    t = 0
    while not done:
        if cond == 'native' and i < 100 and t % 4 == 0:  # state dump for the offline same-state value analysis
            s = robot.get_full_state()
            dumps.append((i, t, np.array([s.px, s.py, s.vx, s.vy, s.radius, s.gx, s.gy, s.v_pref, s.theta]),
                          np.array([[h.px, h.py, h.vx, h.vy, h.radius] for h in ob])))
        a = robot.act(ob)
        ob, r, done, info = env.step(a)
        pos.append((robot.px, robot.py)); act.append((a.vx, a.vy)); t += 1
    res = 'S' if isinstance(info, ReachGoal) else 'C' if isinstance(info, Collision) else 'T' if isinstance(info, Timeout) else '?'
    eps.append(dict(res=res, time=env.global_time, pos=np.array(pos), act=np.array(act), goal=(robot.gx, robot.gy)))
pickle.dump(dict(eps=eps, dumps=dumps, cond=cond, model_dir=model_dir), open(out, 'wb'))
n = len(eps); print(out, 'S %.3f C %.3f T %.3f' % tuple(sum(e['res'] == k for e in eps) / n for k in 'SCT'))
