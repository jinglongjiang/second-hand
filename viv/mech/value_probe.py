# Same-state value analysis: every model scores the same pooled states (states.pkl from pool_states.py).
# usage: value_probe.py CODE_ROOT MODEL_DIR POLICY_CFG STATES.pkl OUT.npz
import sys, os, configparser, pickle
code_root, model_dir, pcfg, spath, out = sys.argv[1:6]
sys.path.insert(0, code_root)
import numpy as np, torch
torch.set_num_threads(1)
from crowd_nav.policy.policy_factory import policy_factory
from crowd_sim.envs.utils.state import FullState, ObservableState, JointState
from crowd_sim.envs.utils.action import ActionXY

policy = policy_factory['sarl']()
pc = configparser.RawConfigParser(); pc.read(os.path.join(model_dir, pcfg))
policy.configure(pc)
policy.get_model().load_state_dict(torch.load(os.path.join(model_dir, 'rl_model.pth'), map_location='cpu'))
model = policy.get_model(); model.eval(); policy.set_device(torch.device('cpu')); policy.set_phase('test')
S = pickle.load(open(spath, 'rb'))
policy.time_step = 0.25  # r1dyn-h20.config [env] time_step (Robot.set_policy sets it in rollouts)
policy.build_action_space(1.0)
A = policy.action_space; acts = np.array([(a.vx, a.vy) for a in A])

def V(x):
    with torch.no_grad():
        return policy.scalar_value(model(x)).numpy()

rec = {k: [] for k in ['progress', 'q', 'q_zero', 'v_cur', 'v_cur_zero', 'grad', 'dmin', 'v_spread', 'v_dvel']}
for rob, hum in zip(S['rob'], S['hum']):
    st = JointState(FullState(*rob), [ObservableState(*h) for h in hum])
    nh = [policy.propagate(h, ActionXY(h.vx, h.vy)) for h in st.human_states]
    rows, rew, prog = [], [], []
    d0 = np.hypot(rob[5] - rob[0], rob[6] - rob[1])
    for a in A:
        ns = policy.propagate(st.self_state, a)
        rew.append(policy.compute_reward(ns, nh, st, a))
        rows += [ns + h for h in nh]
        prog.append(d0 - np.hypot(ns.gx - ns.px, ns.gy - ns.py))
    x = policy.encode(torch.Tensor(rows)).view(len(A), len(nh), -1)
    disc = pow(policy.gamma, policy.time_step * rob[7])
    v = V(x); xz = x.clone(); xz[..., 4:6] = 0; vz = V(xz)
    rew = np.array(rew)
    rec['q'].append(rew + disc * v); rec['q_zero'].append(rew + disc * vz); rec['progress'].append(np.array(prog))
    rec['v_spread'].append(v.std()); rec['v_dvel'].append(np.abs(v - vz).mean())
    # current state s: value and gradient wrt robot-velocity columns (rotated cols 4,5)
    xc = policy.encode(torch.Tensor([st.self_state + h for h in st.human_states])).unsqueeze(0).requires_grad_(True)
    vc = policy.scalar_value(model(xc)); vc.sum().backward()
    g = xc.grad[0, :, 4:6].sum(0).numpy()  # same velocity appears in every row -> total derivative is the row sum
    rec['grad'].append(g); rec['v_cur'].append(vc.item())
    xcz = xc.detach().clone(); xcz[..., 4:6] = 0; rec['v_cur_zero'].append(V(xcz)[0])
    rec['dmin'].append(min(np.hypot(h[0] - rob[0], h[1] - rob[1]) - h[4] - rob[4] for h in hum))
np.savez(out, acts=acts, src=S['src'], taken=S['taken'], **{k: np.array(v) for k, v in rec.items()})
# self-check: on states from this model's own native rollout, argmax Q must equal the action the policy took
own = np.array([s.rstrip('/') == model_dir.rstrip('/') for s in S['src']])
if own.any():
    q = np.array(rec['q'])[own]; tk = S['taken'][own]
    match = np.mean(np.all(np.abs(acts[q.argmax(1)] - tk) < 1e-6, 1))
    print(out, 'own states', own.sum(), 'argmax==taken %.4f' % match)
else:
    print(out, 'no own states')
