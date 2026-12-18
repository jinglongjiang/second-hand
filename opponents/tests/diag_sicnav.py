"""SICNav per-step trace on y05_v15 cases (default 20000 20001): robot pose / speed / action, MPC solver status, nearest
human (distance, speed, yields). Diagnoses the smoke collisions; nothing here is used by eval_opp.py.
usage: python tests/diag_sicnav.py OUT.jsonl [case ...]"""
import configparser
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_opp as eo  # noqa: E402


def main(out, cases):
    logging.basicConfig(level=logging.INFO, format='%(message)s', stream=sys.stderr)
    torch.set_num_threads(1)
    ec = configparser.RawConfigParser()
    ec.read(eo.ENV_CONFIG)
    prob, speed = eo.eb.SCENES['y05_v15']
    ec.set('sim', 'p_yield', prob)
    ec.set('sim', 'human_speed', speed)
    env = eo.eb.CrowdSim()
    env.configure(ec)
    robot = eo.eb.Robot(ec, 'robot')
    env.set_robot(robot)
    adapter = eo.SICNav(env, max(map(float, speed.split(','))))
    disc = {}
    orig = type(adapter.policy).bring_fwd

    def bring_fwd(self, joint_state, obs, x_prev, u_prev, for_guess=True):  # same quantities campc tests (robot >1e-2, humans >buffer)
        m = self.mpc_env
        idx = np.array([[m.nx_r + m.np_g + j, m.nx_r + m.np_g + j + 1] for j in np.arange(m.num_hums) * m.nx_hum]).reshape(-1)
        disc.update(rob=np.abs(x_prev[:3, 1] - obs[:3, 0]).tolist(), hum=float(np.abs(x_prev[idx, 1] - obs[idx, 0]).max()))
        return orig(self, joint_state, obs, x_prev, u_prev, for_guess)
    type(adapter.policy).bring_fwd = bring_fwd
    robot.set_policy(adapter)
    with open(out, 'x') as f:
        for case in cases:
            ob = env.reset('test', case)
            done, step = False, 0
            while not done:
                a = robot.act(ob)
                p = adapter.policy
                ss = p.solver_summary
                hum = [(np.hypot(h.px - robot.px, h.py - robot.py) - h.radius - robot.radius, i) for i, h in enumerate(env.humans)]
                d, i = min(hum)
                h = env.humans[i]
                rec = dict(case=case, step=step, t=env.global_time, rx=robot.px, ry=robot.py, theta=adapter.theta,
                           v=float(np.hypot(a.vx, a.vy)), mpc_v=p.prev_lvel, gx=robot.gx, gy=robot.gy,
                           sol_success=ss['sol_success'][-1] if ss['sol_success'] else None,
                           debug=str(ss['debug_text'][-1]) if ss['debug_text'] else None,
                           near=i, near_gap=d, near_speed=float(np.hypot(h.vx, h.vy)), near_yields=bool(h.yields),
                           near_rel=(h.px - robot.px, h.py - robot.py))
                ob, _, done, info = env.step(a)
                rec['info'] = type(info).__name__
                rec['disc_rob_xytheta'], rec['disc_hum_max'] = disc.pop('rob', None), disc.pop('hum', None)
                f.write(json.dumps(rec) + '\n')
                f.flush()
                step += 1


if __name__ == '__main__':
    with torch.no_grad():
        main(sys.argv[1], [int(c) for c in sys.argv[2:]] or [20000, 20001])
