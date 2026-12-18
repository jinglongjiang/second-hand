"""q1nav: learned robot-conditioned human reaction model + K-step pruned tree search + VIV terminal value.

Design: /path/to/work/q1nav/method/DESIGN.md. Hooks into the unmodified train.py / explorer.py:
- get_model() is a wrapper Net; Trainer trains Net.value only (Net.forward), its state_dict also saves the reaction model.
- every stored state row carries one extra column: the planned target value V^K_tgt(s) (0 for IL states). The
  explorer's target copy of Net (made by update_target_model -> deepcopy) returns that column, so the explorer's
  TD target r + g * target_model(s') becomes r + g * V^K_tgt(s') without touching explorer.py.
- that same deepcopy syncs the policy's own target value net and, the first time, fits the reaction model on the IL demos.
"""
import copy
import logging
import time
import numpy as np
import torch
import torch.nn as nn
from crowd_sim.envs.utils.action import ActionXY
from crowd_nav.policy.cadrl import mlp
from crowd_nav.policy.multi_human_rl import MultiHumanRL
from crowd_nav.policy.sarl import ValueNetwork


def to_frame(xy, p0, c, s):
    """rotate world vectors xy [..., 2] (minus p0 if given) into the frame with x axis at angle (c, s); broadcasts"""
    if p0 is not None:
        xy = xy - p0
    x, y = xy[..., 0], xy[..., 1]
    return torch.stack([x * c + y * s, y * c - x * s], -1)


class ReactionModel(nn.Module):
    """next velocity of every human, in the decision (root) frame. cond: sees robot rel. position, robot velocity and the
    candidate action; latent: per-human trait z from a GRU over the last hist steps of (v_i, p_r - p_i, v_r)"""

    def __init__(self, cond, latent, nbr_radius=3.0, hid=64, nbr_dim=32, z_dim=4, gru_dim=16):
        super().__init__()
        self.cond, self.latent, self.nbr_radius = cond, latent, nbr_radius
        self.nbr = mlp(5, [nbr_dim, nbr_dim], last_relu=True)
        if latent:
            self.gru = nn.GRU(6, gru_dim, batch_first=True)
            self.z = nn.Linear(gru_dim, z_dim)
        self.head = mlp(3 + nbr_dim + (6 if cond else 0) + (z_dim if latent else 0), [hid, hid, 2])

    def trait(self, hist):
        """hist [B, N, H, 6] oldest first -> z [B, N, z_dim]"""
        b, n, h, _ = hist.shape
        return self.z(self.gru(hist.reshape(b * n, h, 6))[1][0]).view(b, n, -1)

    def context(self, hp, hv, hr, z=None):
        """action-independent per-human features. hp, hv [B, N, 2], hr [B, N] -> [B, N, C]"""
        n = hp.shape[1]
        d = hp.unsqueeze(1) - hp.unsqueeze(2)  # d[b, i, j] = p_j - p_i
        x = torch.cat([d, hv.unsqueeze(1).expand(-1, n, -1, -1), (hr.unsqueeze(1) + hr.unsqueeze(2)).unsqueeze(-1)], -1)
        mask = (d.norm(dim=-1) < self.nbr_radius) & ~torch.eye(n, dtype=torch.bool, device=hp.device)
        pooled = (self.nbr(x) * mask.unsqueeze(-1)).sum(2) / mask.sum(2, keepdim=True).clamp(min=1)
        return torch.cat([hv, hr.unsqueeze(-1), pooled] + ([z] if self.latent else []), -1)

    def forward(self, ctx, hp, hv, rp, rv, a):
        """ctx [B, N, C]; hp, hv [B, N, 2]; rp, rv [B, 2]; a [B, A, 2] -> next human velocities [B, A, N, 2]"""
        (b, n, c), na = ctx.shape, a.shape[1]
        x = ctx.unsqueeze(1).expand(b, na, n, c)
        if self.cond:
            rob = torch.cat([rp.unsqueeze(1) - hp, rv.unsqueeze(1).expand(-1, n, -1)], -1)
            x = torch.cat([x, rob.unsqueeze(1).expand(b, na, n, 4), a.unsqueeze(2).expand(b, na, n, 2)], -1)
        return hv.unsqueeze(1) + self.head(x)


class Net(nn.Module):
    def __init__(self, value, react):
        super().__init__()
        self.value, self.react = value, react
        self.is_target = False
        self.sync_hook = None

    def forward(self, x):
        if self.is_target:  # explorer's TD target: stored planned value of the reached state
            return x[:, 0, -1:]
        return self.value(x[:, :, :-1])

    def __deepcopy__(self, memo):
        # only Explorer.update_target_model deep-copies the model: return a column-reading target, sync the policy
        new = self.__class__.__new__(self.__class__)
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            new.__dict__[k] = None if k == 'sync_hook' else copy.deepcopy(v, memo)
        new.is_target = True
        if self.sync_hook is not None:
            self.sync_hook()
        return new


class ReactPlan(MultiHumanRL):
    def __init__(self):
        super().__init__()
        self.name = 'ReactPlan'

    def configure(self, config):
        self.set_common_parameters(config)
        assert self.kinematics == 'holonomic' and not self.query_env
        dims = {k: [int(x) for x in config.get('sarl', k).split(', ')]
                for k in ('mlp1_dims', 'mlp2_dims', 'mlp3_dims', 'attention_dims')}
        value = ValueNetwork(self.joint_state_dim, self.self_state_dim, dims['mlp1_dims'], dims['mlp2_dims'],
                             dims['mlp3_dims'], dims['attention_dims'], config.getboolean('sarl', 'with_global_state'),
                             self.cell_size, self.cell_num, drop_self_vel=True)  # VIV terminal value
        self.with_om = False
        self.multiagent_training = True
        g = lambda k, d: config.get('react', k, fallback=d)
        self.cond = g('cond', 'robot')
        assert self.cond in ('robot', 'none')
        self.hist = int(g('latent_hist', '0'))
        self.depth = int(g('depth', '4'))
        self.width = int(g('root_width', '4'))
        self.react_batches = int(g('batches', '20'))
        self.react_il_batches = config.getint('react', 'il_batches', fallback=None)
        self.react_il_epochs = int(g('il_epochs', '50'))
        self.react_bs = int(g('batch_size', '256'))
        self.react_cap = int(g('capacity', '200000'))
        self.model = Net(value, ReactionModel(self.cond == 'robot', self.hist > 0))
        self.model.sync_hook = self.sync_target
        self.react_opt = torch.optim.Adam(self.model.react.parameters(), lr=float(g('lr', '0.001')))
        # CrowdSim uses global NumPy draws for new pedestrian goals during the episode.
        self.react_rng = np.random.default_rng([torch.initial_seed(), 2])
        self.tgt_value = None
        self.buf, self.buf_n, self.ep, self.ep_phase, self.il_ep = [], 0, [], None, []
        self.react_fitted, self.n_train_ep, self.react_losses = False, 0, []
        self.plan_ms = []
        logging.info('ReactPlan: cond=%s depth=%d root_width=%d latent_hist=%d, VIV terminal value, value params %d, '
                     'reaction params %d', self.cond, self.depth, self.width, self.hist,
                     sum(p.numel() for p in value.parameters()), sum(p.numel() for p in self.model.react.parameters()))

    def set_device(self, device):
        self.device = device
        self.model.to(device)
        if self.tgt_value is not None:
            self.tgt_value.to(device)

    # ---------------- data ----------------
    @staticmethod
    def raw(state):
        s = state.self_state
        return (np.array([s.px, s.py, s.vx, s.vy, s.radius, s.gx, s.gy, s.v_pref], dtype=np.float32),
                np.array([[h.px, h.py, h.vx, h.vy, h.radius] for h in state.human_states], dtype=np.float32))

    def flush(self, ep):
        if len(ep) >= 2:
            self.buf.append((np.stack([r for r, _ in ep]), np.stack([h for _, h in ep])))
            self.buf_n += len(ep) - 1
            if self.react_fitted:
                self.trim_buffer()

    def trim_buffer(self):
        while self.buf_n > self.react_cap:
            self.buf_n -= len(self.buf.pop(0)[0]) - 1

    def transform(self, state, t=None):
        # IL states arrive here in order (t = step time); record them for the reaction model, target column = 0
        if t is not None:
            if t == 0:
                self.flush(self.il_ep)
                self.il_ep = []
            self.il_ep.append(self.raw(state))
        return self.rows(state, 0.)

    def rows(self, state, v):
        x = self.rotate(torch.Tensor([state.self_state + h for h in state.human_states]).to(self.device))
        return torch.cat([x, torch.full((len(x), 1), float(v), device=self.device)], 1)

    def frame_inputs(self, rob, hum, t):
        """batch of decision frames. rob [B, T, 8], hum [B, T, N, 5] tensors, t = index of the decision step in T.
        returns dict of root-frame tensors: rp, rv, g, hp, hv, hr, hist (or None)"""
        p0 = rob[:, t, 0:2]
        ang = torch.atan2(rob[:, t, 6] - rob[:, t, 1], rob[:, t, 5] - rob[:, t, 0])
        c, s = torch.cos(ang), torch.sin(ang)
        c1, s1, p1 = c[:, None], s[:, None], p0[:, None]
        out = dict(frame_cos=c, frame_sin=s, rp=torch.zeros_like(p0), rv=to_frame(rob[:, t, 2:4], None, c, s),
                   g=to_frame(rob[:, t, 5:7], p0, c, s), hp=to_frame(hum[:, t, :, 0:2], p1, c1, s1),
                   hv=to_frame(hum[:, t, :, 2:4], None, c1, s1), hr=hum[:, t, :, 4], hist=None)
        if self.hist:
            idx = [max(t - k, 0) for k in range(self.hist - 1, -1, -1)]  # oldest first, padded with the first step
            c2, s2, p2 = c[:, None, None], s[:, None, None], p0[:, None, None]
            hv = to_frame(hum[:, idx, :, 2:4], None, c2, s2)  # [B, H, N, 2]
            rel = to_frame(rob[:, idx, None, 0:2] - hum[:, idx, :, 0:2], None, c2, s2)
            rv = to_frame(rob[:, idx, None, 2:4], None, c2, s2).expand_as(hv)
            out['hist'] = torch.cat([hv, rel, rv], -1).transpose(1, 2)  # [B, N, H, 6]
        return out

    def reaction_batches(self, n_batches):
        lengths = np.array([len(robot) - 1 for robot, _ in self.buf])
        if n_batches is not None:
            probabilities = lengths / lengths.sum()
            for _ in range(n_batches):
                episodes = self.react_rng.choice(len(self.buf), self.react_bs, p=probabilities)
                yield episodes, self.react_rng.integers(lengths[episodes])
            return
        offsets = np.cumsum(lengths)
        starts = offsets - lengths
        for _ in range(self.react_il_epochs):
            order = self.react_rng.permutation(self.buf_n)
            for start in range(0, self.buf_n, self.react_bs):
                indices = order[start:start + self.react_bs]
                episodes = np.searchsorted(offsets, indices, side='right')
                yield episodes, indices - starts[episodes]

    def fit_react(self, n_batches):
        if not self.buf:
            return None
        losses = []
        for eps, ts in self.reaction_batches(n_batches):
            h = self.hist
            rob = torch.from_numpy(np.stack([np.stack([self.buf[e][0][max(t - k, 0)] for k in range(h - 1, -1, -1)]
                                             + [self.buf[e][0][t + 1]]) for e, t in zip(eps, ts)])
                                   if h else np.stack([self.buf[e][0][t:t + 2] for e, t in zip(eps, ts)])).to(self.device)
            hum = torch.from_numpy(np.stack([np.stack([self.buf[e][1][max(t - k, 0)] for k in range(h - 1, -1, -1)]
                                             + [self.buf[e][1][t + 1]]) for e, t in zip(eps, ts)])
                                   if h else np.stack([self.buf[e][1][t:t + 2] for e, t in zip(eps, ts)])).to(self.device)
            tt = max(h, 1) - 1  # decision step index; tt + 1 is the next step
            f = self.frame_inputs(rob, hum, tt)
            c, s = f['frame_cos'], f['frame_sin']
            a = to_frame(rob[:, tt + 1, 2:4], None, c, s).unsqueeze(1)  # robot action = its next velocity (holonomic)
            target = to_frame(hum[:, tt + 1, :, 2:4], None, c[:, None], s[:, None])
            r = self.model.react
            z = r.trait(f['hist']) if self.hist else None
            pred = r(r.context(f['hp'], f['hv'], f['hr'], z), f['hp'], f['hv'], f['rp'], f['rv'], a)[:, 0]
            loss = ((pred - target) ** 2).sum(-1).mean()
            self.react_opt.zero_grad()
            loss.backward()
            self.react_opt.step()
            losses.append(loss.item())
        return float(np.mean(losses))

    def sync_target(self):
        """called when the explorer refreshes its target model (after IL, then every target_update_interval)"""
        self.tgt_value = copy.deepcopy(self.model.value)
        if not self.react_fitted:
            self.flush(self.il_ep)
            self.il_ep = []
            loss = self.fit_react(self.react_il_batches)
            self.react_fitted = True
            batches = self.react_il_batches
            if batches is None:
                batches = self.react_il_epochs * ((self.buf_n + self.react_bs - 1) // self.react_bs)
            logging.info('ReactPlan: reaction model IL: %d transitions, %s epochs, %d batches, mean loss %s',
                         self.buf_n, self.react_il_epochs if self.react_il_batches is None else 'sampled',
                         batches, None if loss is None else '%.5f' % loss)
            self.trim_buffer()

    # ---------------- planning ----------------
    def build_action_space(self, v_pref):
        super().build_action_space(v_pref)
        a = torch.Tensor([[x.vx, x.vy] for x in self.action_space])
        # coarse set for depth >= 2: stop + 8 directions x speeds 3 and 5 of 5 (subset of the full space)
        coarse = [0] + [1 + r * self.speed_samples + k for r in range(0, self.rotation_samples, 2)
                        for k in (2, self.speed_samples - 1)]
        self.a_full = a.to(self.device)
        self.coarse_indices = torch.tensor(coarse, device=self.device)

    def expand(self, n, a, nets):
        """children of nodes n under actions a [A, 2]. n: dict rp, rv [B, 2], g [B, 2], hp, hv [B, N, 2], hr [B, N], z.
        returns reward, done [B, A], list of leaf values [B, A] per net, and child node dict (batch B*A)"""
        dt, env = self.time_step, self.env
        b, na = n['rp'].shape[0], a.shape[0]
        A = a.to(self.device).unsqueeze(0).expand(b, na, 2)
        # reward exactly as CrowdSim.step: current human velocity vs robot action over the step, swept segment
        p = (n['hp'] - n['rp'].unsqueeze(1)).unsqueeze(1)  # [B, 1, N, 2]
        e = p + (n['hv'].unsqueeze(1) - A.unsqueeze(2)) * dt  # [B, A, N, 2]
        d = e - p
        u = (-(p * d).sum(-1) / (d * d).sum(-1).clamp(min=1e-12)).clamp(0, 1)
        gap = (p + u.unsqueeze(-1) * d).norm(dim=-1) - n['hr'].unsqueeze(1) - self.robot_radius
        dmin = gap.min(-1)[0]
        coll = dmin < 0
        rp2 = n['rp'].unsqueeze(1) + A * dt
        goal = (rp2 - n['g'].unsqueeze(1)).norm(dim=-1) < self.robot_radius
        disc = (dmin - env.discomfort_dist) * env.discomfort_penalty_factor * dt
        reward = torch.where(coll, torch.full_like(dmin, env.collision_penalty), torch.where(
            goal, torch.full_like(dmin, env.success_reward), torch.where(dmin < env.discomfort_dist, disc, torch.zeros_like(dmin))))
        done = coll | goal
        r = self.model.react
        hv2 = r(r.context(n['hp'], n['hv'], n['hr'], n['z']), n['hp'], n['hv'], n['rp'], n['rv'], A)  # [B, A, N, 2]
        hp2 = n['hp'].unsqueeze(1) + hv2 * dt
        nn_ = n['hp'].shape[1]
        child = dict(rp=rp2.reshape(-1, 2), rv=A.reshape(-1, 2), g=n['g'].unsqueeze(1).expand(b, na, 2).reshape(-1, 2),
                     hp=hp2.reshape(-1, nn_, 2), hv=hv2.reshape(-1, nn_, 2),
                     hr=n['hr'].unsqueeze(1).expand(b, na, nn_).reshape(-1, nn_),
                     z=None if n['z'] is None else n['z'].unsqueeze(1).expand(b, na, *n['z'].shape[1:]).reshape(-1, nn_, n['z'].shape[-1]))
        # value-net rows (px py vx vy r gx gy v_pref theta | hpx hpy hvx hvy hr); rotate() is frame-invariant
        m = child['rp'].shape[0]
        rob = torch.cat([child['rp'], child['rv'], torch.full((m, 1), self.robot_radius, device=self.device), child['g'],
                         torch.full((m, 1), self.v_pref, device=self.device), torch.zeros(m, 1, device=self.device)], 1)
        rows = torch.cat([rob.unsqueeze(1).expand(m, nn_, 9), child['hp'], child['hv'], child['hr'].unsqueeze(-1)], -1)
        x = self.rotate(rows.reshape(-1, 14)).view(m, nn_, -1)
        vals = [net(x).view(b, na) for net in nets]
        return reward, done, vals, child

    def plan(self, f, with_target):
        """pruned tree search from root frame inputs f; returns (action index, V^K online, V^K target or None)"""
        nets = [self.model.value] + ([self.tgt_value] if with_target else [])
        gb = self.gamma_bar
        root = dict(f)
        actions = to_frame(self.a_full, None, f['frame_cos'], f['frame_sin'])
        coarse_actions = actions.index_select(0, self.coarse_indices)
        reward, done, vals, child = self.expand(root, actions, nets)
        q1 = [reward + gb * (~done) * v for v in vals]  # [1, 81]
        live = (~done[0]).nonzero().squeeze(1)
        if self.depth == 1 or len(live) == 0:
            i = int(q1[0][0].argmax())
            return i, q1[0][0, i].item(), q1[-1][0, i].item() if with_target else None
        top = live[q1[0][0, live].argsort(descending=True)[:self.width]]
        sel = lambda d, idx: {k: (None if v is None else v[idx]) for k, v in d.items()}
        node = sel(child, top)
        levels = []  # per depth >= 2: (reward, done, q1 list, chosen index or -1)
        alive = torch.ones(len(top), dtype=torch.bool, device=self.device)
        for depth in range(2, self.depth + 1):
            r2, d2, v2, ch2 = self.expand(node, coarse_actions, nets)
            qq = [r2 + gb * (~d2) * v for v in v2]
            masked = qq[0].masked_fill(d2, float('-inf'))
            pick = masked.argmax(1)
            has = torch.isfinite(masked.max(1)[0]) & alive
            levels.append((r2, d2, qq, pick, has))
            if depth < self.depth:
                k = len(top)
                node = sel(ch2, torch.arange(k, device=self.device) * coarse_actions.shape[0] + pick)
                alive = has
        # backup: deepest level = max over all (same-depth) children; above it only the expanded child + exact terminals
        nq = len(nets)
        idx_on = None
        back = [None] * nq
        for li in range(len(levels) - 1, -1, -1):
            r2, d2, qq, pick, has = levels[li]
            if li == len(levels) - 1:
                cand = [q.clone() for q in qq]
            else:
                cand = [q.masked_fill(~d2, float('-inf')) for q in qq]  # terminals only
                for j in range(nq):
                    exp = r2.gather(1, pick[:, None])[:, 0] + gb * back[j]
                    cand[j].scatter_(1, pick[:, None], torch.where(has, exp, qq[j].gather(1, pick[:, None])[:, 0])[:, None])
            idx_on = cand[0].argmax(1)  # Double style: online picks, every net is read at the online choice
            back = [c.gather(1, idx_on[:, None])[:, 0] for c in cand]
        rq = [reward[0, top] + gb * b for b in back]
        cand_i = torch.cat([top, done[0].nonzero().squeeze(1)])
        cand = [torch.cat([rq[j], q1[j][0, done[0]]]) for j in range(nq)]
        k = int(cand[0].argmax())
        return int(cand_i[k]), cand[0][k].item(), cand[-1][k].item() if with_target else None

    def predict(self, state):
        if self.phase is None or self.device is None:
            raise AttributeError('Phase, device attributes have to be set!')
        if self.phase == 'train' and self.epsilon is None:
            raise AttributeError('Epsilon attribute has to be set in training phase')
        if self.env.global_time == 0:  # new episode: bank the last train episode, train the reaction model
            if self.ep_phase == 'train':
                self.flush(self.ep)
            if self.phase == 'train' and self.react_fitted:
                loss = self.fit_react(self.react_batches)
                if loss is not None:
                    self.react_losses.append(loss)
                self.n_train_ep += 1
                if self.n_train_ep % 100 == 0:
                    logging.info('ReactPlan: train ep %d, reaction buffer %d, loss (last 100 eps) %.5f, plan ms median %.1f',
                                 self.n_train_ep, self.buf_n, np.mean(self.react_losses), np.median(self.plan_ms or [0]))
                    self.react_losses, self.plan_ms = [], []
            self.ep, self.ep_phase = [], self.phase
        self.ep.append(self.raw(state))
        if self.reach_destination(state):
            return ActionXY(0, 0)
        if self.action_space is None:
            self.build_action_space(state.self_state.v_pref)
        self.robot_radius, self.v_pref = state.self_state.radius, state.self_state.v_pref
        self.gamma_bar = pow(self.gamma, self.time_step * state.self_state.v_pref)
        with_target = self.phase == 'train' and self.tgt_value is not None
        t0 = time.time()
        with torch.no_grad():
            h = max(self.hist, 1)
            past = self.ep[-h:]
            past = [past[0]] * (h - len(past)) + past
            rob = torch.from_numpy(np.stack([r for r, _ in past]))[None].to(self.device)
            hum = torch.from_numpy(np.stack([x for _, x in past]))[None].to(self.device)
            f = self.frame_inputs(rob, hum, h - 1)
            f['z'] = self.model.react.trait(f.pop('hist')) if self.hist else None
            f.pop('hist', None)
            i, v_on, v_tg = self.plan(f, with_target)
        self.plan_ms.append((time.time() - t0) * 1000)
        action = self.action_space[i]
        if self.phase == 'train' and np.random.random() < self.epsilon:
            action = self.action_space[np.random.choice(len(self.action_space))]
        if self.phase == 'train':
            self.last_state = self.rows(state, v_tg if v_tg is not None else v_on)
        return action
