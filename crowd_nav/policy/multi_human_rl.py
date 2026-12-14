import os
import torch
import numpy as np
from crowd_sim.envs.utils.action import ActionRot, ActionXY
from crowd_nav.policy.cadrl import CADRL
from crowd_sim.envs.utils.utils import point_to_segment_dist
from crowd_sim.envs.utils.info import Collision


class MultiHumanRL(CADRL):
    def __init__(self):
        super().__init__()
        self.batch_predict = True
        self.fast_lookahead = os.environ.get('P1_SLOW_LOOKAHEAD') is None  # P1_SLOW_LOOKAHEAD=1: original per-action loop
        self.time_feat = False  # [tm] time_feat: append remaining-time fraction to every row (set before configure)
        self.hist_k = 0  # [T] robot's own last hist_k velocities appended to every row (SARL self_hist)
        self.vhist, self.il_vhist = [], []
        self.cpa_feat = False  # [tm] cpa_feat: append per-human TCPA and DCPA gap (classic CPA from maritime/aviation avoidance)

    def predict(self, state):
        """
        A base class for all methods that takes pairwise joint state as input to value network.
        The input to the value network is always of shape (batch_size, # humans, rotated joint state length)

        """
        if self.phase is None or self.device is None:
            raise AttributeError('Phase, device attributes have to be set!')
        if self.phase == 'train' and self.epsilon is None:
            raise AttributeError('Epsilon attribute has to be set in training phase')

        # p1_r1 = legacy CrowdNav reward, which compute_reward reproduces, so query_env=false is allowed for it
        if self.env is not None and self.env.reward_mode not in ('legacy', 'p1_r1') and not self.query_env:
            raise ValueError('P1 rewards require query_env=true')
        if self.time_feat and (not self.query_env or self.search_depth > 1):
            raise ValueError('time_feat supports the query_env one-step lookahead only')
        if self.hist_k:
            if self.query_env or self.with_om or not self.batch_predict or self.search_depth > 1:
                raise ValueError('self_hist supports the batched one-step CV lookahead only')
            if self.env.global_time == 0:
                self.vhist = []
        if self.reach_destination(state):
            return ActionXY(0, 0) if self.kinematics == 'holonomic' else ActionRot(0, 0)
        if self.action_space is None:
            self.build_action_space(state.self_state.v_pref)

        occupancy_maps = None
        probability = np.random.random()
        if self.phase == 'train' and probability < self.epsilon:
            max_action = self.action_space[np.random.choice(len(self.action_space))]
        else:
            self.action_values = list()
            max_value = float('-inf')
            max_action = None
            if self.batch_predict and not self.query_env and not self.with_om:
                # same values as the loop below with one network call: CV human propagation does not depend on the action
                next_human_states = [self.propagate(human_state, ActionXY(human_state.vx, human_state.vy))
                                     for human_state in state.human_states]
                rows, rewards = [], []
                for action in self.action_space:
                    next_self_state = self.propagate(state.self_state, action)
                    rewards.append(self.compute_reward(next_self_state, next_human_states, state, action))
                    rows += [next_self_state + next_human_state for next_human_state in next_human_states]
                n = len(next_human_states)
                raw = torch.Tensor(rows).to(self.device)
                enc = self.encode(raw)
                if self.hist_k:  # s' history = current velocity + older ones
                    enc = torch.cat([enc, self.hist_cols(raw, [(state.self_state.vx, state.self_state.vy)] + self.vhist)], dim=1)
                batch = enc.view(len(self.action_space), n, -1)
                next_values = self.scalar_value(self.model(batch).data).tolist()
                discount = pow(self.gamma, self.time_step * state.self_state.v_pref)
                for action, reward, next_state_value in zip(self.action_space, rewards, next_values):
                    value = reward + discount * next_state_value
                    self.action_values.append(value)
                    if value > max_value:
                        max_value = value
                        max_action = action
            if self.fast_lookahead and self.query_env and self.search_depth == 1 and not (
                    self.with_om or self.wz_feat or self.cpa_feat or hasattr(self.model, 'lam')
                    or getattr(self, 'risk', None) is not None):
                # same values as the loop below with one rotate and one network call over all actions
                rows, rewards, cuts = [], [], []
                for action, (next_human_states, reward, done, info) in zip(
                        self.action_space, self.env.lookahead_all(self.action_space)):
                    next_self_state = self.propagate(state.self_state, action)
                    rows += [next_self_state + next_human_state for next_human_state in next_human_states]
                    rewards.append(reward)
                    cuts.append(self.terminal_lookahead and done and
                                (self.terminal_lookahead_goal or isinstance(info, Collision)))
                n, m = len(next_human_states), len(self.action_space)
                batch = self.rotate(torch.Tensor(rows).to(self.device)).view(m, n, -1)
                if self.time_feat:
                    batch = torch.cat([batch, self.time_col(n, self.env.global_time + self.time_step)
                                      .unsqueeze(0).expand(m, n, 1)], dim=2)
                with torch.no_grad():
                    next_values = self.scalar_value(self.model(batch)).tolist()
                discount = pow(self.gamma, self.time_step * state.self_state.v_pref)
                for action, reward, cut, next_state_value in zip(self.action_space, rewards, cuts, next_values):
                    value = reward if cut else reward + discount * next_state_value
                    self.action_values.append(value)
                    if value > max_value:
                        max_value = value
                        max_action = action
            first_steps = []
            for action in ([] if self.action_values else self.action_space):
                next_self_state = self.propagate(state.self_state, action)
                if self.query_env:
                    next_human_states, reward, done, info = self.env.onestep_lookahead(action)
                else:
                    next_human_states = [self.propagate(human_state, ActionXY(human_state.vx, human_state.vy))
                                       for human_state in state.human_states]
                    reward = self.compute_reward(next_self_state, next_human_states, state, action)
                batch_next_states = torch.cat([torch.Tensor([next_self_state + next_human_state]).to(self.device)
                                              for next_human_state in next_human_states], dim=0)
                rotated_batch_input = self.rotate(batch_next_states).unsqueeze(0)
                if self.with_om:
                    if occupancy_maps is None:
                        occupancy_maps = self.build_occupancy_maps(next_human_states).unsqueeze(0)
                    rotated_batch_input = torch.cat([rotated_batch_input, occupancy_maps.to(self.device)], dim=2)
                if self.wz_feat:
                    rotated_batch_input = torch.cat([rotated_batch_input, self.wz_features(batch_next_states).unsqueeze(0)], dim=2)
                if self.cpa_feat:
                    rotated_batch_input = torch.cat([rotated_batch_input, self.cpa_features(batch_next_states).unsqueeze(0)], dim=2)
                if self.time_feat:
                    rotated_batch_input = torch.cat([rotated_batch_input, self.time_col(
                        len(next_human_states), self.env.global_time + self.time_step).unsqueeze(0)], dim=2)
                cut = self.query_env and self.terminal_lookahead and done and \
                    (self.terminal_lookahead_goal or isinstance(info, Collision))
                # VALUE UPDATE
                out = self.model(rotated_batch_input).data
                discount = pow(self.gamma, self.time_step * state.self_state.v_pref)
                if not hasattr(self.model, 'lam'):
                    next_state_value = self.scalar_value(out).item()
                    value = reward + discount * next_state_value
                    if cut:
                        value = reward
                else:
                    # iteration C (two-head model): Lagrangian of reward value and cost value
                    cost, (v_r, v_c) = self.env.last_cost, out.squeeze(0).tolist()
                    v_c /= self.model.cost_scale
                    keep = 0 if cut else 1
                    value = reward + keep * discount * v_r - self.model.lam.item() * (cost + keep * discount * v_c)
                if getattr(self, 'risk', None) is not None and self.risk.trained and not done:
                    # learned risk replaces the hand-made prediction penalty: r - lam * p(s'_a) + gamma * V(s'_a)
                    pen = self.risk.lam * self.risk.prob(rotated_batch_input).item()
                    self.risk_pen.append(pen)
                    value -= pen
                self.action_values.append(value)
                if value > max_value:
                    max_value = value
                    max_action = action
                if self.search_depth > 1:
                    first_steps.append((reward, done, next_self_state, next_human_states))
            if self.search_depth > 1 and first_steps:
                max_action = self.refine_by_search(state, first_steps)
            if max_action is None:
                raise ValueError('Value network is not well trained. ')

        if self.phase == 'train' or getattr(self, 'risk', None) is not None:  # risk stats also need val/test states
            self.last_state = self.transform(state)
        if self.hist_k:
            self.vhist.insert(0, (state.self_state.vx, state.self_state.vy))

        return max_action

    def refine_by_search(self, state, first_steps):
        """Iteration D: re-score the top-k first-step actions with a (search_depth-1)-step CV-human tree search.

        First step keeps the env query (same information as the base); deeper steps propagate humans at constant
        velocity and score only terminal events (shortcut: shaping terms skipped beyond step 1, add if D helps).
        Terminal nodes never bootstrap, consistent with terminal_lookahead.
        """
        discount = pow(self.gamma, self.time_step * state.self_state.v_pref)
        values = list(self.action_values)
        order = sorted(range(len(values)), key=lambda i: -values[i])
        # choose only among re-scored actions (plus terminal ones, which are exact): one-step and deeper values
        # are on different scales, so mixing them lets an un-searched action win by default
        top = [i for i in order if not first_steps[i][1]][:self.search_topk]
        for i in top:
            reward, _, next_self_state, next_human_states = first_steps[i]
            values[i] = reward + discount * self.tree_value(next_self_state, next_human_states, self.search_depth - 1)
        self.action_values = values
        candidates = top + [i for i in range(len(values)) if first_steps[i][1]]
        return self.action_space[max(candidates, key=lambda i: values[i])]

    def tree_value(self, self_state, human_states, depth):
        """max over actions of r + discount * V (or deeper search), humans at constant velocity."""
        discount = pow(self.gamma, self.time_step * self_state.v_pref)
        next_humans = [self.propagate(h, ActionXY(h.vx, h.vy)) for h in human_states]
        next_selfs, rewards, dones, rows = [], [], [], []
        for action in self.action_space:
            s = self.propagate(self_state, action)
            vx, vy = (action.vx, action.vy) if self.kinematics == 'holonomic' else \
                (action.v * np.cos(action.r + self_state.theta), action.v * np.sin(action.r + self_state.theta))
            # same swept-segment collision test as CrowdSim.step
            collision = any(point_to_segment_dist(h.px - self_state.px, h.py - self_state.py,
                                                  h.px - self_state.px + (h.vx - vx) * self.time_step,
                                                  h.py - self_state.py + (h.vy - vy) * self.time_step, 0, 0)
                            - h.radius - self_state.radius < 0 for h in human_states)
            goal = np.hypot(s.px - s.gx, s.py - s.gy) < s.radius
            rewards.append(self.env.collision_penalty if collision else self.env.success_reward if goal else 0)
            dones.append(collision or goal)
            next_selfs.append(s)
            rows += [s + h for h in next_humans]
        batch = self.encode(torch.Tensor(rows).to(self.device)).view(len(self.action_space), len(next_humans), -1)
        leaf = self.scalar_value(self.model(batch).data).tolist()
        values = [r if d else r + discount * v for r, d, v in zip(rewards, dones, leaf)]
        if depth > 1:
            order = sorted(range(len(values)), key=lambda i: -values[i])
            top = [i for i in order if not dones[i]][:self.search_topk]
            for i in top:
                values[i] = rewards[i] + discount * self.tree_value(next_selfs[i], next_humans, depth - 1)
            return max(values[i] for i in top + [i for i in range(len(values)) if dones[i]])
        return max(values)

    def scalar_value(self, out):
        # iteration E: a quantile model (has .cvar_k) is scored by CVaR, the mean of its lowest cvar_k quantiles
        k = getattr(self.model, 'cvar_k', None)
        return out.squeeze(1) if k is None else out.sort(dim=1)[0][:, :k].mean(dim=1)

    def compute_reward(self, nav, humans, cur=None, action=None):
        # collision detection
        dmin = float('inf')
        collision = False
        swept = getattr(self, 'swept_reward', False) and cur is not None
        for i, human in enumerate(cur.human_states if swept else humans):
            if swept:  # RGL model_predictive_rl.estimate_reward: current relative position, constant velocity over the step
                px, py = human.px - cur.self_state.px, human.py - cur.self_state.py
                ex, ey = px + (human.vx - action.vx) * self.time_step, py + (human.vy - action.vy) * self.time_step
                dist = point_to_segment_dist(px, py, ex, ey, 0, 0) - human.radius - nav.radius
            else:
                dist = np.linalg.norm((nav.px - human.px, nav.py - human.py)) - nav.radius - human.radius
            if dist < 0:
                collision = True
                break
            if dist < dmin:
                dmin = dist

        # check if reaching the goal
        reaching_goal = np.linalg.norm((nav.px - nav.gx, nav.py - nav.gy)) < nav.radius
        if collision:
            reward = -0.25
        elif reaching_goal:
            reward = 1
        elif dmin < 0.2:
            reward = (dmin - 0.2) * 0.5 * self.time_step
        else:
            reward = 0

        return reward

    def transform(self, state, t=None):
        """
        Take the state passed from agent and transform it to the input of value network

        :param state:
        :return: tensor of shape (# of humans, len(state))
        """
        state_tensor = torch.cat([torch.Tensor([state.self_state + human_state]).to(self.device)
                                  for human_state in state.human_states], dim=0)
        raw = state_tensor
        if self.with_om:
            occupancy_maps = self.build_occupancy_maps(state.human_states)
            state_tensor = torch.cat([self.rotate(state_tensor), occupancy_maps.to(self.device)], dim=1)
        else:
            state_tensor = self.rotate(state_tensor)
        if self.wz_feat:
            state_tensor = torch.cat([state_tensor, self.wz_features(raw)], dim=1)
        if self.cpa_feat:
            state_tensor = torch.cat([state_tensor, self.cpa_features(raw)], dim=1)
        if self.hist_k:  # t is not None only for IL states, transformed in order after the episode
            if t is None:
                vels = self.vhist
            else:
                if t == 0:
                    self.il_vhist = []
                vels = list(self.il_vhist)
                self.il_vhist.insert(0, (state.self_state.vx, state.self_state.vy))
            state_tensor = torch.cat([state_tensor, self.hist_cols(raw, vels)], dim=1)
        if self.time_feat:  # t: time of this state; None = now (IL states are transformed after the episode)
            state_tensor = torch.cat([state_tensor, self.time_col(len(state_tensor), self.env.global_time if t is None else t)], dim=1)
        return state_tensor

    def hist_cols(self, raw, vels):
        # past robot velocities (newest first, zero-padded to hist_k) rotated into each row's goal frame, as rotate() does
        v = torch.tensor((list(vels[:self.hist_k]) + [(0., 0.)] * self.hist_k)[:self.hist_k], dtype=torch.float32, device=raw.device)
        rot = torch.atan2(raw[:, 6] - raw[:, 1], raw[:, 5] - raw[:, 0]).unsqueeze(1)
        c, s = torch.cos(rot), torch.sin(rot)
        return torch.stack([v[:, 0] * c + v[:, 1] * s, v[:, 1] * c - v[:, 0] * s], dim=2).reshape(len(raw), -1)

    def cpa_features(self, raw, t_max=5.0, d_max=5.0):
        """per-human [TCPA/t_max, DCPA gap/d_max] under constant velocities; raw columns as in wz_features. TCPA is clipped
        to [0, t_max] (diverging pairs -> 0, i.e. the closest point is now); DCPA gap = centre distance at that time minus radii"""
        dx, dy = raw[:, 9] - raw[:, 0], raw[:, 10] - raw[:, 1]
        vx, vy = raw[:, 11] - raw[:, 2], raw[:, 12] - raw[:, 3]
        tcpa = (-(dx * vx + dy * vy) / (vx ** 2 + vy ** 2 + 1e-6)).clamp(0, t_max)
        dcpa = (torch.sqrt((dx + vx * tcpa) ** 2 + (dy + vy * tcpa) ** 2) - raw[:, 4] - raw[:, 13]).clamp(0, d_max)
        return torch.stack([tcpa / t_max, dcpa / d_max], dim=1)

    def time_col(self, n, t):
        # remaining-time fraction until the env's timeout check (global_time >= time_limit - 1)
        # P1_TIME_HORIZON: test-only diagnostic, keeps the trained 24 s scale when time_limit is changed
        horizon = float(os.environ.get('P1_TIME_HORIZON') or self.env.time_limit - 1)
        return torch.full((n, 1), max(horizon - t, 0) / horizon, device=self.device)

    def encode(self, raw):
        # rotate + X3 columns for the no-occupancy-map batches; callers that add occupancy maps put them before the X3 columns
        out = self.rotate(raw)
        if self.wz_feat:
            out = torch.cat([out, self.wz_features(raw)], dim=1)
        return torch.cat([out, self.cpa_features(raw)], dim=1) if self.cpa_feat else out

    def wz_features(self, raw):
        """X3: per-human [inside zone, gap to zone edge, |bearing| - phi/2, r_wz] from the paper's eq.(9)/(10); columns of
        raw are self (px py vx vy r gx gy v_pref theta) + human (px py vx vy r); frame follows env.p1_wz_frame"""
        px, py, vx, vy, rr = (raw[:, i] for i in range(5))
        hpx, hpy, hvx, hvy, hr = (raw[:, 9 + i] for i in range(5))
        if self.env.p1_wz_frame == 'relative':
            hvx, hvy = hvx - vx, hvy - vy
        speed = torch.sqrt(hvx ** 2 + hvy ** 2)
        # gait is not observed; the age groups' radius ranges do not overlap, so recover it from the radius
        groups = torch.tensor(self.env.p1_groups, device=raw.device)
        gait = groups[torch.argmin(torch.abs(hr.unsqueeze(1) - groups[:, :2].mean(dim=1) / 2), dim=1), 2]
        rwz = self.env.p1_speed_gain * speed + gait
        phi = 2.2 * np.pi * torch.exp(-1.7 * speed) + 0.2 * np.pi
        gap = torch.sqrt((hpx - px) ** 2 + (hpy - py) ** 2) - hr - rr
        bearing = torch.atan2(py - hpy, px - hpx) - torch.atan2(hvy, hvx)
        ang = torch.abs((bearing + np.pi) % (2 * np.pi) - np.pi) - phi / 2
        edge = gap - (rwz - hr)
        inside = ((ang <= 0) & (edge <= 0)).float()
        feats = torch.stack([inside, edge, ang, rwz], dim=1)
        if self.env.sensor_range is not None:  # unseen placeholder humans carry no geometry
            feats = feats * (gap <= self.env.sensor_range).float().unsqueeze(1)
        return feats

    def input_dim(self):
        return self.joint_state_dim + (self.cell_num ** 2 * self.om_channel_size if self.with_om else 0) \
            + (4 if self.wz_feat else 0) + (2 if self.cpa_feat else 0) + (1 if self.time_feat else 0) + 2 * self.hist_k

    def build_occupancy_maps(self, human_states):
        """

        :param human_states:
        :return: tensor of shape (# human - 1, self.cell_num ** 2)
        """
        occupancy_maps = []
        for human in human_states:
            other_humans = np.concatenate([np.array([(other_human.px, other_human.py, other_human.vx, other_human.vy)])
                                         for other_human in human_states if other_human != human], axis=0)
            other_px = other_humans[:, 0] - human.px
            other_py = other_humans[:, 1] - human.py
            # new x-axis is in the direction of human's velocity
            human_velocity_angle = np.arctan2(human.vy, human.vx)
            other_human_orientation = np.arctan2(other_py, other_px)
            rotation = other_human_orientation - human_velocity_angle
            distance = np.linalg.norm([other_px, other_py], axis=0)
            other_px = np.cos(rotation) * distance
            other_py = np.sin(rotation) * distance

            # compute indices of humans in the grid
            other_x_index = np.floor(other_px / self.cell_size + self.cell_num / 2)
            other_y_index = np.floor(other_py / self.cell_size + self.cell_num / 2)
            other_x_index[other_x_index < 0] = float('-inf')
            other_x_index[other_x_index >= self.cell_num] = float('-inf')
            other_y_index[other_y_index < 0] = float('-inf')
            other_y_index[other_y_index >= self.cell_num] = float('-inf')
            grid_indices = self.cell_num * other_y_index + other_x_index
            occupancy_map = np.isin(range(self.cell_num ** 2), grid_indices)
            if self.om_channel_size == 1:
                occupancy_maps.append([occupancy_map.astype(int)])
            else:
                # calculate relative velocity for other agents
                other_human_velocity_angles = np.arctan2(other_humans[:, 3], other_humans[:, 2])
                rotation = other_human_velocity_angles - human_velocity_angle
                speed = np.linalg.norm(other_humans[:, 2:4], axis=1)
                other_vx = np.cos(rotation) * speed
                other_vy = np.sin(rotation) * speed
                dm = [list() for _ in range(self.cell_num ** 2 * self.om_channel_size)]
                for i, index in np.ndenumerate(grid_indices):
                    if index in range(self.cell_num ** 2):
                        if self.om_channel_size == 2:
                            dm[2 * int(index)].append(other_vx[i])
                            dm[2 * int(index) + 1].append(other_vy[i])
                        elif self.om_channel_size == 3:
                            dm[3 * int(index)].append(1)
                            dm[3 * int(index) + 1].append(other_vx[i])
                            dm[3 * int(index) + 2].append(other_vy[i])
                        else:
                            raise NotImplementedError
                for i, cell in enumerate(dm):
                    dm[i] = sum(dm[i]) / len(dm[i]) if len(dm[i]) != 0 else 0
                occupancy_maps.append([dm])

        return torch.from_numpy(np.concatenate(occupancy_maps, axis=0)).float()

