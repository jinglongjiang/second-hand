import logging
import copy
import torch
import numpy as np
from crowd_sim.envs.utils.info import *
from crowd_sim.envs.utils.state import JointState


class Explorer(object):
    def __init__(self, env, robot, device, memory=None, gamma=None, target_policy=None, risk=None):
        self.risk = risk
        self.timeout_memory = False  # [tm] timeout_memory: RL timeout episodes also enter replay (terminal value 0)
        self.return_target = None  # [ra] return-anchored RL targets: 'bound' = max(one-step TD, episode return), 'mc' = episode return
        self.ra_n = self.ra_hit = 0  # [ra] stored RL steps / steps where the episode return exceeded the TD target
        self.timeout_penalty = 0  # [tm] control arm: stored timeout episodes end with reward -timeout_penalty instead of 0
        self.timeout_bootstrap = False  # [tm] control arm (SG-D3QN style): a stored timeout is not terminal, its last step bootstraps from the state reached
        self.timeout_relabel = False  # [tm] timeout_relabel (SafeCrowdNav 2023 style): RL timeout episodes without any Danger step are stored with the last reward set to success_reward
        self.env = env
        self.robot = robot
        self.device = device
        self.memory = memory
        self.gamma = gamma
        self.target_policy = target_policy
        self.target_model = None

    def update_target_model(self, target_model):
        self.target_model = copy.deepcopy(target_model)

    # @profile
    def run_k_episodes(self, k, phase, update_memory=False, imitation_learning=False, episode=None,
                       print_failure=False, zone_count=False):
        self.robot.policy.set_phase(phase)
        zone_count = zone_count and phase in ('val', 'test')
        zone_steps = []
        success_times = []
        collision_times = []
        timeout_times = []
        success = 0
        collision = 0
        timeout = 0
        too_close = 0
        min_dist = []
        cumulative_rewards = []
        collision_cases = []
        timeout_cases = []
        path_lengths = []
        warning_count = 0
        warning_min = float('inf')
        warning_max = float('-inf')
        self.episode_costs = []
        hit_n = hit_pos = fa_n = fa_pos = 0
        for i in range(k):
            ob = self.env.reset(phase)
            if zone_count:
                zone_steps.append(0)
            done = False
            states = []
            actions = []
            rewards = []
            costs = []
            path_length = 0
            danger_in_ep = False
            while not done:
                if zone_count:
                    zone_steps[-1] += in_static_zone(self.env)
                action = self.robot.act(ob)
                px, py = self.robot.px, self.robot.py
                ob, reward, done, info = self.env.step(action)
                warning = getattr(self.env, 'p1_warning_reward', None)
                if warning is not None:
                    warning_count += 1
                    warning_min = min(warning_min, warning)
                    warning_max = max(warning_max, warning)
                path_length += ((self.robot.px - px) ** 2 + (self.robot.py - py) ** 2) ** 0.5
                states.append(self.robot.policy.last_state)
                actions.append(action)
                rewards.append(reward)
                costs.append(getattr(self.env, 'last_cost', 0))

                if isinstance(info, Danger):
                    too_close += 1
                    min_dist.append(info.min_dist)
                    danger_in_ep = True

            if isinstance(info, ReachGoal):
                success += 1
                success_times.append(self.env.global_time)
                path_lengths.append(path_length)
            elif isinstance(info, Collision):
                collision += 1
                collision_cases.append(i)
                collision_times.append(self.env.global_time)
            elif isinstance(info, Timeout):
                timeout += 1
                timeout_cases.append(i)
                timeout_times.append(self.env.time_limit)
            else:
                raise ValueError('Invalid end signal from environment')

            if self.risk is not None:
                collided = isinstance(info, Collision)
                if imitation_learning:  # IL states are raw JointStates; RL/val/test ones are already transformed
                    rstates = [self.target_policy.transform(x, j * self.robot.time_step) for j, x in enumerate(states)]
                else:
                    rstates = states
                if update_memory:
                    self.risk.add_episode(rstates, collided)
                if phase in ['val', 'test'] and len(states) > 1:
                    p = self.risk.prob(torch.stack(rstates[1:])).tolist()  # p[j-1] = risk of reached state s_j
                    if collided:
                        near = p[max(len(states) - self.risk.k, 1) - 1:]  # s_j with j >= n-K
                        hit_n += len(near); hit_pos += sum(x > 0.5 for x in near)
                    elif isinstance(info, ReachGoal):
                        fa_n += len(p); fa_pos += sum(x > 0.5 for x in p)
            if update_memory:
                relabel = self.timeout_relabel and not imitation_learning and isinstance(info, Timeout) and not danger_in_ep
                if relabel:
                    rewards[-1] = self.env.success_reward
                if self.timeout_penalty and self.timeout_memory and not imitation_learning and isinstance(info, Timeout):
                    rewards[-1] -= self.timeout_penalty
                if isinstance(info, ReachGoal) or isinstance(info, Collision) or relabel or \
                        (self.timeout_memory and not imitation_learning and isinstance(info, Timeout)):
                    # only add positive(success) or negative(collision) experience in experience set
                    final_state = None
                    if self.timeout_bootstrap and self.timeout_memory and not imitation_learning and isinstance(info, Timeout):
                        final_state = self.robot.policy.transform(JointState(self.robot.get_full_state(), ob))
                    self.update_memory(states, actions, rewards, imitation_learning, costs, final_state)
            self.episode_costs.append(sum(costs))

            cumulative_rewards.append(sum([pow(self.gamma, t * self.robot.time_step * self.robot.v_pref)
                                           * reward for t, reward in enumerate(rewards)]))

        success_rate = success / k
        collision_rate = collision / k
        assert success + collision + timeout == k
        avg_nav_time = sum(success_times) / len(success_times) if success_times else self.env.time_limit

        extra_info = '' if episode is None else 'in episode {} '.format(episode)
        logging.info('{:<5} {}has success rate: {:.2f}, collision rate: {:.2f}, nav time: {:.2f}, total reward: {:.4f}'.
                     format(phase.upper(), extra_info, success_rate, collision_rate, avg_nav_time,
                            average(cumulative_rewards)))
        if zone_count:
            logging.info('%s zone steps: %d / %.2f', phase.upper(), sum(zone_steps), average(zone_steps))
        if self.risk is not None and phase in ['val', 'test']:
            logging.info('%s risk: hit rate (p>0.5 in last K=%d states before collision) %s (%d/%d), false-alarm rate (success-episode states) %s (%d/%d)',
                         phase.upper(), self.risk.k, '%.3f' % (hit_pos / hit_n) if hit_n else 'n/a', hit_pos, hit_n,
                         '%.3f' % (fa_pos / fa_n) if fa_n else 'n/a', fa_pos, fa_n)
        if self.env.reward_mode == 'p1_wz':
            logging.info('%s warning steps: %d, reward min/max: %s/%s', phase.upper(), warning_count,
                         warning_min if warning_count else None, warning_max if warning_count else None)
        if phase in ['val', 'test']:
            num_step = sum(success_times + collision_times + timeout_times) / self.robot.time_step
            logging.info('Frequency of being in danger: %.2f and average min separate distance in danger: %.2f',
                         too_close / num_step, average(min_dist))
            logging.info('Timeout rate: %.2f, path length (success): %.2f', timeout / k, average(path_lengths))

        if print_failure:
            logging.info('Collision cases: ' + ' '.join([str(x) for x in collision_cases]))
            logging.info('Timeout cases: ' + ' '.join([str(x) for x in timeout_cases]))

    def update_memory(self, states, actions, rewards, imitation_learning=False, costs=None, final_state=None):
        # iteration C: a two-head model (has .lam) learns [reward value, cost value] with the same targets
        two_head = hasattr(self.target_policy.get_model(), 'lam')
        # iteration E: a quantile model learns n_quantiles copies of the same targets (QR-DQN sample targets)
        n_q = getattr(self.target_policy.get_model(), 'n_quantiles', None)
        if two_head:
            scale = self.target_policy.get_model().cost_scale
            rewards = [torch.Tensor([r, c * scale]) for r, c in zip(rewards, costs)]
        if self.memory is None or self.gamma is None:
            raise ValueError('Memory or gamma value is not set!')

        if self.risk is not None and self.risk.trained and not imitation_learning:
            # target reward r_t - lam * p(s_{t+1}) with the current risk net; the terminal step has no reached state
            p = self.risk.prob(torch.stack(states[1:])).tolist() if len(states) > 1 else []
            rewards = [r - self.risk.lam * p[t] if t < len(p) else r for t, r in enumerate(rewards)]
        mc = None
        if self.return_target and not imitation_learning:
            assert not (two_head or n_q), 'return_target supports the scalar value model only'
            gamma_bar = pow(self.gamma, self.robot.time_step * self.robot.v_pref)
            mc, g = [], 0.
            for r in reversed(rewards):
                g = r + gamma_bar * g
                mc.append(g)
            mc.reverse()
        for i, state in enumerate(states):
            reward = rewards[i]

            # VALUE UPDATE
            if imitation_learning:
                # define the value of states in IL as cumulative discounted rewards, which is the same in RL
                state = self.target_policy.transform(state, i * self.robot.time_step)
                # value = pow(self.gamma, (len(states) - 1 - i) * self.robot.time_step * self.robot.v_pref)
                value = sum([pow(self.gamma, max(t - i, 0) * self.robot.time_step * self.robot.v_pref) * reward
                             * (1 if t >= i else 0) for t, reward in enumerate(rewards)])
            else:
                if i == len(states) - 1:
                    # terminal state
                    value = reward
                    if final_state is not None:
                        assert not (two_head or n_q)
                        value = reward + pow(self.gamma, self.robot.time_step * self.robot.v_pref) * \
                            self.target_model(final_state.unsqueeze(0)).data.item()
                else:
                    next_state = states[i + 1]
                    gamma_bar = pow(self.gamma, self.robot.time_step * self.robot.v_pref)
                    next_value = self.target_model(next_state.unsqueeze(0)).data
                    value = reward + gamma_bar * (next_value.squeeze(0) if two_head or n_q else next_value.item())
                if mc is not None:
                    self.ra_n += 1
                    self.ra_hit += mc[i] > value
                    value = mc[i] if self.return_target == 'mc' else max(value, mc[i])
            if n_q:
                value = value if torch.is_tensor(value) else torch.Tensor([value]).repeat(n_q)
            value = (value if two_head or n_q else torch.Tensor([value])).to(self.device)

            # # transform state of different human_num into fixed-size tensor
            # if len(state.size()) == 1:
            #     human_num = 1
            #     feature_size = state.size()[0]
            # else:
            #     human_num, feature_size = state.size()
            # if human_num != 5:
            #     padding = torch.zeros((5 - human_num, feature_size))
            #     state = torch.cat([state, padding])
            self.memory.push((state, value))


def in_static_zone(env):
    """Pre-action Elvia geometry: human heading, instantaneous gap, no horizon or reward gates."""
    speed_gain = env.config.getfloat('p1', 'speed_gain', fallback=0.8)
    for human in env.humans:
        gait = getattr(human, 'gait', None)
        if gait is None:
            # Legacy has no age-group gait; use the same radius proxy as wz_features, without changing humans.
            groups = [tuple(map(float, g.split(','))) for g in env.config.get(
                'p1', 'groups', fallback='0.2,0.3,0.45;0.31,0.4,0.65;0.41,0.6,0.8').split(';')]
            gait = min(groups, key=lambda g: abs(human.radius - (g[0] + g[1]) / 4))[2]
        speed = np.hypot(human.vx, human.vy)
        dx, dy = env.robot.px - human.px, env.robot.py - human.py
        gap = np.hypot(dx, dy) - human.radius - env.robot.radius
        phi = 2.2 * np.pi * np.exp(-1.7 * speed) + 0.2 * np.pi
        bearing = np.arctan2(dy, dx) - np.arctan2(human.vy, human.vx)
        if gap <= speed_gain * speed + gait - human.radius and (
                phi >= 2 * np.pi or abs((bearing + np.pi) % (2 * np.pi) - np.pi) <= phi / 2):
            return True
    return False


def average(input_list):
    if input_list:
        return sum(input_list) / len(input_list)
    else:
        return 0
