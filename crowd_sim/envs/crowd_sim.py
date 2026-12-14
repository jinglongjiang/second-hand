import logging
from math import erf
import gym
import matplotlib.lines as mlines
import numpy as np
import rvo2
from matplotlib import patches
from numpy.linalg import norm
from crowd_sim.envs.utils.human import Human
from crowd_sim.envs.utils.info import *
from crowd_sim.envs.utils.utils import point_to_segment_dist, segment_origin_dists
from crowd_sim.envs.utils.state import ObservableState


class CrowdSim(gym.Env):
    metadata = {'render.modes': ['human']}

    def __init__(self):
        """
        Movement simulation for n+1 agents
        Agent can either be human or robot.
        humans are controlled by a unknown and fixed policy.
        robot is controlled by a known and learnable policy.

        """
        self.time_limit = None
        self.time_step = None
        self.robot = None
        self.humans = None
        self.global_time = None
        self.human_times = None
        # reward function
        self.success_reward = None
        self.collision_penalty = None
        self.discomfort_dist = None
        self.discomfort_penalty_factor = None
        # simulation configuration
        self.config = None
        self.case_capacity = None
        self.case_size = None
        self.case_counter = None
        self.randomize_attributes = None
        self.train_val_sim = None
        self.test_sim = None
        self.square_width = None
        self.circle_radius = None
        self.human_num = None
        # for visualization
        self.states = None
        self.action_values = None
        self.attention_weights = None

    def configure(self, config):
        self.config = config
        self.time_limit = config.getint('env', 'time_limit')
        self.time_step = config.getfloat('env', 'time_step')
        self.randomize_attributes = config.getboolean('env', 'randomize_attributes')
        self.human_goal_reassign = config.getboolean('sim', 'human_goal_reassign', fallback=False)
        if self.human_goal_reassign and 'square_crossing' in (config.get('sim', 'train_val_sim'), config.get('sim', 'test_sim')):
            raise ValueError('human_goal_reassign is implemented for circle_crossing only')
        self.success_reward = config.getfloat('reward', 'success_reward')
        self.collision_penalty = config.getfloat('reward', 'collision_penalty')
        self.discomfort_dist = config.getfloat('reward', 'discomfort_dist')
        self.discomfort_penalty_factor = config.getfloat('reward', 'discomfort_penalty_factor')
        self.reward_mode = config.get('reward', 'mode', fallback='legacy')
        if self.reward_mode not in ('legacy', 'p1_r1', 'p1_wz', 'p1_pwz', 'p1_c', 'p1_pbrs'):
            raise ValueError('Unknown reward mode: ' + self.reward_mode)
        if self.reward_mode != 'legacy':
            if not self.randomize_attributes:
                raise ValueError('P1 requires randomized human attributes')
            self.p1_lookahead = config.getfloat('p1', 'lookahead')
            # X1: 'human' = paper eq.(9)/(10) on the human's own velocity; 'relative' = on the human's velocity relative to the robot
            self.p1_wz_frame = config.get('p1', 'wz_frame', fallback='human')
            # W4: scale the eq.(11) penalty by 1 + gain * closing speed / v_pref (0 = paper); charging into a zone costs more than skirting it
            self.p1_wz_close_gain = config.getfloat('p1', 'wz_close_gain', fallback=0.0)
            # W5: 'relative' = closing speed of both agents (W4); 'robot' = only the robot's own speed toward the human (what it controls)
            self.p1_wz_close_src = config.get('p1', 'wz_close_src', fallback='relative')
            # W5p: keep the progress reward inside the zone (paper suppresses it there), so crossing carefully still pays
            self.p1_wz_keep_progress = config.getboolean('p1', 'wz_keep_progress', fallback=False)
            # P: evaluate the same zone on constant-velocity extrapolated states k=1..wz_horizon steps ahead too (0 = paper)
            self.p1_wz_horizon = config.getint('p1', 'wz_horizon', fallback=0)
            # PC: wz_zone=false drops the paper's instantaneous zone term, leaving only the predicted-collision term
            self.p1_wz_zone = config.getboolean('p1', 'wz_zone', fallback=True)
            # p1_pbrs: per-step discount used in the shaping term gamma*Phi(s') - Phi(s); 1.0 = undiscounted shaping
            self.p1_pbrs_gamma = config.getfloat('p1', 'pbrs_gamma', fallback=1.0)
            self.p1_phi_prev = 0.0
            self.p1_speed_gain = config.getfloat('p1', 'speed_gain')
            self.p1_warning_scale = config.getfloat('p1', 'warning_scale')
            self.p1_warning_offset = config.getfloat('p1', 'warning_offset')
            self.p1_progress_gain = config.getfloat('p1', 'progress_gain')
            self.p1_discomfort_gain = config.getfloat('p1', 'discomfort_gain')
            self.p1_r1_discomfort_gain = config.getfloat('p1', 'r1_discomfort_gain')
            self.p1_speed_range = tuple(map(float, config.get('p1', 'speed_range').split(',')))
            self.p1_groups = [tuple(map(float, group.split(','))) for group in config.get('p1', 'groups').split(';')]
            if self.reward_mode == 'p1_pwz':
                # iteration B: probabilistic space-time warning zone replacing eq.(11)
                self.pwz_weight = config.getfloat('p1', 'pwz_weight')
                self.pwz_sigma0 = config.getfloat('p1', 'pwz_sigma0')
                self.pwz_sigma_gain = config.getfloat('p1', 'pwz_sigma_gain')
                self.pwz_horizon = config.getint('p1', 'pwz_horizon')
                self.pwz_decay = config.getfloat('p1', 'pwz_decay')
        # limited perception (GenSafeNav: robot.sensor_range=5 on edge gap); unset = full crowd observed
        self.sensor_range = config.getfloat('robot', 'sensor_range', fallback=None)
        self.occlusion = config.getboolean('robot', 'occlusion', fallback=False)
        if self.reward_mode != 'legacy':
            self.sensor_range = None
        if self.config.get('humans', 'policy') == 'orca':
            self.case_capacity = {'train': np.iinfo(np.uint32).max - 2000, 'val': 1000, 'test': 1000}
            self.case_size = {'train': np.iinfo(np.uint32).max - 2000, 'val': config.getint('env', 'val_size'),
                              'test': config.getint('env', 'test_size')}
            self.train_val_sim = config.get('sim', 'train_val_sim')
            self.test_sim = config.get('sim', 'test_sim')
            self.square_width = config.getfloat('sim', 'square_width')
            self.circle_radius = config.getfloat('sim', 'circle_radius')
            # start radius drawn from [circle_radius, circle_radius + circle_band]; 0 keeps the original ring and RNG stream
            self.circle_band = config.getfloat('sim', 'circle_band', fallback=0)
            self.human_num = config.getint('sim', 'human_num')
            if self.reward_mode != 'legacy' and ({self.train_val_sim, self.test_sim} - {'circle_crossing', 'square_crossing'}):
                raise ValueError('P1 supports circle_crossing and square_crossing only')
        else:
            raise NotImplementedError
        self.case_counter = {'train': 0, 'test': 0, 'val': 0}
        # q1nav options; unset = original behaviour. p_yield: each human sees (yields to) the robot with this
        # probability, overriding robot.visible. human_speed: 'v' or 'lo,hi' -> v_pref ~ U(lo,hi) and ORCA prefers v_pref
        p_yield = config.get('sim', 'p_yield', fallback=None)
        self.p_yield = None if p_yield is None else float(p_yield)
        human_speed = config.get('sim', 'human_speed', fallback=None)
        speeds = None if human_speed is None else [float(v) for v in human_speed.split(',')]
        self.human_speed = None if speeds is None else (speeds[0], speeds[-1])  # '1.5' -> (1.5, 1.5)
        if self.p_yield is not None or self.human_speed is not None:
            logging.info('q1nav options: p_yield=%s human_speed=%s', self.p_yield, self.human_speed)

        logging.info('human number: {}'.format(self.human_num))
        if self.randomize_attributes:
            logging.info("Randomize human's radius and preferred speed")
        else:
            logging.info("Not randomize human's radius and preferred speed")
        logging.info('Training simulation: {}, test simulation: {}'.format(self.train_val_sim, self.test_sim))
        logging.info('Square width: {}, circle width: {}'.format(self.square_width, self.circle_radius))

    def set_robot(self, robot):
        self.robot = robot

    def generate_random_human_position(self, human_num, rule):
        """
        Generate human position according to certain rule
        Rule square_crossing: generate start/goal position at two sides of y-axis
        Rule circle_crossing: generate start position on a circle, goal position is at the opposite side

        :param human_num:
        :param rule:
        :return:
        """
        # initial min separation distance to avoid danger penalty at beginning
        if rule == 'square_crossing':
            self.humans = []
            for i in range(human_num):
                self.humans.append(self.generate_square_crossing_human())
        elif rule == 'circle_crossing':
            self.humans = []
            for i in range(human_num):
                self.humans.append(self.generate_circle_crossing_human())
        elif rule == 'mixed':
            # mix different raining simulation with certain distribution
            static_human_num = {0: 0.05, 1: 0.2, 2: 0.2, 3: 0.3, 4: 0.1, 5: 0.15}
            dynamic_human_num = {1: 0.3, 2: 0.3, 3: 0.2, 4: 0.1, 5: 0.1}
            static = True if np.random.random() < 0.2 else False
            prob = np.random.random()
            for key, value in sorted(static_human_num.items() if static else dynamic_human_num.items()):
                if prob - value <= 0:
                    human_num = key
                    break
                else:
                    prob -= value
            self.human_num = human_num
            self.humans = []
            if static:
                # randomly initialize static objects in a square of (width, height)
                width = 4
                height = 8
                if human_num == 0:
                    human = Human(self.config, 'humans')
                    human.set(0, -10, 0, -10, 0, 0, 0)
                    self.humans.append(human)
                for i in range(human_num):
                    human = Human(self.config, 'humans')
                    if np.random.random() > 0.5:
                        sign = -1
                    else:
                        sign = 1
                    while True:
                        px = np.random.random() * width * 0.5 * sign
                        py = (np.random.random() - 0.5) * height
                        collide = False
                        for agent in [self.robot] + self.humans:
                            if norm((px - agent.px, py - agent.py)) < human.radius + agent.radius + self.discomfort_dist:
                                collide = True
                                break
                        if not collide:
                            break
                    human.set(px, py, px, py, 0, 0, 0)
                    self.humans.append(human)
            else:
                # the first 2 two humans will be in the circle crossing scenarios
                # the rest humans will have a random starting and end position
                for i in range(human_num):
                    if i < 2:
                        human = self.generate_circle_crossing_human()
                    else:
                        human = self.generate_square_crossing_human()
                    self.humans.append(human)
        else:
            raise ValueError("Rule doesn't exist")

    def sample_human_attributes(self, human):
        if self.reward_mode == 'legacy':
            human.sample_random_attributes()
        else:
            # AMB-R1-04: equally likely age groups, uniformly sampled diameters and speed.
            group = np.random.randint(len(self.p1_groups))
            low, high, human.gait = self.p1_groups[group]
            human.radius = np.random.uniform(low, high) / 2
            human.v_pref = np.random.uniform(*self.p1_speed_range)

    def generate_circle_crossing_human(self):
        human = Human(self.config, 'humans')
        if self.randomize_attributes:
            self.sample_human_attributes(human)
        tries = 0
        while True:
            tries += 1
            # slow human (small noise) + crowded circle can make the original sampler loop forever; widen to original v_pref=1 noise
            noise = human.v_pref if tries <= 10000 else max(human.v_pref, 1.0)
            angle = np.random.random() * np.pi * 2
            # add some noise to simulate all the possible cases robot could meet with human
            px_noise = (np.random.random() - 0.5) * noise
            py_noise = (np.random.random() - 0.5) * noise
            radius = self.circle_radius + np.random.random() * self.circle_band if self.circle_band else self.circle_radius
            px = radius * np.cos(angle) + px_noise
            py = radius * np.sin(angle) + py_noise
            collide = False
            for agent in [self.robot] + self.humans:
                min_dist = human.radius + agent.radius + self.discomfort_dist
                if norm((px - agent.px, py - agent.py)) < min_dist or \
                        norm((px - agent.gx, py - agent.gy)) < min_dist:
                    collide = True
                    break
            if not collide:
                break
        human.set(px, py, -px, -py, 0, 0, 0)
        return human

    def generate_square_crossing_human(self):
        human = Human(self.config, 'humans')
        if self.randomize_attributes:
            self.sample_human_attributes(human)
        if np.random.random() > 0.5:
            sign = -1
        else:
            sign = 1
        while True:
            px = np.random.random() * self.square_width * 0.5 * sign
            py = (np.random.random() - 0.5) * self.square_width
            collide = False
            for agent in [self.robot] + self.humans:
                if norm((px - agent.px, py - agent.py)) < human.radius + agent.radius + self.discomfort_dist:
                    collide = True
                    break
            if not collide:
                break
        while True:
            gx = np.random.random() * self.square_width * 0.5 * -sign
            gy = (np.random.random() - 0.5) * self.square_width
            collide = False
            for agent in [self.robot] + self.humans:
                if norm((gx - agent.gx, gy - agent.gy)) < human.radius + agent.radius + self.discomfort_dist:
                    collide = True
                    break
            if not collide:
                break
        human.set(px, py, gx, gy, 0, 0, 0)
        return human

    def get_human_times(self):
        """
        Run the whole simulation to the end and compute the average time for human to reach goal.
        Once an agent reaches the goal, it stops moving and becomes an obstacle
        (doesn't need to take half responsibility to avoid collision).

        :return:
        """
        # centralized orca simulator for all humans
        if not self.robot.reached_destination():
            raise ValueError('Episode is not done yet')
        params = (10, 10, 5, 5)
        sim = rvo2.PyRVOSimulator(self.time_step, *params, 0.3, 1)
        sim.addAgent(self.robot.get_position(), *params, self.robot.radius, self.robot.v_pref,
                     self.robot.get_velocity())
        for human in self.humans:
            sim.addAgent(human.get_position(), *params, human.radius, human.v_pref, human.get_velocity())

        max_time = 1000
        while not all(self.human_times):
            for i, agent in enumerate([self.robot] + self.humans):
                vel_pref = np.array(agent.get_goal_position()) - np.array(agent.get_position())
                if norm(vel_pref) > 1:
                    vel_pref /= norm(vel_pref)
                sim.setAgentPrefVelocity(i, tuple(vel_pref))
            sim.doStep()
            self.global_time += self.time_step
            if self.global_time > max_time:
                logging.warning('Simulation cannot terminate!')
            for i, human in enumerate(self.humans):
                if self.human_times[i] == 0 and human.reached_destination():
                    self.human_times[i] = self.global_time

            # for visualization
            self.robot.set_position(sim.getAgentPosition(0))
            for i, human in enumerate(self.humans):
                human.set_position(sim.getAgentPosition(i + 1))
            self.states.append([self.robot.get_full_state(), [human.get_full_state() for human in self.humans]])

        del sim
        return self.human_times

    def reset(self, phase='test', test_case=None):
        """
        Set px, py, gx, gy, vx, vy, theta for robot and humans
        :return:
        """
        if self.robot is None:
            raise AttributeError('robot has to be set!')
        assert phase in ['train', 'val', 'test']
        if test_case is not None:
            self.case_counter[phase] = test_case
        self.global_time = 0
        self.p1_phi_prev = 0.0
        if phase == 'test':
            self.human_times = [0] * self.human_num
        else:
            self.human_times = [0] * (self.human_num if self.robot.policy.multiagent_training else 1)
        if not self.robot.policy.multiagent_training:
            self.train_val_sim = 'circle_crossing'

        if self.config.get('humans', 'policy') == 'trajnet':
            raise NotImplementedError
        else:
            counter_offset = {'train': self.case_capacity['val'] + self.case_capacity['test'],
                              'val': 0, 'test': self.case_capacity['val']}
            self.robot.set(0, -self.circle_radius, 0, self.circle_radius, 0, 0, np.pi / 2)
            if self.case_counter[phase] >= 0:
                np.random.seed(counter_offset[phase] + self.case_counter[phase])
                if phase in ['train', 'val']:
                    human_num = self.human_num if self.robot.policy.multiagent_training else 1
                    self.generate_random_human_position(human_num=human_num, rule=self.train_val_sim)
                else:
                    self.generate_random_human_position(human_num=self.human_num, rule=self.test_sim)
                if self.p_yield is not None or self.human_speed is not None:
                    self.apply_human_options(counter_offset[phase] + self.case_counter[phase])
                # case_counter is always between 0 and case_size[phase]
                self.case_counter[phase] = (self.case_counter[phase] + 1) % self.case_size[phase]
            else:
                assert phase == 'test'
                if self.case_counter[phase] == -1:
                    # for debugging purposes
                    self.human_num = 3
                    self.humans = [Human(self.config, 'humans') for _ in range(self.human_num)]
                    self.humans[0].set(0, -6, 0, 5, 0, 0, np.pi / 2)
                    self.humans[1].set(-5, -5, -5, 5, 0, 0, np.pi / 2)
                    self.humans[2].set(5, -5, 5, 5, 0, 0, np.pi / 2)
                else:
                    raise NotImplementedError

        for agent in [self.robot] + self.humans:
            agent.time_step = self.time_step
            agent.policy.time_step = self.time_step

        self.states = list()
        if hasattr(self.robot.policy, 'action_values'):
            self.action_values = list()
        if hasattr(self.robot.policy, 'get_attention_weights'):
            self.attention_weights = list()

        # get current observation
        if self.robot.sensor == 'coordinates':
            ob = self.observe([human.get_observable_state() for human in self.humans])
        elif self.robot.sensor == 'RGB':
            raise NotImplementedError

        return ob

    def apply_human_options(self, seed):
        # own stream, so start/goal placement (main np.random stream) is the same for every option value
        rng = np.random.default_rng([seed, 1])
        for human in self.humans:
            u_yield, u_speed = rng.random(2)
            if self.p_yield is not None:
                human.yields = bool(u_yield < self.p_yield)
            if self.human_speed is not None:
                lo, hi = self.human_speed
                human.v_pref = lo + u_speed * (hi - lo)
                human.policy.pref_speed = human.v_pref

    def observe(self, ob):
        # out-of-range humans become one static placeholder 6 m behind the robot (gap > range), keeping SARL's fixed crowd size
        if self.sensor_range is None:
            return ob
        r = self.robot; gx, gy = r.gx - r.px, r.gy - r.py; d = max(np.hypot(gx, gy), 1e-6)
        far = ObservableState(r.px - 6 * gx / d, r.py - 6 * gy / d, 0., 0., r.radius)
        dist = [np.hypot(o.px - r.px, o.py - r.py) for o in ob]
        seen = [dist[i] - o.radius - r.radius <= self.sensor_range for i, o in enumerate(ob)]
        if self.occlusion:
            # 2D lidar cannot see through people: hidden if the ray to a human's centre crosses a nearer human
            seen = [s and not any(dist[j] < dist[i] and point_to_segment_dist(r.px, r.py, o.px, o.py, q.px, q.py) < q.radius
                                  for j, q in enumerate(ob) if j != i) for i, (s, o) in enumerate(zip(seen, ob))]
        return [o if s else far for o, s in zip(ob, seen)]

    def p1_reward(self, dmin, distances, end_position, record=False):
        # AMB-R1-01: boundary gaps and discomfort before warning; AMB-R1-02: sector gate per eq.(10), heading = human velocity.
        if self.reward_mode == 'p1_pbrs':
            return self.p1_pbrs(dmin, distances, end_position, record)
        if dmin < self.discomfort_dist:
            gain = self.p1_r1_discomfort_gain if self.reward_mode == 'p1_r1' else self.p1_discomfort_gain
            return gain * (dmin - self.discomfort_dist) * self.time_step, Danger(dmin)  # AMB-R3-04
        if self.reward_mode == 'p1_r1':
            return 0, Nothing()
        if self.reward_mode == 'p1_pwz':
            return self.p1_progress(end_position) - self.pwz_weight * self.pwz_risk(end_position) * self.time_step, Nothing()
        warnings = self.p1_warnings(distances)
        if warnings:
            reward = min(warnings) * self.time_step  # AMB-R1-05, AMB-R3-04
            if record:
                self.p1_warning_reward = reward
            if self.p1_wz_keep_progress:
                reward += self.p1_progress(end_position)
            return reward, Nothing()
        return self.p1_progress(end_position), Nothing()

    def p1_pbrs(self, dmin, distances, end_position, record):
        """PBRS (Ng et al. 1999): the zone penalty that p1_wz pays every step becomes a potential Phi(s) <= 0, and the robot
        receives gamma*Phi(s') - Phi(s) instead. Same geometry and magnitude; the optimal policy of progress + discomfort +
        terminal rewards is unchanged, so this tests whether the zone helps by changing the objective or by guiding learning."""
        warnings = self.p1_warnings(distances)
        phi = min(warnings) * self.time_step if warnings else 0.0
        shaping = self.p1_pbrs_gamma * phi - self.p1_phi_prev
        if record:
            self.p1_phi_prev = phi
            if warnings:
                self.p1_warning_reward = phi
        if dmin < self.discomfort_dist:
            return self.p1_discomfort_gain * (dmin - self.discomfort_dist) * self.time_step + shaping, Danger(dmin)
        return self.p1_progress(end_position) + shaping, Nothing()

    def p1_warnings(self, distances):
        warnings = []
        for gap, human, rel in distances:
            hvx, hvy = rel if self.p1_wz_frame == 'relative' else (human.vx, human.vy)
            speed = np.hypot(hvx, hvy)
            rwz = self.p1_speed_gain * speed + human.gait
            # P1 eq.(10): circular sector of angle phi centred on the human's heading
            phi = 2.2 * np.pi * np.exp(-1.7 * speed) + 0.2 * np.pi

            def in_sector(dx, dy):  # (dx, dy) = robot position relative to the human
                if phi >= 2 * np.pi:
                    return True
                bearing = np.arctan2(dy, dx) - np.arctan2(hvy, hvx)
                return abs((bearing + np.pi) % (2 * np.pi) - np.pi) <= phi / 2

            if self.p1_wz_zone and in_sector(self.robot.px - human.px, self.robot.py - human.py) and gap <= rwz - human.radius:
                penalty = self.p1_warning_scale * np.exp(gap - rwz - human.radius) + self.p1_warning_offset
                if self.p1_wz_close_gain:
                    dx, dy = human.px - self.robot.px, human.py - self.robot.py
                    if self.p1_wz_close_src == 'robot':
                        rvx, rvy = human.vx - rel[0], human.vy - rel[1]
                        closing = (dx * rvx + dy * rvy) / max(np.hypot(dx, dy), 1e-6)  # >0 when the robot moves toward the human
                    else:
                        closing = -(dx * rel[0] + dy * rel[1]) / max(np.hypot(dx, dy), 1e-6)  # >0 when robot and human converge
                    penalty *= 1 + self.p1_wz_close_gain * max(closing, 0) / self.robot.v_pref
                warnings.append(penalty)
            for k in range(1, self.p1_wz_horizon + 1):
                # P: same zone test on the relative position k steps ahead if both keep this step's velocities
                dxk = human.px - self.robot.px + rel[0] * k * self.time_step
                dyk = human.py - self.robot.py + rel[1] * k * self.time_step
                gapk = np.hypot(dxk, dyk) - human.radius - self.robot.radius
                # only a predicted collision counts (any bearing: her sector cannot see a perpendicular crosser); the predicted zone itself
                # fires on ~50% of steps of successful R1 episodes (diag/iter-tests/cv_foresee_fp.txt), so it is not used
                if gapk <= 0:
                    warnings.append(self.p1_warning_scale * np.exp(gapk - rwz - human.radius) + self.p1_warning_offset)
        return warnings

    def pwz_risk(self, end_position):
        """Iteration B: max over a short horizon of the discounted probability that the robot (holding this step's
        velocity) and a constant-velocity human come within r_robot + r_human + gait (the paper's personal buffer).
        Position uncertainty grows with time and human speed; P uses the signed-distance Gaussian approximation."""
        start = np.array(self.robot.get_position())
        v = (end_position - start) / self.time_step
        risk = 0
        for human in self.humans:
            speed = np.hypot(human.vx, human.vy)
            rel = np.array([human.px, human.py]) - start
            rel_v = np.array([human.vx, human.vy]) - v
            reach = self.robot.radius + human.radius + human.gait
            for k in range(1, self.pwz_horizon + 1):
                t = k * self.time_step
                sigma = self.pwz_sigma0 + self.pwz_sigma_gain * speed * t
                p = 0.5 * (1 + erf((reach - norm(rel + rel_v * t)) / (sigma * np.sqrt(2))))
                risk = max(risk, self.pwz_decay ** k * p)
        return risk

    def p1_progress(self, end_position):
        # AMB-R1-03: continuous straight-line local goal in obstacle-free scenarios.
        start = np.array(self.robot.get_position())
        direction = np.array(self.robot.get_goal_position()) - start
        distance = norm(direction)
        local_goal = start if distance == 0 else start + direction * min(self.p1_lookahead / distance, 1)
        return self.p1_progress_gain * (norm(start - local_goal) - norm(end_position - local_goal))

    def onestep_lookahead(self, action):
        return self.step(action, update=False)

    def step(self, action, update=True):
        """
        Compute actions for all agents, detect collision, update environment and return (ob, reward, done, info)

        """
        if update:
            self.p1_warning_reward = None
        human_actions = self.step_human_actions()

        # collision detection
        dmin = float('inf')
        collision = False
        distances = []
        rel = []
        for human in self.humans:
            px = human.px - self.robot.px
            py = human.py - self.robot.py
            if self.robot.kinematics == 'holonomic':
                vx = human.vx - action.vx
                vy = human.vy - action.vy
            else:
                vx = human.vx - action.v * np.cos(action.r + self.robot.theta)
                vy = human.vy - action.v * np.sin(action.r + self.robot.theta)
            ex = px + vx * self.time_step
            ey = py + vy * self.time_step
            rel.append((px, py, ex, ey, vx, vy))
        # same values as point_to_segment_dist(px, py, ex, ey, 0, 0) per human, in one vectorised call
        seg_dists = segment_origin_dists(*np.array(rel, dtype=float)[:, :4].T) if rel else []
        for i, human in enumerate(self.humans):
            px, py, ex, ey, vx, vy = rel[i]
            # closest distance between boundaries of two agents
            closest_dist = seg_dists[i] - human.radius - self.robot.radius
            distances.append((closest_dist, human, (vx, vy)))
            if closest_dist < 0:
                collision = True
                # logging.debug("Collision: distance between robot and p{} is {:.2E}".format(i, closest_dist))
                break
            elif closest_dist < dmin:
                dmin = closest_dist

        # collision detection between humans
        human_num = len(self.humans) if logging.getLogger().isEnabledFor(logging.DEBUG) else 0  # debug log only
        for i in range(human_num):
            for j in range(i + 1, human_num):
                dx = self.humans[i].px - self.humans[j].px
                dy = self.humans[i].py - self.humans[j].py
                dist = (dx ** 2 + dy ** 2) ** (1 / 2) - self.humans[i].radius - self.humans[j].radius
                if dist < 0:
                    # detect collision but don't take humans' collision into account
                    logging.debug('Collision happens between humans in step()')

        # check if reaching the goal
        end_position = np.array(self.robot.compute_position(action, self.time_step))
        reaching_goal = norm(end_position - np.array(self.robot.get_goal_position())) < self.robot.radius

        if self.global_time >= self.time_limit - 1:
            reward = 0
            done = True
            info = Timeout()
        elif collision:
            reward = self.collision_penalty
            done = True
            info = Collision()
        elif reaching_goal:
            reward = self.success_reward
            done = True
            info = ReachGoal()
        elif self.reward_mode == 'p1_c':
            reward, done = self.p1_progress(end_position), False
            info = Danger(dmin) if dmin < self.discomfort_dist else Nothing()
        elif self.reward_mode != 'legacy':
            reward, info = self.p1_reward(dmin, distances, end_position, record=update)
            done = False
        elif dmin < self.discomfort_dist:
            # only penalize agent for getting too close if it's visible
            # adjust the reward based on FPS
            reward = (dmin - self.discomfort_dist) * self.discomfort_penalty_factor * self.time_step
            done = False
            info = Danger(dmin)
        else:
            reward = 0
            done = False
            info = Nothing()
        if done and self.reward_mode == 'p1_pbrs':
            reward -= self.p1_phi_prev  # Phi(terminal) = 0 keeps the shaping telescoping exact

        if self.reward_mode == 'p1_c':
            # iteration C cost: 1 for a collision, discomfort, or the paper's warning-zone intrusion (eq.10 geometry)
            self.last_cost = 0 if isinstance(info, (Timeout, ReachGoal)) else \
                int(collision or dmin < self.discomfort_dist or bool(self.p1_warnings(distances)))
        if update:
            # store state, action value and attention weights
            self.states.append([self.robot.get_full_state(), [human.get_full_state() for human in self.humans]])
            if hasattr(self.robot.policy, 'action_values'):
                self.action_values.append(self.robot.policy.action_values)
            if hasattr(self.robot.policy, 'get_attention_weights'):
                self.attention_weights.append(self.robot.policy.get_attention_weights())

            # update all agents
            self.robot.step(action)
            for i, human_action in enumerate(human_actions):
                self.humans[i].step(human_action)
            self.global_time += self.time_step
            for i, human in enumerate(self.humans):
                # only record the first time the human reaches the goal
                if self.human_times[i] == 0 and human.reached_destination():
                    self.human_times[i] = self.global_time
                # continuous crowd (as CrowdNav++/DS-RNN end_goal_changing; port of p2 human_goal_reassign): new goal on arrival
                if self.human_goal_reassign and human.reached_destination():
                    angle = np.random.random() * np.pi * 2
                    human.gx, human.gy = self.circle_radius * np.cos(angle), self.circle_radius * np.sin(angle)

            # compute the observation
            if self.robot.sensor == 'coordinates':
                ob = self.observe([human.get_observable_state() for human in self.humans])
            elif self.robot.sensor == 'RGB':
                raise NotImplementedError
        else:
            if self.robot.sensor == 'coordinates':
                if self._lookahead_ob is None:
                    self._lookahead_ob = self.observe([human.get_next_observable_state(action)
                                                       for human, action in zip(self.humans, human_actions)])
                ob = list(self._lookahead_ob)
            elif self.robot.sensor == 'RGB':
                raise NotImplementedError

        return ob, reward, done, info

    def lookahead_all(self, actions):
        """[onestep_lookahead(a) for a in actions] with the same results; the robot-human check runs over
        actions x humans in one numpy pass. Only p1_r1 (its reward reads dmin alone); other modes use the loop."""
        r = self.robot
        if self.reward_mode != 'p1_r1' or r.sensor != 'coordinates' or not self.humans or \
                logging.getLogger().isEnabledFor(logging.DEBUG):
            return [self.onestep_lookahead(a) for a in actions]
        human_actions = self.step_human_actions()
        if self._lookahead_ob is None:
            self._lookahead_ob = self.observe([human.get_next_observable_state(action)
                                               for human, action in zip(self.humans, human_actions)])
        n = len(self.humans)
        hpx = np.array([h.px for h in self.humans]) - r.px
        hpy = np.array([h.py for h in self.humans]) - r.py
        if r.kinematics == 'holonomic':
            avx = np.array([a.vx for a in actions])
            avy = np.array([a.vy for a in actions])
        else:
            avx = np.array([a.v * np.cos(a.r + r.theta) for a in actions])
            avy = np.array([a.v * np.sin(a.r + r.theta) for a in actions])
        vx = np.array([h.vx for h in self.humans])[None, :] - avx[:, None]
        vy = np.array([h.vy for h in self.humans])[None, :] - avy[:, None]
        px, py = np.broadcast_to(hpx, vx.shape), np.broadcast_to(hpy, vy.shape)
        ex = px + vx * self.time_step
        ey = py + vy * self.time_step
        closest = segment_origin_dists(px.ravel(), py.ravel(), ex.ravel(), ey.ravel()).reshape(vx.shape) \
            - np.array([h.radius for h in self.humans]) - r.radius
        out = []
        for k, action in enumerate(actions):
            neg = np.flatnonzero(closest[k] < 0)
            collision = neg.size > 0
            f = neg[0] if collision else n  # step() stops at the first colliding human
            dmin = closest[k][:f].min() if f else float('inf')
            end_position = np.array(r.compute_position(action, self.time_step))
            reaching_goal = norm(end_position - np.array(r.get_goal_position())) < r.radius
            if self.global_time >= self.time_limit - 1:
                reward, done, info = 0, True, Timeout()
            elif collision:
                reward, done, info = self.collision_penalty, True, Collision()
            elif reaching_goal:
                reward, done, info = self.success_reward, True, ReachGoal()
            else:
                (reward, info), done = self.p1_reward(dmin, None, end_position), False
            out.append((list(self._lookahead_ob), reward, done, info))
        return out

    def step_human_actions(self):
        # human actions depend only on the pre-step state, not on the robot action, so the lookaheads of one step share them
        r = self.robot
        key = (r.visible, r.px, r.py, r.vx, r.vy, r.radius,
               tuple((h.px, h.py, h.vx, h.vy, h.gx, h.gy, h.radius, h.v_pref, h.theta) for h in self.humans))
        if getattr(self, '_human_actions_key', None) != key:
            human_actions = []
            for human in self.humans:
                # observation for humans is always coordinates
                ob = [other_human.get_observable_state() for other_human in self.humans if other_human != human]
                sees_robot = self.robot.visible if self.p_yield is None else human.yields
                if sees_robot:
                    ob += [self.robot.get_observable_state()]
                human_actions.append(human.act(ob))
            self._human_actions_key, self._human_actions = key, human_actions
            self._lookahead_ob = None  # lookahead observation depends only on the pre-step state, shared like the actions
        return self._human_actions

    def render(self, mode='human', output_file=None):
        from matplotlib import animation
        import matplotlib.pyplot as plt
        plt.rcParams['animation.ffmpeg_path'] = '/usr/bin/ffmpeg'

        x_offset = 0.11
        y_offset = 0.11
        cmap = plt.cm.get_cmap('hsv', 10)
        robot_color = 'yellow'
        goal_color = 'red'
        arrow_color = 'red'
        arrow_style = patches.ArrowStyle("->", head_length=4, head_width=2)

        if mode == 'human':
            fig, ax = plt.subplots(figsize=(7, 7))
            ax.set_xlim(-4, 4)
            ax.set_ylim(-4, 4)
            for human in self.humans:
                human_circle = plt.Circle(human.get_position(), human.radius, fill=False, color='b')
                ax.add_artist(human_circle)
            ax.add_artist(plt.Circle(self.robot.get_position(), self.robot.radius, fill=True, color='r'))
            plt.show()
        elif mode == 'traj':
            fig, ax = plt.subplots(figsize=(7, 7))
            ax.tick_params(labelsize=16)
            ax.set_xlim(-5, 5)
            ax.set_ylim(-5, 5)
            ax.set_xlabel('x(m)', fontsize=16)
            ax.set_ylabel('y(m)', fontsize=16)

            robot_positions = [self.states[i][0].position for i in range(len(self.states))]
            human_positions = [[self.states[i][1][j].position for j in range(len(self.humans))]
                               for i in range(len(self.states))]
            for k in range(len(self.states)):
                if k % 4 == 0 or k == len(self.states) - 1:
                    robot = plt.Circle(robot_positions[k], self.robot.radius, fill=True, color=robot_color)
                    humans = [plt.Circle(human_positions[k][i], self.humans[i].radius, fill=False, color=cmap(i))
                              for i in range(len(self.humans))]
                    ax.add_artist(robot)
                    for human in humans:
                        ax.add_artist(human)
                # add time annotation
                global_time = k * self.time_step
                if global_time % 4 == 0 or k == len(self.states) - 1:
                    agents = humans + [robot]
                    times = [plt.text(agents[i].center[0] - x_offset, agents[i].center[1] - y_offset,
                                      '{:.1f}'.format(global_time),
                                      color='black', fontsize=14) for i in range(self.human_num + 1)]
                    for time in times:
                        ax.add_artist(time)
                if k != 0:
                    nav_direction = plt.Line2D((self.states[k - 1][0].px, self.states[k][0].px),
                                               (self.states[k - 1][0].py, self.states[k][0].py),
                                               color=robot_color, ls='solid')
                    human_directions = [plt.Line2D((self.states[k - 1][1][i].px, self.states[k][1][i].px),
                                                   (self.states[k - 1][1][i].py, self.states[k][1][i].py),
                                                   color=cmap(i), ls='solid')
                                        for i in range(self.human_num)]
                    ax.add_artist(nav_direction)
                    for human_direction in human_directions:
                        ax.add_artist(human_direction)
            plt.legend([robot], ['Robot'], fontsize=16)
            plt.show()
        elif mode == 'video':
            fig, ax = plt.subplots(figsize=(7, 7))
            ax.tick_params(labelsize=16)
            ax.set_xlim(-6, 6)
            ax.set_ylim(-6, 6)
            ax.set_xlabel('x(m)', fontsize=16)
            ax.set_ylabel('y(m)', fontsize=16)

            # add robot and its goal
            robot_positions = [state[0].position for state in self.states]
            goal = mlines.Line2D([0], [4], color=goal_color, marker='*', linestyle='None', markersize=15, label='Goal')
            robot = plt.Circle(robot_positions[0], self.robot.radius, fill=True, color=robot_color)
            ax.add_artist(robot)
            ax.add_artist(goal)
            plt.legend([robot, goal], ['Robot', 'Goal'], fontsize=16)

            # add humans and their numbers
            human_positions = [[state[1][j].position for j in range(len(self.humans))] for state in self.states]
            humans = [plt.Circle(human_positions[0][i], self.humans[i].radius, fill=False)
                      for i in range(len(self.humans))]
            human_numbers = [plt.text(humans[i].center[0] - x_offset, humans[i].center[1] - y_offset, str(i),
                                      color='black', fontsize=12) for i in range(len(self.humans))]
            for i, human in enumerate(humans):
                ax.add_artist(human)
                ax.add_artist(human_numbers[i])

            # add time annotation
            time = plt.text(-1, 5, 'Time: {}'.format(0), fontsize=16)
            ax.add_artist(time)

            # compute attention scores
            if self.attention_weights is not None:
                attention_scores = [
                    plt.text(-5.5, 5 - 0.5 * i, 'Human {}: {:.2f}'.format(i + 1, self.attention_weights[0][i]),
                             fontsize=16) for i in range(len(self.humans))]

            # compute orientation in each step and use arrow to show the direction
            radius = self.robot.radius
            if self.robot.kinematics == 'unicycle':
                orientation = [((state[0].px, state[0].py), (state[0].px + radius * np.cos(state[0].theta),
                                                             state[0].py + radius * np.sin(state[0].theta))) for state
                               in self.states]
                orientations = [orientation]
            else:
                orientations = []
                for i in range(self.human_num + 1):
                    orientation = []
                    for state in self.states:
                        if i == 0:
                            agent_state = state[0]
                        else:
                            agent_state = state[1][i - 1]
                        theta = np.arctan2(agent_state.vy, agent_state.vx)
                        orientation.append(((agent_state.px, agent_state.py), (agent_state.px + radius * np.cos(theta),
                                             agent_state.py + radius * np.sin(theta))))
                    orientations.append(orientation)
            arrows = [patches.FancyArrowPatch(*orientation[0], color=arrow_color, arrowstyle=arrow_style)
                      for orientation in orientations]
            for arrow in arrows:
                ax.add_artist(arrow)
            global_step = 0

            def update(frame_num):
                nonlocal global_step
                nonlocal arrows
                global_step = frame_num
                robot.center = robot_positions[frame_num]
                for i, human in enumerate(humans):
                    human.center = human_positions[frame_num][i]
                    human_numbers[i].set_position((human.center[0] - x_offset, human.center[1] - y_offset))
                    for arrow in arrows:
                        arrow.remove()
                    arrows = [patches.FancyArrowPatch(*orientation[frame_num], color=arrow_color,
                                                      arrowstyle=arrow_style) for orientation in orientations]
                    for arrow in arrows:
                        ax.add_artist(arrow)
                    if self.attention_weights is not None:
                        human.set_color(str(self.attention_weights[frame_num][i]))
                        attention_scores[i].set_text('human {}: {:.2f}'.format(i, self.attention_weights[frame_num][i]))

                time.set_text('Time: {:.2f}'.format(frame_num * self.time_step))

            def plot_value_heatmap():
                assert self.robot.kinematics == 'holonomic'
                for agent in [self.states[global_step][0]] + self.states[global_step][1]:
                    print(('{:.4f}, ' * 6 + '{:.4f}').format(agent.px, agent.py, agent.gx, agent.gy,
                                                             agent.vx, agent.vy, agent.theta))
                # when any key is pressed draw the action value plot
                fig, axis = plt.subplots()
                speeds = [0] + self.robot.policy.speeds
                rotations = self.robot.policy.rotations + [np.pi * 2]
                r, th = np.meshgrid(speeds, rotations)
                z = np.array(self.action_values[global_step % len(self.states)][1:])
                z = (z - np.min(z)) / (np.max(z) - np.min(z))
                z = np.reshape(z, (16, 5))
                polar = plt.subplot(projection="polar")
                polar.tick_params(labelsize=16)
                mesh = plt.pcolormesh(th, r, z, vmin=0, vmax=1)
                plt.plot(rotations, r, color='k', ls='none')
                plt.grid()
                cbaxes = fig.add_axes([0.85, 0.1, 0.03, 0.8])
                cbar = plt.colorbar(mesh, cax=cbaxes)
                cbar.ax.tick_params(labelsize=16)
                plt.show()

            def on_click(event):
                anim.running ^= True
                if anim.running:
                    anim.event_source.stop()
                    if hasattr(self.robot.policy, 'action_values'):
                        plot_value_heatmap()
                else:
                    anim.event_source.start()

            fig.canvas.mpl_connect('key_press_event', on_click)
            anim = animation.FuncAnimation(fig, update, frames=len(self.states), interval=self.time_step * 1000)
            anim.running = True

            if output_file is not None:
                ffmpeg_writer = animation.writers['ffmpeg']
                writer = ffmpeg_writer(fps=8, metadata=dict(artist='Me'), bitrate=1800)
                anim.save(output_file, writer=writer)
            else:
                plt.show()
        else:
            raise NotImplementedError
