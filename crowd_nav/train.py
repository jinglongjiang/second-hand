import sys
import logging
import argparse
import configparser
import os
import shutil
import random
import numpy as np
import torch
from crowd_sim.envs.crowd_sim import CrowdSim
from crowd_sim.envs.utils.robot import Robot
from crowd_nav.utils.trainer import Trainer
from crowd_nav.utils.memory import ReplayMemory
from crowd_nav.utils.explorer import Explorer
from crowd_nav.policy.policy_factory import policy_factory


def main():
    parser = argparse.ArgumentParser('Parse configuration file')
    parser.add_argument('--env_config', type=str, default='configs/env.config')
    parser.add_argument('--policy', type=str, default='cadrl')
    parser.add_argument('--policy_config', type=str, default='configs/policy.config')
    parser.add_argument('--train_config', type=str, default='configs/train.config')
    parser.add_argument('--output_dir', type=str, default='data/output')
    parser.add_argument('--weights', type=str)
    parser.add_argument('--resume', default=False, action='store_true')
    parser.add_argument('--gpu', default=False, action='store_true')
    parser.add_argument('--debug', default=False, action='store_true')
    parser.add_argument('--seed', type=int, required=True)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # configure paths
    make_new_dir = True
    if os.path.exists(args.output_dir):
        key = input('Output directory already exists! Overwrite the folder? (y/n)')
        if key == 'y' and not args.resume:
            shutil.rmtree(args.output_dir)
        else:
            make_new_dir = False
            args.env_config = os.path.join(args.output_dir, os.path.basename(args.env_config))
            args.policy_config = os.path.join(args.output_dir, os.path.basename(args.policy_config))
            args.train_config = os.path.join(args.output_dir, os.path.basename(args.train_config))
    if make_new_dir:
        os.makedirs(args.output_dir)
        shutil.copy(args.env_config, args.output_dir)
        shutil.copy(args.policy_config, args.output_dir)
        shutil.copy(args.train_config, args.output_dir)
    log_file = os.path.join(args.output_dir, 'output.log')
    il_weight_file = os.path.join(args.output_dir, 'il_model.pth')
    rl_weight_file = os.path.join(args.output_dir, 'rl_model.pth')

    # configure logging
    mode = 'a' if args.resume else 'w'
    file_handler = logging.FileHandler(log_file, mode=mode)
    stdout_handler = logging.StreamHandler(sys.stdout)
    level = logging.INFO if not args.debug else logging.DEBUG
    logging.basicConfig(level=level, handlers=[stdout_handler, file_handler],
                        format='%(asctime)s, %(levelname)s: %(message)s', datefmt="%Y-%m-%d %H:%M:%S")
    logging.info('Source manifest SHA256: %s; seed: %d', os.getenv('Q1_SOURCE_SHA256', 'unrecorded'), args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() and args.gpu else "cpu")
    logging.info('Using device: %s', device)

    # configure policy
    policy = policy_factory[args.policy]()
    if not policy.trainable:
        parser.error('Policy has to be trainable')
    if args.policy_config is None:
        parser.error('Policy config has to be specified for a trainable network')
    policy_config = configparser.RawConfigParser()
    policy_config.read(args.policy_config)
    tm_config = configparser.RawConfigParser()
    tm_config.read(args.env_config)
    policy.time_feat = tm_config.getboolean('tm', 'time_feat', fallback=False)  # input_dim needs it before configure
    policy.cpa_feat = tm_config.getboolean('tm', 'cpa_feat', fallback=False)
    policy.configure(policy_config)
    policy.set_device(device)

    # configure environment
    env_config = configparser.RawConfigParser()
    env_config.read(args.env_config)
    env = CrowdSim()  # Same unwrapped environment as p0_eval.py on both Gym versions.
    env.configure(env_config)
    robot = Robot(env_config, 'robot')
    env.set_robot(robot)

    # read training parameters
    if args.train_config is None:
        parser.error('Train config has to be specified for a trainable network')
    train_config = configparser.RawConfigParser()
    train_config.read(args.train_config)
    rl_learning_rate = train_config.getfloat('train', 'rl_learning_rate')
    train_batches = train_config.getint('train', 'train_batches')
    train_episodes = train_config.getint('train', 'train_episodes')
    sample_episodes = train_config.getint('train', 'sample_episodes')
    update_interval = train_config.getint('train', 'update_interval', fallback=1)
    if update_interval < 1 or (update_interval != 1 and sample_episodes != 1):
        raise ValueError('update_interval must be positive; intervals above 1 require sample_episodes=1')
    target_update_interval = train_config.getint('train', 'target_update_interval')
    evaluation_interval = train_config.getint('train', 'evaluation_interval')
    capacity = train_config.getint('train', 'capacity')
    epsilon_start = train_config.getfloat('train', 'epsilon_start')
    epsilon_end = train_config.getfloat('train', 'epsilon_end')
    epsilon_decay = train_config.getfloat('train', 'epsilon_decay')
    checkpoint_interval = train_config.getint('train', 'checkpoint_interval')

    # configure trainer and explorer
    memory = ReplayMemory(capacity)
    model = policy.get_model()
    batch_size = train_config.getint('trainer', 'batch_size')
    trainer = Trainer(model, memory, device, batch_size)
    explorer = Explorer(env, robot, device, memory, policy.gamma, target_policy=policy)
    explorer.timeout_memory = env_config.getboolean('tm', 'timeout_memory', fallback=False)
    explorer.timeout_relabel = env_config.getboolean('tm', 'timeout_relabel', fallback=False)
    timeout_resample = env_config.getboolean('tm', 'timeout_resample', fallback=False)
    explorer.timeout_penalty = env_config.getfloat('tm', 'timeout_penalty', fallback=0)
    explorer.timeout_bootstrap = env_config.getboolean('tm', 'timeout_bootstrap', fallback=False)
    assert explorer.timeout_memory or not explorer.timeout_bootstrap
    logging.info('timeout_bootstrap=%s', explorer.timeout_bootstrap)
    assert explorer.timeout_penalty >= 0 and (explorer.timeout_memory or not explorer.timeout_penalty)
    logging.info('timeout_penalty=%s', explorer.timeout_penalty)
    explorer.return_target = env_config.get('tm', 'return_target', fallback=None)
    demo_keep = env_config.getfloat('tm', 'demo_keep', fallback=0)
    assert explorer.return_target in (None, 'bound', 'mc') and 0 <= demo_keep < 1
    # shortcut: a timeout episode's return is truncated, so return targets are not defined for stored timeouts yet
    assert not (explorer.return_target and (explorer.timeout_memory or explorer.timeout_relabel))
    assert not (demo_keep and (args.resume or os.path.exists(il_weight_file))), 'demo_keep needs the IL episodes in memory'
    logging.info('return_target=%s demo_keep=%s', explorer.return_target, demo_keep)
    assert not (timeout_resample and (explorer.timeout_memory or explorer.timeout_relabel or sample_episodes != 1))
    logging.info("timeout_memory=%s timeout_relabel=%s timeout_resample=%s time_feat=%s cpa_feat=%s", explorer.timeout_memory, explorer.timeout_relabel, timeout_resample, policy.time_feat, policy.cpa_feat)
    risk = None
    if env_config.getboolean('risk', 'enabled', fallback=False):
        from crowd_nav.utils.risk import RiskModule
        risk = RiskModule(policy.input_dim(), env_config.getint('risk', 'k', fallback=2), env_config.getfloat('risk', 'lam'),
                          env_config.getint('risk', 'capacity', fallback=200000), env_config.getfloat('risk', 'lr', fallback=0.001),
                          env_config.getint('risk', 'batch_size', fallback=100), device,
                          geo_dist=env_config.getfloat('risk', 'geo_dist', fallback=None))
        risk_batches = env_config.getint('risk', 'batches', fallback=20)
        risk_il_batches = env_config.getint('risk', 'il_batches', fallback=200)
        policy.risk, policy.risk_pen = risk, []
        explorer.risk = risk
        logging.info('Learned risk on: K=%d lam=%.4f geo_dist=%s', risk.k, risk.lam, risk.geo_dist)

    def train_risk(tag, n):
        loss, pos = risk.train(n)
        logging.info('%s risk loss %s, positives in buffer %d/%d', tag, 'n/a' if loss is None else '%.5f' % loss, pos, len(risk.buf))
    policy.set_env(env)  # X3: transform() needs the env's warning-zone parameters already during imitation learning

    # imitation learning
    new_il = False
    if args.resume:
        if not os.path.exists(rl_weight_file):
            logging.error('RL weights does not exist')
        model.load_state_dict(torch.load(rl_weight_file))
        rl_weight_file = os.path.join(args.output_dir, 'resumed_rl_model.pth')
        logging.info('Load reinforcement learning trained weights. Resume training')
    elif os.path.exists(il_weight_file):
        model.load_state_dict(torch.load(il_weight_file))
        logging.info('Load imitation learning trained weights.')
    else:
        il_episodes = train_config.getint('imitation_learning', 'il_episodes')
        il_policy = train_config.get('imitation_learning', 'il_policy')
        il_epochs = train_config.getint('imitation_learning', 'il_epochs')
        il_learning_rate = train_config.getfloat('imitation_learning', 'il_learning_rate')
        trainer.set_learning_rate(il_learning_rate)
        if robot.visible:
            safety_space = 0
        else:
            safety_space = train_config.getfloat('imitation_learning', 'safety_space')
        il_policy = policy_factory[il_policy]()
        il_policy.multiagent_training = policy.multiagent_training
        il_policy.safety_space = safety_space
        robot.set_policy(il_policy)
        explorer.run_k_episodes(il_episodes, 'train', update_memory=True, imitation_learning=True)
        il_init = train_config.get('imitation_learning', 'il_init', fallback=None)
        if il_init:  # IL-swap diagnosis: same ORCA demo memory, IL weights taken from another run instead of fitting
            model.load_state_dict(torch.load(il_init))
            logging.info('IL weights loaded from %s instead of fitting', il_init)
        else:
            trainer.optimize_epoch(il_epochs)
        if risk is not None:
            train_risk('IL', risk_il_batches)
        new_il = True
    if demo_keep:
        # [ra] demo_keep: this share of the replay stays ORCA demonstrations for the whole RL phase
        assert memory.is_full()
        memory.protected = memory.position = int(capacity * demo_keep)
    explorer.update_target_model(model)
    if new_il:
        # ReactPlan fits its reaction model during the first target sync.
        torch.save(model.state_dict(), il_weight_file)
        logging.info('Finish imitation learning. Weights saved.')
        logging.info('Experience set size: %d/%d', len(memory), memory.capacity)

    # reinforcement learning
    policy.set_env(env)
    robot.set_policy(policy)
    robot.print_info()
    trainer.set_learning_rate(rl_learning_rate)
    # fill the memory pool with some RL experience
    if args.resume:
        robot.policy.set_epsilon(epsilon_end)
        explorer.run_k_episodes(100, 'train', update_memory=True, episode=0)
        logging.info('Experience set size: %d/%d', len(memory), memory.capacity)
    episode = 0
    while episode < train_episodes:
        if args.resume:
            epsilon = epsilon_end
        else:
            if episode < epsilon_decay:
                epsilon = epsilon_start + (epsilon_end - epsilon_start) / epsilon_decay * episode
            else:
                epsilon = epsilon_end
        robot.policy.set_epsilon(epsilon)

        # evaluate the model
        if episode % evaluation_interval == 0:
            explorer.run_k_episodes(env.case_size['val'], 'val', episode=episode)
            if explorer.return_target:
                logging.info('return_target: episode return above TD target in %d/%d stored RL steps', explorer.ra_hit, explorer.ra_n)

        # sample k episodes into memory and optimize over the generated memory
        position = memory.position
        explorer.run_k_episodes(sample_episodes, 'train', update_memory=True, episode=episode)
        # [tm] timeout_resample: replay-turnover control for timeout_memory - a discarded timeout episode is
        # replaced by the next stored (success/collision) one, so every RL round stores one episode
        resample = 0
        while timeout_resample and memory.position == position and resample < 20:
            explorer.run_k_episodes(sample_episodes, 'train', update_memory=True, episode=episode)
            resample += 1
        if hasattr(policy, 'update_lambda'):
            # iteration C: dual ascent on this episode's cost count
            for episode_cost in explorer.episode_costs:
                policy.update_lambda(episode_cost)
        episode += 1
        if episode % update_interval == 0:  # AMB-R1-08
            loss = trainer.optimize_batch(train_batches)
            logging.info('RL update episode %d, batches %d, loss %.8g', episode, train_batches, loss)
            if risk is not None:
                train_risk('RL episode %d' % episode, risk_batches)
                if policy.risk_pen:
                    logging.info('risk lookahead penalty lam*p: n=%d min/mean/max %.4f/%.4f/%.4f', len(policy.risk_pen),
                                 min(policy.risk_pen), sum(policy.risk_pen) / len(policy.risk_pen), max(policy.risk_pen))
                    policy.risk_pen.clear()
            if hasattr(policy, 'update_lambda'):
                logging.info('C-SARL lambda %.5f, episode cost %s', policy.model.lam.item(), explorer.episode_costs)

        if episode % target_update_interval == 0:
            explorer.update_target_model(model)

        if episode != 0 and episode % checkpoint_interval == 0:
            torch.save(model.state_dict(), rl_weight_file)
            snap_dir = args.output_dir + '-snap'
            os.makedirs(snap_dir, exist_ok=True)
            snap = os.path.join(snap_dir, 'e%d.pth' % episode)
            torch.save(model.state_dict(), snap + '.tmp')
            os.replace(snap + '.tmp', snap)
            logging.info('Snapshot episode %d: %s', episode, snap)

    # final test
    explorer.run_k_episodes(env.case_size['test'], 'test', episode=episode)


if __name__ == '__main__':
    main()
