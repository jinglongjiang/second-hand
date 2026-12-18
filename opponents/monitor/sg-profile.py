"""Run from opponents with q1opp_local/bin/python -B ../codex/sg-profile.py. No training entry or parameter updates."""
import cProfile, pstats, sys, hashlib
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import train_opp as t
import torch
from sg_sim.envs.utils import info
from sg_nav.utils.explorer import Explorer
from sg_nav.utils.memory import ReplayMemory
from sg_nav.utils.trainer import TSRLTrainer
from sg_nav.policy.policy_factory import policy_factory
from sg_nav.policy.reward_estimate import Reward_Estimator

root = Path('train/sgd3qn_s42')
weights = root / 'rl_model_0.pth'
assert hashlib.sha256(weights.read_bytes()).hexdigest().startswith('5bdb51f12f53e1e6')
assert torch.get_num_threads() == 1
torch.manual_seed(42)
cfg = t.eo.load_config_module(root/'config.py')
pc, ec, tc = cfg.PolicyConfig(), cfg.EnvConfig(), cfg.TrainConfig()
ec.sim.human_num = 20
p = policy_factory[pc.name]()
device = t.eo.CPU
p.configure(pc,device)
p.set_device(device)
original = torch.load(weights, map_location=device, weights_only=True)
p.load_state_dict(original)
env = t.OppEnv('sgd3qn',info,0)
env.configure(ec)
robot = t.make_robot_class('sgd3qn')(ec,'robot')
robot.time_step = env.time_step
env.set_robot(robot)
p.reward_estimator = Reward_Estimator()
p.reward_estimator.configure(ec)
p.set_env(env)
robot.set_policy(p)
p.set_epsilon(0.45)
env.case_counter['train'] = 500
mem = ReplayMemory(tc.train.capacity)
writer = t._NoWriter()
ex = Explorer(env,robot,device,writer,mem,p.gamma,p)
pr = cProfile.Profile()
print('torch',torch.__version__, 'profile rollout', pr.runcall(ex.run_k_episodes,1,'train',True,episode=500))
print('steps',len(mem), 'humans', len(env.humans))
assert len(mem) and len(env.humans)==20
# Repeat the same transitions for mature replay shapes only. Neither replay nor optimizer was saved.
mem.memory = (mem.memory * (5100//len(mem)+1))[:5100]
tr = TSRLTrainer(p.get_model(),p.state_predictor,mem,device,p,writer,tc.trainer.batch_size,
                 tc.trainer.optimizer,20,tc.train.reduce_sp_update_frequency,tc.train.freeze_state_predictor,
                 tc.train.detach_state_predictor,pc.model_predictive_rl.share_graph_model)
tr.update_target_model(p.get_model())
class Probe:
    def __init__(self, model):
        self.zero_grad = model.zero_grad
        self.skipped = 0
    def step(self):
        self.skipped += 1
tr.v_optimizer, tr.s_optimizer = Probe(p.get_model()), Probe(p.state_predictor)
counts = [0,0]
estimate = p.reward_estimator.estimate_reward_on_predictor
def observe(*args):
    reward, result = estimate(*args)
    counts[0] += isinstance(result, (info.Collision,info.ReachGoal))
    return reward,result
p.reward_estimator.estimate_reward_on_predictor = observe
simulate = p.generate_simulated_trajectory
def record(*args):
    output = simulate(*args)
    counts[1] += int(output[2].sum())
    return output
p.generate_simulated_trajectory = record
pr.runcall(tr.optimize_batch, tc.train.train_batches, 500)
assert (tr.v_optimizer.skipped,tr.s_optimizer.skipped)==(102,51)
assert all(torch.equal(original[m][k],v) for m,s in p.get_state_dict().items() for k,v in s.items())
print('skipped Q=102 predictor=51, weights unchanged, simulated terminals / dones',counts)
stats=pstats.Stats(pr).strip_dirs().sort_stats('cumulative')
stats.print_stats(42)
stats.sort_stats('tottime').print_stats(15)
