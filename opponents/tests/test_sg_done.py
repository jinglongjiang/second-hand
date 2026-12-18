"""python tests/test_sg_done.py [NEW_SMOKE_DIR] from opponents. Optional one-episode CUDA check."""
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_opp
from sg_nav.policy.tree_searchrl import TreeSearchRL, ActionXY
from sg_nav.policy.reward_estimate import Reward_Estimator
from sg_nav.utils.explorer import Explorer
from sg_nav.utils.memory import ReplayMemory
from sg_nav.utils.trainer import TSRLTrainer
from sg_sim.envs.utils.info import ReachGoal, Collision, Timeout, Nothing, Discomfort


def test_replay():
    p = TreeSearchRL()
    p.kinematics = 'holonomic'
    p.action_space = [ActionXY(1., 0.)]
    p.reward_estimator = Reward_Estimator()
    cfg = train_opp.eo.load_config_module(train_opp.eo.HERE / train_opp.CFG['sgd3qn'])
    p.reward_estimator.configure(cfg.EnvConfig())
    # Actual goal and collision geometry, plus explicit timeout (the predictor has no clock).
    for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
        replay = ReplayMemory(5)
        for goal, x in [(0.5, 3.), (4., .7), (4., 3.), (4., 3.), (4., 3.)]:
            r = torch.tensor([[0., 0., 0., 0., .3, goal, 0., 1., 0.]], device=device)
            h = torch.tensor([[x, 0., 0., 0., .3], [5., 5., 0., 0., .3]], device=device)
            replay.push((r, h, 0, h))
        batch = next(iter(torch.utils.data.DataLoader(replay, batch_size=5)))
        estimate = p.reward_estimator.estimate_reward_on_predictor
        seen = []

        def with_timeout(s, ns):
            reward, info = estimate(s, ns)
            if len(seen) == 2:
                info = Timeout()
            if len(seen) == 4:
                info = Discomfort(.1)
            seen.append(type(info))
            return reward, info

        with patch.object(p.reward_estimator, 'estimate_reward_on_predictor', with_timeout):
            nr, rewards, done = p.generate_simulated_trajectory(*batch)
        assert seen == [ReachGoal, Collision, Timeout, Nothing, Discomfort]
        assert nr.device == rewards.device == done.device == batch[0].device
        assert done.tolist() == [[1.], [1.], [1.], [0.], [0.]]
        print('replay', device, [c.__name__ for c in seen], done.flatten().tolist())


def smoke(out):
    assert torch.cuda.is_available() and torch.get_num_threads() == 1
    print('CUDA', torch.__version__, torch.cuda.get_device_name())
    run, update = Explorer.run_k_episodes, TSRLTrainer.optimize_batch
    simulate = TreeSearchRL.generate_simulated_trajectory
    times, checked = {}, []

    def timed(self, k, phase, *args, **kwargs):
        if phase == 'train':
            assert k == 1 and 'start' not in times
            torch.cuda.synchronize()
            times['start'] = perf_counter()
        return run(self, k, phase, *args, **kwargs)

    def check(self, *args):
        estimate = self.reward_estimator.estimate_reward_on_predictor
        expected = []

        def observe(*pair):
            reward, info = estimate(*pair)
            expected.append(type(info) in (ReachGoal, Collision, Timeout))
            return reward, info

        with patch.object(self.reward_estimator, 'estimate_reward_on_predictor', observe):
            result = simulate(self, *args)
        assert result[2].is_cuda and result[2].flatten().tolist() == expected
        checked.extend(expected)
        return result

    def measure(self, n, episode):
        assert episode == 0 and n == 50 and self.batch_size == 100
        param = next(self.value_estimator.parameters())
        assert param.is_cuda
        before = param.detach().clone()
        times['trainer'] = self
        loss = update(self, n, episode)
        torch.cuda.synchronize()
        print('TRAIN seconds including sampling and update', perf_counter()-times['start'],
              'steps', len(self.memory), 'simulated', len(checked), 'done', sum(checked))
        assert len(checked) == 5 * len(self.memory) > 0
        assert not torch.equal(param, before) and torch.isfinite(torch.tensor(loss)).all()
        return loss

    start = perf_counter()
    with patch.object(Explorer, 'run_k_episodes', timed), patch.object(TSRLTrainer, 'optimize_batch', measure), \
         patch.object(TreeSearchRL, 'generate_simulated_trajectory', check), \
         patch.object(sys, 'argv', ['train_opp.py', 'sgd3qn', out, '--gpu', '--seed', '42', '--smoke', '1']):
        train_opp.main()
    print('smoke main seconds including init/VAL/test', perf_counter()-start)
    for f in ['best_val.pth', 'rl_model_0.pth']:
        assert torch.load(Path(out)/f, map_location='cpu', weights_only=True)
    # One full-size timing batch from the same replay, no optimizer steps or additional episodes.
    tr = times['trainer']
    tr.memory.memory = (tr.memory.memory * 100)[:100]
    with patch.object(tr.v_optimizer, 'step', return_value=None), patch.object(tr.s_optimizer, 'step', return_value=None):
        torch.cuda.synchronize()
        start = perf_counter()
        update(tr, 50, 0)
        torch.cuda.synchronize()
        assert tr.v_optimizer.step.call_count == 2 and tr.s_optimizer.step.call_count == 1
        print('full batch seconds without Adam', perf_counter()-start)


if __name__ == '__main__':
    test_replay()
    if len(sys.argv) == 2:
        smoke(sys.argv[1])
