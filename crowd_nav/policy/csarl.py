import copy
import logging
import torch
import torch.nn as nn
from crowd_nav.policy.sarl import SARL


class TwoHead(nn.Module):
    """Iteration C: reward value net + cost value net; output columns [V_r, V_c]. The Lagrange multiplier is a
    buffer so it is saved and restored with the weights."""
    def __init__(self, reward_net, lam):
        super().__init__()
        self.reward_net = reward_net
        self.cost_net = copy.deepcopy(reward_net)
        for m in self.cost_net.modules():
            if hasattr(m, 'reset_parameters'):
                m.reset_parameters()
        self.register_buffer('lam', torch.tensor(float(lam)))

    @property
    def attention_weights(self):
        return self.reward_net.attention_weights

    def forward(self, state):
        return torch.cat([self.reward_net(state), self.cost_net(state)], dim=1)


class CSARL(SARL):
    """SARL whose one-step lookahead scores r + g*V_r - lam * (c + g*V_c); lam follows a dual-ascent update on the
    per-episode cost count against a budget (see train.py)."""
    def __init__(self):
        super().__init__()
        self.name = 'C-SARL'

    def configure(self, config):
        super().configure(config)
        self.cost_budget = config.getfloat('constraint', 'budget')
        self.lambda_lr = config.getfloat('constraint', 'lambda_lr')
        self.model = TwoHead(self.model, config.getfloat('constraint', 'lambda_init'))
        # cost_net learns cost_scale * V_c: unscaled cost targets (up to ~30) made IL diverge to NaN
        self.model.cost_scale = config.getfloat('constraint', 'cost_scale', fallback=1.0)
        if self.search_depth > 1:
            raise ValueError('C-SARL does not support search_depth > 1')
        logging.info('C-SARL: budget %.2f cost steps/episode, lambda init %.3f, lr %.4f, cost scale %.3f',
                     self.cost_budget, self.model.lam.item(), self.lambda_lr, self.model.cost_scale)

    def update_lambda(self, episode_cost):
        self.model.lam.copy_(torch.clamp(self.model.lam + self.lambda_lr * (episode_cost - self.cost_budget), min=0))
