import logging
import torch
import torch.nn as nn
from crowd_nav.policy.sarl import SARL


class EnsembleValue(nn.Module):
    """K independently initialised SARL value networks; forward returns their values side by side, (B, K)."""
    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)
        self.n_quantiles = self.cvar_k = len(nets)  # explorer keeps one target per member; lookahead scores the mean
        self.criterion = MemberMSE()

    def forward(self, state):
        return torch.cat([net(state) for net in self.nets], dim=1)

    @property
    def attention_weights(self):
        return self.nets[0].attention_weights


class MemberMSE(nn.Module):
    """Sum over members of each member's MSE, so every member gets the gradient scale of a single SARL network."""
    def forward(self, pred, target):
        return ((pred - target) ** 2).mean(dim=0).sum()


class EnsSARL(SARL):
    """Ensemble-value SARL: each member bootstraps from its own target copy; actions maximise the ensemble mean."""
    def __init__(self):
        super().__init__()
        self.name = 'Ens-SARL'

    def configure(self, config):
        k = config.getint('ens', 'k', fallback=3)
        nets = []
        for _ in range(k):
            super().configure(config)
            nets.append(self.model)
        if self.search_depth > 1:
            raise ValueError('Ens-SARL does not support search_depth > 1')
        self.model = EnsembleValue(nets)
        logging.info('Ens-SARL: %d value networks', k)
