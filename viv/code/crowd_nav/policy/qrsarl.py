import logging
import torch
import torch.nn as nn
from crowd_nav.policy.sarl import SARL


class QuantileHuber(nn.Module):
    """Quantile-regression Huber loss (QR-DQN, kappa = 1) between predicted quantiles and target samples, both (B, N)."""
    def __init__(self, n):
        super().__init__()
        self.register_buffer('tau', (torch.arange(n, dtype=torch.float) + 0.5) / n)

    def forward(self, pred, target):
        u = target.unsqueeze(1) - pred.unsqueeze(2)  # (B, N_pred, N_target)
        huber = torch.where(u.abs() <= 1, 0.5 * u ** 2, u.abs() - 0.5)
        weight = (self.tau.view(1, -1, 1) - (u.detach() < 0).float()).abs()
        return (weight * huber).mean(dim=2).sum(dim=1).mean()


class QRSARL(SARL):
    """Iteration E: SARL with a quantile value head (mlp3 last dim = n_quantiles); the one-step lookahead scores
    reward + g * CVaR_alpha (mean of the lowest alpha fraction of quantiles)."""
    def __init__(self):
        super().__init__()
        self.name = 'QR-SARL'

    def configure(self, config):
        super().configure(config)
        n = config.getint('qr', 'n_quantiles')
        alpha = config.getfloat('qr', 'cvar_alpha')
        if self.model.mlp3[-1].out_features != n:
            raise ValueError('sarl mlp3_dims must end with n_quantiles')
        if self.search_depth > 1:
            raise ValueError('QR-SARL does not support search_depth > 1')
        self.model.n_quantiles = n
        self.model.cvar_k = max(1, int(round(alpha * n)))
        self.model.criterion = QuantileHuber(n)
        logging.info('QR-SARL: %d quantiles, CVaR alpha %.2f (lowest %d)', n, alpha, self.model.cvar_k)
