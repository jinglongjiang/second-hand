import random
from collections import deque
import torch
import torch.nn as nn
from crowd_nav.policy.cadrl import mlp


class RiskModule(object):
    """Learned short-horizon collision risk p(s): per-human MLP on the SARL-rotated pair features, max over humans, sigmoid.
    Label of a reached state s_j (j>=1 in an episode of n actions): 1 iff the episode ends in a collision and j >= n-K.
    Ablation geo_dist=d: label 1 iff the closest human's surface gap in s_j (rotated cols da - radius_sum) is < d."""
    def __init__(self, input_dim, k, lam, capacity, lr, batch_size, device, hidden=(64, 64), geo_dist=None):
        self.geo_dist = geo_dist
        self.net = mlp(input_dim, list(hidden) + [1]).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.buf = deque(maxlen=capacity)  # (state (n_humans, D), label)
        self.k, self.lam, self.batch_size, self.device = k, lam, batch_size, device
        self.trained = False  # the lambda term is applied only after the first training pass
        self.pos = 0  # positives currently in the buffer (FIFO-aware)

    def logit(self, x):  # x: (B, n_humans, D)
        return self.net(x).squeeze(-1).max(dim=1)[0]

    def prob(self, x):
        with torch.no_grad():
            return torch.sigmoid(self.logit(x))

    def episode_labels(self, n_states, collided):
        labels = [1 if collided and j >= n_states - self.k else 0 for j in range(1, n_states)]
        assert len(labels) == n_states - 1
        assert sum(labels) == (min(self.k, n_states - 1) if collided else 0)
        return labels

    def add_episode(self, states, collided):
        if self.geo_dist is None:
            labels = self.episode_labels(len(states), collided)
        else:
            labels = [int((s[:, 11] - s[:, 12]).min().item() < self.geo_dist) for s in states[1:]]
        for s, y in zip(states[1:], labels):
            if len(self.buf) == self.buf.maxlen:
                self.pos -= self.buf[0][1]
            self.buf.append((s.detach().cpu(), y))
            self.pos += y

    def train(self, n_batches):
        """returns (mean BCE loss or None, positives in buffer)"""
        if self.pos == 0 or len(self.buf) < self.batch_size:
            return None, self.pos
        pos_weight = torch.tensor((len(self.buf) - self.pos) / self.pos, device=self.device)
        total = 0
        for _ in range(n_batches):
            batch = random.sample(self.buf, self.batch_size)
            x = torch.stack([b[0] for b in batch]).to(self.device)
            y = torch.tensor([float(b[1]) for b in batch], device=self.device)
            loss = nn.functional.binary_cross_entropy_with_logits(self.logit(x), y, pos_weight=pos_weight)
            self.opt.zero_grad(); loss.backward(); self.opt.step()
            total += loss.item()
        self.trained = True
        return total / n_batches, self.pos
