import math
import torch
import torch.nn as nn
from crowd_nav.policy.cadrl import mlp
from crowd_nav.policy.sarl import SARL, ValueNetwork

VARIANTS = ('mask', 'mask_t', 'twohead', 'mha', 'attmax', 'sa', 'pna', 'gated', 'pma', 'film', 'mean', 'pnaatt', 'gatedpna', 'mhgated', 'sarl')


def masked_softmax(scores, seen):
    """softmax over seen humans only; if nobody is seen fall back to all slots (plain SARL) to stay continuous"""
    any_seen = seen.any(dim=1, keepdim=True)
    keep = seen | ~any_seen
    return torch.softmax(scores.masked_fill(~keep, float('-inf')), dim=1)


class VariantNetwork(ValueNetwork):
    """SARL value network with alternative crowd aggregations, for the minimal-training architecture search.
    mask: attention softmax over seen humans only; mask_t: + learnable temperature; twohead: SARL head + a second
    masked head, concatenated; mha: 4 masked heads projected back; attmax: SARL head concatenated with masked max pool;
    sa: one residual self-attention layer among seen humans before masked attention pooling;
    pna: mean/max/min/std over seen humans with log-degree scalers (Corso 2020); gated: tanh*sigmoid attention scorer
    (Ilse 2018); pma: one cross-attention query from the robot's own state (Set Transformer PMA, Lee 2019);
    film: robot-state FiLM on per-human features before masked attention (Perez 2018); mean: plain mean pooling (Deep Sets);
    pnaatt: pna with the SARL attention-weighted sum as a fifth aggregator; gatedpna: same with the gated-attention sum;
    mhgated: mha with 4 gated-attention heads on the per-human features; sarl: plain SARL, for the size modifiers."""
    def __init__(self, variant, input_dim, self_state_dim, mlp1_dims, mlp2_dims, mlp3_dims, attention_dims,
                 with_global_state, cell_size, cell_num):
        super().__init__(input_dim, self_state_dim, mlp1_dims, mlp2_dims, mlp3_dims, attention_dims, with_global_state,
                         cell_size, cell_num)
        # test-time crowd-size modifiers, identity at the training size N=5: +logn scales logits by log N / log 5
        # (Scalable-Softmax, Nakanishi 2025), +top5 keeps only the 5 highest-scoring humans
        self.logn, self.top5 = '+logn' in variant, '+top5' in variant
        variant = variant.replace('+logn', '').replace('+top5', '')
        # suffix _nm: placeholders are kept as ordinary humans (no mask), as plain SARL does
        self.nomask = variant.endswith('_nm'); variant = variant[:-3] if self.nomask else variant
        assert variant in VARIANTS, variant
        self.variant = variant
        f, att_in = mlp2_dims[-1], mlp1_dims[-1] * (2 if with_global_state else 1)
        if variant == 'mask_t':
            self.log_tau = nn.Parameter(torch.zeros(1))
        if variant == 'twohead':
            self.attention2 = mlp(att_in, attention_dims)
        if variant == 'mha':
            self.attention = mlp(att_in, attention_dims[:-1] + [4])
        if variant in ('mha', 'mhgated'):
            self.proj = nn.Linear(4 * f, f)
        if variant == 'sa':
            self.q, self.k, self.v = (nn.Linear(f, f) for _ in range(3))
        if variant in ('pna', 'pnaatt', 'gatedpna'):
            self.proj = nn.Linear((12 if variant == 'pna' else 15) * f, f)
        if variant in ('gated', 'gatedpna', 'mhgated'):
            self.gv, self.gu, self.gw = nn.Linear(f, attention_dims[0]), nn.Linear(f, attention_dims[0]), nn.Linear(attention_dims[0], 4 if variant == 'mhgated' else 1)
        if variant == 'pma':
            self.seed, self.qs, self.kp = nn.Parameter(torch.zeros(f)), nn.Linear(self_state_dim, f), nn.Linear(f, f)
        if variant == 'film':
            self.film = nn.Linear(self_state_dim, 2 * f)
        if variant in ('twohead', 'attmax'):
            self.mlp3 = mlp(2 * f + self_state_dim, mlp3_dims)

    def gated(self, features):
        return self.gw(torch.tanh(self.gv(features)) * torch.sigmoid(self.gu(features)))

    def size_scale(self, scores):
        n = scores.shape[1]
        if self.logn:
            scores = scores * math.log(max(n, 2)) / math.log(5)  # shortcut: training size 5 hardcoded, read env config if it changes
        if self.top5 and n > 5:
            scores = scores.masked_fill(scores < scores.topk(5, dim=1)[0][:, -1:], float('-inf'))
        return scores

    def forward(self, state):
        size = state.shape
        self_state = state[:, 0, :self.self_state_dim]
        mlp1_output = self.mlp1(state.view((-1, size[2])))
        features = self.mlp2(mlp1_output).view(size[0], size[1], -1)
        if self.with_global_state:
            global_state = torch.mean(mlp1_output.view(size[0], size[1], -1), 1, keepdim=True)
            global_state = global_state.expand((size[0], size[1], self.global_state_dim)).\
                contiguous().view(-1, self.global_state_dim)
            attention_input = torch.cat([mlp1_output, global_state], dim=1)
        else:
            attention_input = mlp1_output
        # unseen humans are static placeholders 6 m behind the robot (da column)
        # shortcut: da > 5 m flags them since seen humans lie within sensor_range 3 m + radii, revisit if range > 4.5 m
        seen = state[:, :, 11] < 5
        if self.nomask:
            seen = torch.ones_like(seen)
        v = self.variant

        if v in ('mha', 'mhgated'):
            w = masked_softmax((self.attention(attention_input) if v == 'mha' else self.gated(features)).view(size[0], size[1], 4), seen.unsqueeze(2).expand(-1, -1, 4))
            crowd = self.proj(torch.einsum('bnh,bnf->bhf', w, features).reshape(size[0], -1))
            self.attention_weights = w[0, :, 0].data.cpu().numpy()
            return self.mlp3(torch.cat([self_state, crowd], dim=1))

        if v == 'mean':
            msk = seen.unsqueeze(2).float()
            return self.mlp3(torch.cat([self_state, (features * msk).sum(1) / msk.sum(1).clamp(min=1)], dim=1))

        if v in ('pna', 'pnaatt', 'gatedpna'):
            msk = seen.unsqueeze(2).float(); n = msk.sum(1)
            mean = (features * msk).sum(1) / n.clamp(min=1)
            std = (((features - mean.unsqueeze(1)) ** 2 * msk).sum(1) / n.clamp(min=1) + 1e-5).sqrt()
            mx = features.masked_fill(msk == 0, float('-inf')).max(1)[0]; mn = features.masked_fill(msk == 0, float('inf')).min(1)[0]
            agg = torch.cat([mean, std, torch.where(torch.isinf(mx), torch.zeros_like(mx), mx),
                             torch.where(torch.isinf(mn), torch.zeros_like(mn), mn)]
                            + ([(masked_softmax(self.attention(attention_input).view(size[0], size[1]) if v == 'pnaatt' else self.gated(features).squeeze(2), seen).unsqueeze(2) * features).sum(1)]
                               if v != 'pna' else []), dim=1) * (n > 0).float()
            d = torch.log(n + 1) / torch.log(torch.tensor(4.0))  # shortcut: delta fixed to log(3+1) instead of the train-set mean degree
            crowd = self.proj(torch.cat([agg, agg * d, agg / d.clamp(min=1e-3) * (n > 0).float()], dim=1))
            return self.mlp3(torch.cat([self_state, crowd], dim=1))

        if v in ('gated', 'pma'):
            if v == 'gated':
                scores = self.gated(features).squeeze(2)
            else:
                q = self.seed + self.qs(self_state)
                scores = torch.bmm(self.kp(features), q.unsqueeze(2)).squeeze(2) / features.shape[2] ** 0.5
            weights = masked_softmax(self.size_scale(scores), seen); self.attention_weights = weights[0].data.cpu().numpy()
            return self.mlp3(torch.cat([self_state, torch.sum(weights.unsqueeze(2) * features, dim=1)], dim=1))

        if v == 'film':
            gamma, beta = self.film(self_state).chunk(2, dim=1)
            features = features * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)

        if v == 'sa':
            q, k, val = self.q(features), self.k(features), self.v(features)
            logits = torch.bmm(q, k.transpose(1, 2)) / features.shape[2] ** 0.5
            any_seen = seen.any(dim=1, keepdim=True)
            a = torch.softmax(logits.masked_fill(~(seen | ~any_seen).unsqueeze(1), float('-inf')), dim=2)
            features = features + torch.bmm(a, val)

        scores = self.attention(attention_input).view(size[0], size[1])
        if v == 'mask_t':
            scores = scores / self.log_tau.exp()
        scores = self.size_scale(scores)
        if v in ('twohead', 'attmax', 'sarl'):
            # head 1 is plain SARL (scores of exactly 0 dropped, as in the original)
            e = torch.exp(scores) * (scores != 0).float()
            weights = e / torch.sum(e, dim=1, keepdim=True)
        else:
            weights = masked_softmax(scores, seen)
        self.attention_weights = weights[0].data.cpu().numpy()
        crowd = torch.sum(weights.unsqueeze(2) * features, dim=1)

        if v == 'twohead':
            w2 = masked_softmax(self.attention2(attention_input).view(size[0], size[1]), seen)
            crowd = torch.cat([crowd, torch.sum(w2.unsqueeze(2) * features, dim=1)], dim=1)
        if v == 'attmax':
            m = features.masked_fill(~seen.unsqueeze(2), float('-inf')).max(dim=1)[0]
            crowd = torch.cat([crowd, torch.where(torch.isinf(m), torch.zeros_like(m), m)], dim=1)
        return self.mlp3(torch.cat([self_state, crowd], dim=1))


class VarSARL(SARL):
    def configure(self, config):
        super().configure(config)  # same [sarl] hyper-parameters, only the crowd aggregation differs
        dims = {k: [int(x) for x in config.get('sarl', k).split(', ')]
                for k in ('mlp1_dims', 'mlp2_dims', 'mlp3_dims', 'attention_dims')}
        variant = config.get('var', 'variant')
        self.model = VariantNetwork(variant, self.input_dim(), self.self_state_dim, dims['mlp1_dims'], dims['mlp2_dims'],
                                    dims['mlp3_dims'], dims['attention_dims'], config.getboolean('sarl', 'with_global_state'),
                                    self.cell_size, self.cell_num)
        self.name = 'VAR-SARL-' + variant
