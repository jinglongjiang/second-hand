import torch
import torch.nn as nn
from crowd_nav.policy.sarl import SARL, ValueNetwork

VARIANTS = ('res', 'sum', 'amask', 'bmask', 'sent')


class ReferenceSetNetwork(ValueNetwork):
    """SARL value network with placeholder-free crowd aggregation around a shared robot-conditioned reference.
    x0 = the canonical empty slot (a static human 6 m behind the robot, i.e. what observe() writes for an unseen human),
    h0 = mlp2(mlp1(x0)); per-human score e_i = gated-attention MLP (Ilse 2018) on h_i, m_i = 1 for real (seen) humans.
    res:   z = h0 + sum_i m_i sigmoid(e_i - e0) (h_i - h0)
    sum:   z = sum_i m_i sigmoid(e_i - e0) h_i            (same gate, no centring)
    amask: z = sum_i softmax_{seen}(e)_i h_i              (gated attention with placeholders masked)
    bmask: SARL's own scorer, global mean and softmax both over seen humans only
    sent:  z = softmax over {seen humans} + one copy of x0 (sentinel, Lu 2017); unmasked A = the same with one x0 copy per unseen slot
    every variant returns z = h0 when nobody is seen."""
    def __init__(self, variant, input_dim, self_state_dim, mlp1_dims, mlp2_dims, mlp3_dims, attention_dims,
                 with_global_state, cell_size, cell_num):
        super().__init__(input_dim, self_state_dim, mlp1_dims, mlp2_dims, mlp3_dims, attention_dims, with_global_state,
                         cell_size, cell_num)
        assert variant in VARIANTS, variant
        self.variant = variant
        if variant != 'bmask':  # bmask keeps SARL's scorer, so it is built (and initialised) exactly like SARL
            del self.attention  # SARL's scorer is replaced, keep only effective parameters
            f = mlp2_dims[-1]
            self.gv, self.gu, self.gw = nn.Linear(f, attention_dims[0]), nn.Linear(f, attention_dims[0]), nn.Linear(attention_dims[0], 1)
        self.gate_values = None

    def score(self, h):
        return self.gw(torch.tanh(self.gv(h)) * torch.sigmoid(self.gu(h))).squeeze(-1)

    def forward(self, state):
        size = state.shape
        self_state = state[:, 0, :self.self_state_dim]
        r = self_state[:, 3:4]
        # rotated human columns: px, py, vx, vy, radius, da, radius_sum
        x0 = torch.cat([self_state, torch.tensor([-6., 0., 0., 0.]).expand(size[0], 4), r, torch.full_like(r, 6.), 2 * r], dim=1)
        h1 = self.mlp1(torch.cat([state, x0.unsqueeze(1)], dim=1).view(-1, size[2]))
        h = self.mlp2(h1).view(size[0], size[1] + 1, -1)
        h, h0 = h[:, :-1], h[:, -1]
        # placeholders sit at da >= 5.75 m, seen humans (also after one lookahead step) at <= 4.1 m (3 m clearance + radii + one step)
        # shortcut: protocol-specific marker for sensor_range 3 m, revisit if the range or placeholder distance changes
        m = (state[:, :, 11] < 5).float()
        any_seen = m.sum(1, keepdim=True) > 0

        if self.variant == 'bmask':
            h1 = h1.view(size[0], size[1] + 1, -1)[:, :-1]
            g = torch.sum(m.unsqueeze(2) * h1, dim=1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1).unsqueeze(2)
            e = self.attention(torch.cat([h1, g.expand_as(h1)], dim=2)).squeeze(2)
            w = torch.softmax(e.masked_fill(m == 0, -1e9), dim=1) * m
            z = torch.where(any_seen, torch.sum(w.unsqueeze(2) * h, dim=1), h0)
            self.attention_weights = w[0].data.cpu().numpy()
            return self.mlp3(torch.cat([self_state, z], dim=1))
        e = self.score(torch.cat([h, h0.unsqueeze(1)], dim=1))
        e, e0 = e[:, :-1], e[:, -1:]

        if self.variant == 'amask':
            w = torch.softmax(e.masked_fill(m == 0, -1e9), dim=1) * m  # finite fill keeps all-unseen rows nan-free
            z = torch.where(any_seen, torch.sum(w.unsqueeze(2) * h, dim=1), h0)
            self.attention_weights = w[0].data.cpu().numpy()
        elif self.variant == 'sent':
            w = torch.softmax(torch.cat([e.masked_fill(m == 0, -1e9), e0], dim=1), dim=1)
            z = torch.sum(w[:, :-1].unsqueeze(2) * h, dim=1) + w[:, -1:] * h0
            self.attention_weights, self.gate_values = w[0, :-1].data.cpu().numpy(), w[0, -1:].data.cpu().numpy()  # gate_values = sentinel mass
        else:
            g = m * torch.sigmoid(e - e0)
            self.gate_values = g[0].data.cpu().numpy()
            if self.variant == 'res':
                z = h0 + torch.sum(g.unsqueeze(2) * (h - h0.unsqueeze(1)), dim=1)
            else:
                z = torch.where(any_seen, torch.sum(g.unsqueeze(2) * h, dim=1), h0)
        return self.mlp3(torch.cat([self_state, z], dim=1))


class ResSARL(SARL):
    def configure(self, config):
        rng = torch.get_rng_state()
        super().configure(config)  # builds a throwaway SARL network, as VarSARL does, so res/sum/amask init like gated A
        variant = config.get('res', 'variant')
        if variant == 'bmask':
            torch.set_rng_state(rng)  # SARL builds its network once; replay that so bmask inits exactly like B
        dims = {k: [int(x) for x in config.get('sarl', k).split(', ')] for k in ('mlp1_dims', 'mlp2_dims', 'mlp3_dims', 'attention_dims')}
        self.model = ReferenceSetNetwork(variant, self.input_dim(), self.self_state_dim, dims['mlp1_dims'], dims['mlp2_dims'],
                                         dims['mlp3_dims'], dims['attention_dims'], config.getboolean('sarl', 'with_global_state'),
                                         self.cell_size, self.cell_num)
        self.name = 'RES-SARL-' + variant
