import torch
import torch.nn as nn
from crowd_nav.policy.sarl import SARL, ValueNetwork


class GatedDualPoolingNetwork(ValueNetwork):
    """SARL value network whose crowd feature fuses attention pooling (social context) with element-wise max pooling
    (the most threatening individual, which a weighted mean dilutes in dense crowds) through a learned per-channel gate."""
    def __init__(self, input_dim, self_state_dim, mlp1_dims, mlp2_dims, mlp3_dims, attention_dims, with_global_state,
                 cell_size, cell_num):
        super().__init__(input_dim, self_state_dim, mlp1_dims, mlp2_dims, mlp3_dims, attention_dims, with_global_state,
                         cell_size, cell_num)
        self.gate = nn.Linear(mlp2_dims[-1] * 2, mlp2_dims[-1])
        # highway-style carry init: start as SARL (g~0.95) and let training open the max branch where it pays off;
        # with g~0.5 at init the undiluted single visible human dominated the value and the robot drifted sideways
        nn.init.zeros_(self.gate.weight); nn.init.constant_(self.gate.bias, 3.0)
        self.gate_values = None

    def forward(self, state):
        size = state.shape
        self_state = state[:, 0, :self.self_state_dim]
        mlp1_output = self.mlp1(state.view((-1, size[2])))
        mlp2_output = self.mlp2(mlp1_output)

        if self.with_global_state:
            global_state = torch.mean(mlp1_output.view(size[0], size[1], -1), 1, keepdim=True)
            global_state = global_state.expand((size[0], size[1], self.global_state_dim)).\
                contiguous().view(-1, self.global_state_dim)
            attention_input = torch.cat([mlp1_output, global_state], dim=1)
        else:
            attention_input = mlp1_output
        scores = self.attention(attention_input).view(size[0], size[1], 1).squeeze(dim=2)
        scores_exp = torch.exp(scores) * (scores != 0).float()
        weights = (scores_exp / torch.sum(scores_exp, dim=1, keepdim=True)).unsqueeze(2)
        self.attention_weights = weights[0, :, 0].data.cpu().numpy()

        features = mlp2_output.view(size[0], size[1], -1)
        attended = torch.sum(torch.mul(weights, features), dim=1)
        # unseen humans are static placeholders 6 m behind the robot (da column); they must not win the max pool
        # shortcut: da > 5 m flags them since seen humans lie within sensor_range 3 m + radii, revisit if range > 4.5 m
        seen = (state[:, :, 11] < 5).unsqueeze(2)
        threat = features.masked_fill(~seen, float('-inf')).max(dim=1)[0]
        threat = torch.where(torch.isinf(threat), torch.zeros_like(threat), threat)  # nobody seen: no threat
        g = torch.sigmoid(self.gate(torch.cat([attended, threat], dim=1)))
        self.gate_values = g[0].data.cpu().numpy()
        crowd = g * attended + (1 - g) * threat

        return self.mlp3(torch.cat([self_state, crowd], dim=1))


class GDPSARL(SARL):
    def __init__(self):
        super().__init__()
        self.name = 'GDP-SARL'

    def configure(self, config):
        super().configure(config)  # same [sarl] hyper-parameters, only the pooling differs
        mlp1_dims = [int(x) for x in config.get('sarl', 'mlp1_dims').split(', ')]
        mlp2_dims = [int(x) for x in config.get('sarl', 'mlp2_dims').split(', ')]
        mlp3_dims = [int(x) for x in config.get('sarl', 'mlp3_dims').split(', ')]
        attention_dims = [int(x) for x in config.get('sarl', 'attention_dims').split(', ')]
        self.model = GatedDualPoolingNetwork(self.input_dim(), self.self_state_dim, mlp1_dims, mlp2_dims, mlp3_dims,
                                             attention_dims, config.getboolean('sarl', 'with_global_state'),
                                             self.cell_size, self.cell_num)
        self.name = 'GDP-SARL'
