import torch
import torch.nn as nn
from torch.nn.functional import softmax
import logging
from crowd_nav.policy.cadrl import mlp
from crowd_nav.policy.multi_human_rl import MultiHumanRL


class ValueNetwork(nn.Module):
    def __init__(self, input_dim, self_state_dim, mlp1_dims, mlp2_dims, mlp3_dims, attention_dims, with_global_state,
                 cell_size, cell_num, decomposed=False, gamma=None, hist_k=0, hist_dim=16, drop_self_vel=False):
        super().__init__()
        self.drop_self_vel = drop_self_vel  # VIV: drop robot's own (vx, vy) = rotated cols 4, 5 from every row
        if drop_self_vel:
            input_dim -= 2
            self_state_dim -= 2
        self.hist_k = hist_k  # T: last 2*hist_k columns carry the robot's own past velocities (newest first)
        if hist_k:
            input_dim -= 2 * hist_k
            self.hist_rnn = nn.GRU(2, hist_dim, batch_first=True)
        self.decomposed = decomposed
        self.gamma = gamma
        if decomposed:  # A: last layer emits [safety value, raw detour]
            mlp3_dims = list(mlp3_dims[:-1]) + [2]
        self.self_state_dim = self_state_dim
        self.global_state_dim = mlp1_dims[-1]
        self.mlp1 = mlp(input_dim, mlp1_dims, last_relu=True)
        self.mlp2 = mlp(mlp1_dims[-1], mlp2_dims)
        self.with_global_state = with_global_state
        if with_global_state:
            self.attention = mlp(mlp1_dims[-1] * 2, attention_dims)
        else:
            self.attention = mlp(mlp1_dims[-1], attention_dims)
        self.cell_size = cell_size
        self.cell_num = cell_num
        mlp3_input_dim = mlp2_dims[-1] + self.self_state_dim + (hist_dim if hist_k else 0)
        self.mlp3 = mlp(mlp3_input_dim, mlp3_dims)
        self.attention_weights = None

    def forward(self, state):
        """
        First transform the world coordinates to self-centric coordinates and then do forward computation

        :param state: tensor of shape (batch_size, # of humans, length of a rotated state)
        :return:
        """
        if self.hist_k:
            hist = state[:, 0, -2 * self.hist_k:].reshape(state.shape[0], self.hist_k, 2).flip(1)  # oldest first
            state = state[:, :, :-2 * self.hist_k]
        if self.drop_self_vel:
            state = torch.cat([state[:, :, :4], state[:, :, 6:]], 2)
        size = state.shape
        self_state = state[:, 0, :self.self_state_dim]
        mlp1_output = self.mlp1(state.view((-1, size[2])))
        mlp2_output = self.mlp2(mlp1_output)

        if self.with_global_state:
            # compute attention scores
            global_state = torch.mean(mlp1_output.view(size[0], size[1], -1), 1, keepdim=True)
            global_state = global_state.expand((size[0], size[1], self.global_state_dim)).\
                contiguous().view(-1, self.global_state_dim)
            attention_input = torch.cat([mlp1_output, global_state], dim=1)
        else:
            attention_input = mlp1_output
        scores = self.attention(attention_input).view(size[0], size[1], 1).squeeze(dim=2)

        # masked softmax
        # weights = softmax(scores, dim=1).unsqueeze(2)
        scores_exp = torch.exp(scores) * (scores != 0).float()
        weights = (scores_exp / torch.sum(scores_exp, dim=1, keepdim=True)).unsqueeze(2)
        self.attention_weights = weights[0, :, 0].data.cpu().numpy()

        # output feature is a linear combination of input features
        features = mlp2_output.view(size[0], size[1], -1)
        # for converting to onnx
        # expanded_weights = torch.cat([torch.zeros(weights.size()).copy_(weights) for _ in range(50)], dim=2)
        weighted_feature = torch.sum(torch.mul(weights, features), dim=1)

        # concatenate agent's state with global weighted humans' state
        joint_state = torch.cat([self_state, weighted_feature], dim=1)
        if self.hist_k:
            joint_state = torch.cat([joint_state, self.hist_rnn(hist)[1][0]], dim=1)
        value = self.mlp3(joint_state)
        if self.decomposed:
            # progress value = gamma^(goal distance + learned non-negative detour); index 0 of rotated state is dg
            dg = self_state[:, 0:1]
            progress = self.gamma ** (dg + nn.functional.softplus(value[:, 1:2]))
            value = progress + value[:, 0:1]
        return value


class SARL(MultiHumanRL):
    def __init__(self):
        super().__init__()
        self.name = 'SARL'

    def configure(self, config):
        self.set_common_parameters(config)
        self.hist_k = config.getint('sarl', 'self_hist', fallback=0)
        value_input = config.get('sarl', 'value_input', fallback='full')
        assert value_input in ('full', 'invariant')
        if value_input == 'invariant':
            assert self.kinematics == 'holonomic'
            logging.info('VIV: value_input = invariant, robot self velocity (vx, vy) dropped from value input')
        mlp1_dims = [int(x) for x in config.get('sarl', 'mlp1_dims').split(', ')]
        mlp2_dims = [int(x) for x in config.get('sarl', 'mlp2_dims').split(', ')]
        mlp3_dims = [int(x) for x in config.get('sarl', 'mlp3_dims').split(', ')]
        attention_dims = [int(x) for x in config.get('sarl', 'attention_dims').split(', ')]
        self.with_om = config.getboolean('sarl', 'with_om')
        with_global_state = config.getboolean('sarl', 'with_global_state')
        self.model = ValueNetwork(self.input_dim(), self.self_state_dim, mlp1_dims, mlp2_dims, mlp3_dims,
                                  attention_dims, with_global_state, self.cell_size, self.cell_num,
                                  decomposed=config.get('sarl', 'value_head', fallback='plain') == 'decomposed',
                                  gamma=self.gamma, hist_k=self.hist_k,
                                  drop_self_vel=value_input == 'invariant')
        self.multiagent_training = config.getboolean('sarl', 'multiagent_training')
        if self.with_om:
            self.name = 'OM-SARL'
        logging.info('Policy: {} {} global state'.format(self.name, 'w/' if with_global_state else 'w/o'))

    def get_attention_weights(self):
        return self.model.attention_weights
