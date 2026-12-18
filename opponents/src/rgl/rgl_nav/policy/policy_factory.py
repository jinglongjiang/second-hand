from rgl_sim.envs.policy.policy_factory import policy_factory
from rgl_nav.policy.cadrl import CADRL
from rgl_nav.policy.lstm_rl import LstmRL
from rgl_nav.policy.sarl import SARL
from rgl_nav.policy.gcn import GCN
from rgl_nav.policy.model_predictive_rl import ModelPredictiveRL


policy_factory['cadrl'] = CADRL
policy_factory['lstm_rl'] = LstmRL
policy_factory['sarl'] = SARL
policy_factory['gcn'] = GCN
policy_factory['model_predictive_rl'] = ModelPredictiveRL
