from sg_sim.envs.policy.policy_factory import policy_factory
from sg_nav.policy.cadrl import CADRL
from sg_nav.policy.lstm_rl import LstmRL
from sg_nav.policy.sarl import SARL
from sg_nav.policy.gcn import GCN
from sg_nav.policy.model_predictive_rl import ModelPredictiveRL
from sg_nav.policy.gat_predictive_rl import GatPredictiveRL
from sg_nav.policy.tree_searchrl import TreeSearchRL
from sg_nav.policy.TD3_rl import TD3RL


policy_factory['cadrl'] = CADRL
policy_factory['lstm_rl'] = LstmRL
policy_factory['sarl'] = SARL
policy_factory['gcn'] = GCN
policy_factory['model_predictive_rl'] = ModelPredictiveRL
policy_factory['tree_search_rl'] = TreeSearchRL
policy_factory['td3_rl'] = TD3RL