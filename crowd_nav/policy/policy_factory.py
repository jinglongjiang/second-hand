from crowd_sim.envs.policy.policy_factory import policy_factory
from crowd_nav.policy.cadrl import CADRL
from crowd_nav.policy.lstm_rl import LstmRL
from crowd_nav.policy.sarl import SARL

policy_factory['cadrl'] = CADRL
policy_factory['lstm_rl'] = LstmRL
policy_factory['sarl'] = SARL
from crowd_nav.policy.gdp_sarl import GDPSARL
policy_factory['gdp_sarl'] = GDPSARL
from crowd_nav.policy.var_sarl import VarSARL
policy_factory['var_sarl'] = VarSARL
from crowd_nav.policy.res_sarl import ResSARL
policy_factory['res_sarl'] = ResSARL
from crowd_nav.policy.csarl import CSARL
policy_factory['csarl'] = CSARL
from crowd_nav.policy.qrsarl import QRSARL
policy_factory['qrsarl'] = QRSARL
from crowd_nav.policy.enssarl import EnsSARL
policy_factory['enssarl'] = EnsSARL
from crowd_nav.policy.react_plan import ReactPlan
policy_factory['react_plan'] = ReactPlan
