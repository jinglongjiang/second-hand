from gym.envs.registration import register

register(
    id='sg-CrowdSim-v0',
    entry_point='sg_sim.envs:CrowdSim',
)
