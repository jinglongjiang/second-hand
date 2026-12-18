from gym.envs.registration import register

register(
    id='rgl-CrowdSim-v0',
    entry_point='rgl_sim.envs:CrowdSim',
)
