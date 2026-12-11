import torch
import vmas

from piano_movers.scenarios.t_piano import Scenario


NUM_ENVS = 8
NUM_AGENTS = 6


scenario = Scenario()

env = vmas.make_env(
    scenario=scenario,
    num_envs=NUM_ENVS,
    n_agents=NUM_AGENTS,
    attachment_mode="fixed",
    max_steps=500,
    terminated_truncated=True,
)

# VMAS trả observation dưới dạng list gồm 6 tensor [8, 37]
observations_list = env.reset()

# Chuyển thành [environment, agent, feature]
observations = torch.stack(
    observations_list,
    dim=1,
)

global_state = env.scenario.global_state()

# Random actions của VMAS cũng là list gồm 6 tensor [8, 2]
actions_list = env.get_random_actions()

actions = torch.stack(
    actions_list,
    dim=1,
)

step_output = env.step(actions_list)

(
    next_observations_list,
    rewards_list,
    terminated,
    truncated,
    infos,
) = step_output

next_observations = torch.stack(
    next_observations_list,
    dim=1,
)

# Vì shared reward giống nhau cho cả 6 agent,
# chỉ lấy reward của agent đầu tiên.
team_reward = rewards_list[0].unsqueeze(-1)

terminated = terminated.unsqueeze(-1)
truncated = truncated.unsqueeze(-1)

print("Observations:", observations.shape)
print("Global state:", global_state.shape)
print("Actions:", actions.shape)
print("Next observations:", next_observations.shape)
print("Team reward:", team_reward.shape)
print("Terminated:", terminated.shape)
print("Truncated:", truncated.shape)

assert observations.shape == (NUM_ENVS, NUM_AGENTS, 40)
assert global_state.shape == (NUM_ENVS, 46)
assert actions.shape == (NUM_ENVS, NUM_AGENTS, 2)
assert next_observations.shape == (NUM_ENVS, NUM_AGENTS, 40)
assert team_reward.shape == (NUM_ENVS, 1)
assert terminated.shape == (NUM_ENVS, 1)
assert truncated.shape == (NUM_ENVS, 1)

print("MAPPO environment API test passed")
