import torch

from piano_movers.mappo_network import (
    SharedActor,
    CentralizedCritic,
)


NUM_ENVS = 8
NUM_AGENTS = 6
OBSERVATION_DIM = 40
GLOBAL_STATE_DIM = 46
ACTION_DIM = 2


actor = SharedActor(
    observation_dim=OBSERVATION_DIM,
    action_dim=ACTION_DIM,
)

critic = CentralizedCritic(
    global_state_dim=GLOBAL_STATE_DIM,
)

observations = torch.randn(
    NUM_ENVS,
    NUM_AGENTS,
    OBSERVATION_DIM,
)

global_state = torch.randn(
    NUM_ENVS,
    GLOBAL_STATE_DIM,
)

with torch.no_grad():
    actions, log_probabilities = actor.sample(observations)
    values = critic(global_state)

print("Actions:", actions.shape)
print("Log probabilities:", log_probabilities.shape)
print("Values:", values.shape)

print(
    "Action range:",
    actions.min().item(),
    actions.max().item(),
)

assert actions.shape == (8, 6, 2)
assert log_probabilities.shape == (8, 6, 1)
assert values.shape == (8, 1)

assert actions.min() >= -1.0
assert actions.max() <= 1.0

print("Actor-Critic network test passed")
