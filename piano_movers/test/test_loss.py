import torch

from piano_movers.mappo_network import (
    SharedActor,
    CentralizedCritic,
)

from piano_movers.training.loss import (
    calculate_mappo_loss,
)


T = 16
NUM_ENVS = 8
NUM_AGENTS = 6

actor = SharedActor()
critic = CentralizedCritic()

observations = torch.randn(
    T, NUM_ENVS, NUM_AGENTS, 40
)

global_states = torch.randn(
    T, NUM_ENVS, 46
)

with torch.no_grad():
    actions, old_log_probabilities = actor.sample(
        observations
    )

    old_values = critic(global_states)

actor_advantages = torch.randn(
    T, NUM_ENVS, NUM_AGENTS, 1
)

returns = old_values + torch.randn_like(old_values)

losses = calculate_mappo_loss(
    actor=actor,
    critic=critic,
    observations=observations,
    global_states=global_states,
    actions=actions,
    old_log_probabilities=old_log_probabilities,
    actor_advantages=actor_advantages,
    returns=returns,
)

for name, value in losses.items():
    print(name, value.item())
    assert torch.isfinite(value)

# Kiểm tra backward
actor.zero_grad()
critic.zero_grad()

total_loss = (
    losses["actor_loss"]
    + 0.5 * losses["critic_loss"]
)

total_loss.backward()

assert all(
    parameter.grad is None
    or torch.isfinite(parameter.grad).all()
    for parameter in actor.parameters()
)

assert all(
    parameter.grad is None
    or torch.isfinite(parameter.grad).all()
    for parameter in critic.parameters()
)

print("MAPPO loss test passed")
