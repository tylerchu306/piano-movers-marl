
from types import SimpleNamespace

import torch

from piano_movers.mappo_network import (
    SharedActor,
    CentralizedCritic,
)

from piano_movers.training.trainer import (
    MAPPOTrainer,
)


torch.manual_seed(0)

ROLLOUT_LENGTH = 16
NUM_ENVS = 8
NUM_AGENTS = 6
OBSERVATION_DIM = 40
GLOBAL_STATE_DIM = 46
ACTION_DIM = 2


# 1. Tạo mạng
actor = SharedActor(
    observation_dim=OBSERVATION_DIM,
    action_dim=ACTION_DIM,
)

critic = CentralizedCritic(
    global_state_dim=GLOBAL_STATE_DIM,
)

trainer = MAPPOTrainer(
    actor=actor,
    critic=critic,
    ppo_epochs=2,
    minibatch_size=32,
)


# 2. Tạo dữ liệu giả
observations = torch.randn(
    ROLLOUT_LENGTH,
    NUM_ENVS,
    NUM_AGENTS,
    OBSERVATION_DIM,
)

global_states = torch.randn(
    ROLLOUT_LENGTH,
    NUM_ENVS,
    GLOBAL_STATE_DIM,
)

# Action và old log-probability phải đến từ Actor cũ
with torch.no_grad():
    actions, old_log_probabilities = actor.sample(
        observations
    )

    old_values = critic(global_states)


# Team advantage giả
team_advantages = torch.randn(
    ROLLOUT_LENGTH,
    NUM_ENVS,
    1,
)

team_advantages = (
    team_advantages - team_advantages.mean()
) / (
    team_advantages.std(unbiased=False) + 1e-8
)

# Lặp team advantage cho 6 agent
actor_advantages = (
    team_advantages
    .unsqueeze(2)
    .expand(
        -1,
        -1,
        NUM_AGENTS,
        -1,
    )
)

# Target giả cho Critic
returns = (
    old_values
    + 0.1 * torch.randn_like(old_values)
)


# 3. Tạo buffer giả
buffer = SimpleNamespace(
    observations=observations,
    global_states=global_states,
    actions=actions,
    log_probabilities=old_log_probabilities,
    actor_advantages=actor_advantages,
    returns=returns,
    num_agents=NUM_AGENTS,
)


# 4. Lưu trọng số trước update
actor_parameters_before = [
    parameter.detach().clone()
    for parameter in actor.parameters()
]

critic_parameters_before = [
    parameter.detach().clone()
    for parameter in critic.parameters()
]


# 5. Chạy update
metrics = trainer.update(buffer)


# 6. Kiểm tra metrics
for name, value in metrics.items():
    print(name, value)

    assert torch.isfinite(
        torch.tensor(value)
    ), f"{name} is not finite"


# 7. Kiểm tra trọng số thực sự thay đổi
actor_changed = any(
    not torch.allclose(before, after)
    for before, after in zip(
        actor_parameters_before,
        actor.parameters(),
    )
)

critic_changed = any(
    not torch.allclose(before, after)
    for before, after in zip(
        critic_parameters_before,
        critic.parameters(),
    )
)

print("Actor parameters changed:", actor_changed)
print("Critic parameters changed:", critic_changed)

assert actor_changed
assert critic_changed

print("MAPPO trainer update test passed")
