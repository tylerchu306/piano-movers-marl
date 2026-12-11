import torch

from piano_movers.training.rollout_buffer import RolloutBuffer


ROLLOUT_STEPS = 4
NUM_ENVS = 8
NUM_AGENTS = 6
OBSERVATION_DIM = 40
GLOBAL_STATE_DIM = 46
ACTION_DIM = 2

buffer = RolloutBuffer(
    rollout_steps=ROLLOUT_STEPS,
    num_envs=NUM_ENVS,
    num_agents=NUM_AGENTS,
    observation_dim=OBSERVATION_DIM,
    global_state_dim=GLOBAL_STATE_DIM,
    action_dim=ACTION_DIM,
    device="cpu",
)

for _ in range(ROLLOUT_STEPS):
    buffer.add(
        observations=torch.randn(NUM_ENVS, NUM_AGENTS, OBSERVATION_DIM),
        global_states=torch.randn(NUM_ENVS, GLOBAL_STATE_DIM),
        actions=torch.randn(NUM_ENVS, NUM_AGENTS, ACTION_DIM),
        log_probabilities=torch.randn(NUM_ENVS, NUM_AGENTS, 1),
        rewards=torch.randn(NUM_ENVS, 1),
        values=torch.randn(NUM_ENVS, 1),
        terminated=torch.zeros(NUM_ENVS, 1, dtype=torch.bool),
        truncated=torch.zeros(NUM_ENVS, 1, dtype=torch.bool),
    )

assert buffer.is_full
assert buffer.observations.shape == (4, 8, 6, 40)
assert buffer.global_states.shape == (4, 8, 46)
assert buffer.actions.shape == (4, 8, 6, 2)

buffer.compute_gae()
assert buffer.returns.shape == (4, 8, 1)
assert buffer.actor_advantages.shape == (4, 8, 6, 1)
assert torch.isfinite(buffer.returns).all()
assert torch.isfinite(buffer.actor_advantages).all()

buffer.reset()
assert buffer.step == 0

print("Rollout buffer test passed")
