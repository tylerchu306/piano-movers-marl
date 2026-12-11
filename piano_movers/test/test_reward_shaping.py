import torch
import vmas

from piano_movers.scenarios.t_piano import Scenario


NUM_ENVS = 2
NUM_AGENTS = 6


env = vmas.make_env(
    scenario=Scenario(),
    num_envs=NUM_ENVS,
    n_agents=NUM_AGENTS,
    attachment_mode="fixed",
    max_steps=100,
    terminated_truncated=True,
)

env.reset()
zero_actions = [torch.zeros(NUM_ENVS, 2) for _ in range(NUM_AGENTS)]
_, zero_rewards, _, _, zero_infos = env.step(zero_actions)
zero_info = zero_infos[0]

expected_zero_reward = torch.full((NUM_ENVS,), -env.scenario.time_penalty)
assert torch.allclose(zero_rewards[0], expected_zero_reward, atol=1e-6)

calculated_total = (
    zero_info["reward_progress"]
    + zero_info["reward_crossing"]
    + zero_info["reward_passage"]
    + zero_info["reward_success"]
    + zero_info["reward_time"]
    + zero_info["reward_control"]
)
assert torch.allclose(calculated_total, zero_info["reward_total"], atol=1e-6)

# Symmetric rightward pulling must produce positive shaped return over a short
# horizon, showing that centre and gate-crossing potentials have the right sign.
env.reset()
right_actions = [torch.zeros(NUM_ENVS, 2) for _ in range(NUM_AGENTS)]
for agent_index in (1, 3, 5):
    right_actions[agent_index][:, 0] = 1.0

cumulative_reward = torch.zeros(NUM_ENVS)
for _ in range(30):
    _, rewards, _, _, infos = env.step(right_actions)
    cumulative_reward += rewards[0]
    assert torch.isfinite(rewards[0]).all()

assert torch.all(cumulative_reward > 0.0)
assert torch.isfinite(env.scenario.global_state()).all()

print("Fixed-attachment reward shaping test passed")
