import torch
import vmas

from piano_movers.scenarios.t_piano import Scenario


NUM_ENVS = 2
NUM_AGENTS = 6


def make_fixed_attachment_env():
    return vmas.make_env(
        scenario=Scenario(),
        num_envs=NUM_ENVS,
        n_agents=NUM_AGENTS,
        attachment_mode="fixed",
        max_steps=100,
        terminated_truncated=True,
    )


def zero_actions():
    return [torch.zeros(NUM_ENVS, 2) for _ in range(NUM_AGENTS)]


env = make_fixed_attachment_env()
scenario = env.scenario

# Reset must place all six agent centres exactly at their grip anchors.
observations = env.reset()
assert len(observations) == NUM_AGENTS
assert torch.allclose(
    scenario.attachment_distances(),
    torch.zeros(NUM_ENVS, NUM_AGENTS),
    atol=1e-6,
)

# With no action, the symmetric fixed-grip assembly must not drift.
initial_position = scenario.t_stem.state.pos.clone()
initial_rotation = scenario.t_stem.state.rot.clone()
for _ in range(20):
    env.step(zero_actions())

assert torch.allclose(
    scenario.t_stem.state.pos,
    initial_position,
    atol=1e-5,
)
assert torch.allclose(
    scenario.t_stem.state.rot,
    initial_rotation,
    atol=1e-5,
)
assert torch.isfinite(scenario.attachment_distances()).all()

# Three agents on the right pulling right should translate the payload with
# negligible rotation.
env.reset()
initial_position = scenario.t_stem.state.pos.clone()
initial_rotation = scenario.t_stem.state.rot.clone()
symmetric_actions = zero_actions()
for agent_index in (1, 3, 5):
    symmetric_actions[agent_index][:, 0] = 1.0
for _ in range(30):
    env.step(symmetric_actions)

translation = scenario.t_stem.state.pos - initial_position
rotation = scenario.t_stem.state.rot - initial_rotation
assert torch.all(translation[:, 0] > 0.03)
assert torch.all(rotation.abs() < 0.01)

# Pulling only at the upper-right grip must generate a visible clockwise
# rotation, proving that off-centre attachment transmits torque.
env.reset()
initial_rotation = scenario.t_stem.state.rot.clone()
off_centre_actions = zero_actions()
off_centre_actions[1][:, 0] = 1.0
for _ in range(30):
    env.step(off_centre_actions)

rotation = scenario.t_stem.state.rot - initial_rotation
assert torch.all(rotation < -0.02)
assert torch.isfinite(scenario.t_stem.state.pos).all()
assert scenario.attachment_distances().abs().max() < 0.02

print("Fixed-attachment physics test passed")
