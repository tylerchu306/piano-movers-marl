import math

import torch
import vmas

from piano_movers.scenarios.t_piano import Scenario


def test_bar_curriculum():
    scenario = Scenario()
    env = vmas.make_env(
        scenario,
        num_envs=2,
        payload_type="bar",
        max_steps=500,
        terminated_truncated=True,
    )
    observations = env.reset()
    assert len(scenario.payload_parts) == 1
    assert len(scenario.attachment_joints) == 2
    assert scenario.payload_vertices_world().shape == (2, 4, 2)
    actor_observations = torch.stack(observations, dim=1)
    global_state = scenario.global_state()
    assert actor_observations.shape == (2, 2, 26)
    assert global_state.shape == (2, 28)
    torch.testing.assert_close(actor_observations[..., -2:], torch.zeros(2, 2, 2))
    torch.testing.assert_close(global_state[..., -2:], torch.zeros(2, 2))
    torch.testing.assert_close(scenario.attachment_distances(), torch.zeros(2, 2))

    agent_positions = torch.stack([agent.state.pos for agent in env.agents], dim=1)
    anchor_span = agent_positions[:, 1] - agent_positions[:, 0]
    torch.testing.assert_close(anchor_span[:, 0], torch.zeros(2), atol=1e-6, rtol=0)
    torch.testing.assert_close(anchor_span[:, 1], torch.full((2,), 0.70))

    # Put only the upper grip of environment 1 against the boundary.
    scenario.t_stem.set_pos(torch.tensor([-1.08, 0.58]), batch_index=1)
    scenario._reset_attached_agents(1)
    actions = [torch.zeros(2, 2) for _ in env.agents]
    _, _, _, _, infos = env.step(actions)
    torch.testing.assert_close(infos[0]["reward_agent_wall"], torch.tensor([0.0, -0.01]))
    env.reset()

    # Rotate the bar in place, then pull it through both openings.
    aligned = False
    seen_stages = set()
    for step in range(500):
        angle = scenario.t_stem.state.rot[0, 0].item()
        angular_velocity = scenario.t_stem.state.ang_vel[0, 0].item()
        if abs(angle) < 0.03 and abs(angular_velocity) < 0.08:
            aligned = True
        correction = max(-1.0, min(1.0, -4.0 * angle - angular_velocity))
        tangent = torch.tensor([-math.sin(angle), math.cos(angle)])
        forward = torch.tensor([1.0 if aligned else 0.0, 0.0])
        actions[0][0] = (forward - correction * tangent).clamp(-1, 1)
        actions[1][0] = (forward + correction * tangent).clamp(-1, 1)
        _, rewards, terminated, truncated, _ = env.step(actions)
        assert torch.isfinite(rewards[0]).all()
        assert scenario.attachment_distances().max() < 0.02
        seen_stages.add(scenario.task_stage[0].item())
        if terminated[0]:
            assert not truncated[0]
            break

    assert {1, 2, 3} <= seen_stages
    print(f"Bar curriculum test passed in {step + 1} steps")


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_bar_curriculum()
