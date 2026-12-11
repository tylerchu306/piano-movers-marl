import torch
import vmas

from scripts.check_reverse_gate2 import pose_is_clear

from .check_dynamics import LEVELS
from .reverse_reset import ReverseResetScenario


def check_level(level):
    scenario = ReverseResetScenario(level)
    env = vmas.make_env(
        scenario, num_envs=8, payload_type="bar", curriculum_stage="full-t",
        observation_mode="map", stem_length=0.94, payload_mass_scale=0.2,
        max_steps=500, terminated_truncated=True,
    )
    stem = scenario.t_stem
    observations = env.reset(seed=0)
    pose = torch.cat((stem.state.pos, stem.state.rot), dim=1)
    assert pose_is_clear(scenario, pose).all()
    assert pose.unique(dim=0).size(0) > 1
    assert (scenario.task_stage == 1).all() and not scenario.success.any()
    assert torch.stack(observations, dim=1).shape == (8, 2, 11095)
    assert scenario.global_state().shape == (8, 28)
    env.reset(seed=0)
    torch.testing.assert_close(torch.cat((stem.state.pos, stem.state.rot), dim=1), pose)

    actions = [torch.zeros(8, 2) for _ in range(2)]
    _, _, terminated, truncated, _ = env.step(actions)
    assert not (terminated | truncated).any()
    for reward in (scenario.reward_progress, scenario.reward_crossing,
                   scenario.reward_passage, scenario.reward_success):
        torch.testing.assert_close(reward, torch.zeros_like(reward), atol=1e-6, rtol=0)

    state_before = scenario.global_state().clone()
    reward_memory_before = scenario.previous_crossing_potential.clone()
    observations = env.reset_at(0)
    torch.testing.assert_close(scenario.global_state()[1:], state_before[1:])
    torch.testing.assert_close(scenario.previous_crossing_potential[1:], reward_memory_before[1:])
    assert env.steps.tolist() == [0] + [1] * 7
    for agent, obs in zip(scenario.world.agents, observations):
        torch.testing.assert_close(obs, scenario.observation(agent))
    print(f"{level}: {len(scenario.reset_pool)} poses, seeded and isolated resets passed")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for level in LEVELS:
        check_level(level)
