import time
import torch
import vmas

from piano_movers.scenarios.t_piano import Scenario


VISUALIZE = True
RENDER_ENV_INDEX = 0
RENDER_EVERY = 1


scenario = Scenario()

env = vmas.make_env(
    scenario=scenario,
    num_envs=8,
    n_agents=6,
    max_steps=500,
    terminated_truncated=True,
)

observations = env.reset()

NUM_EVALUATION_EPISODES = 1

episode_returns = torch.zeros(
    env.num_envs,
    device=env.device,
)

episode_lengths = torch.zeros(
    env.num_envs,
    dtype=torch.long,
    device=env.device,
)

maximum_stages = torch.zeros(
    env.num_envs,
    dtype=torch.long,
    device=env.device,
)

completed_returns = []
completed_lengths = []
completed_stages = []
completed_successes = []
completed_truncations = []



try:
    while len(completed_returns) < NUM_EVALUATION_EPISODES:
        actions = env.get_random_actions()

        (
            observations,
            rewards,
            terminated,
            truncated,
            infos,
        ) = env.step(actions)

        # Shared reward: chỉ lấy reward của một agent.
        # Không cộng 6 agent vì reward của chúng giống nhau.
        team_reward = rewards[0]

        episode_returns += team_reward
        episode_lengths += 1

        maximum_stages = torch.maximum(
            maximum_stages,
            env.scenario.task_stage,
        )

        done = terminated | truncated

        if VISUALIZE:
            env.render(
                mode="human",
                env_index=RENDER_ENV_INDEX,
            )
            time.sleep(0.03)

        done_indices = (
            done.nonzero(as_tuple=False)
            .squeeze(-1)
            .tolist()
        )

        for env_index in done_indices:
            if len(completed_returns) < NUM_EVALUATION_EPISODES:
                completed_returns.append(
                    episode_returns[env_index].item()
                )

                completed_lengths.append(
                    episode_lengths[env_index].item()
                )

                completed_stages.append(
                    maximum_stages[env_index].item()
                )

                completed_successes.append(
                    terminated[env_index].item()
                )

                completed_truncations.append(
                    truncated[env_index].item()
                )

            # VMAS 1.5.2 không tự reset từng sub-environment
            env.reset_at(env_index)

            episode_returns[env_index] = 0.0
            episode_lengths[env_index] = 0
            maximum_stages[env_index] = 0

finally:
    if getattr(env, "viewer", None) is not None:
        env.viewer.close()


mean_return = sum(completed_returns) / len(completed_returns)
mean_length = sum(completed_lengths) / len(completed_lengths)

stage_1_rate = sum(
    stage >= 1 for stage in completed_stages
) / len(completed_stages)

stage_2_rate = sum(
    stage >= 2 for stage in completed_stages
) / len(completed_stages)

success_rate = sum(
    completed_successes
) / len(completed_successes)

truncation_rate = sum(
    completed_truncations
) / len(completed_truncations)
print("Episodes:", len(completed_returns))
print("Mean return:", mean_return)
print("Mean episode length:", mean_length)
print("Stage 1 reached rate:", stage_1_rate)
print("Stage 2 reached rate:", stage_2_rate)
print("Success rate:", success_rate)
print("Truncation rate:", truncation_rate)