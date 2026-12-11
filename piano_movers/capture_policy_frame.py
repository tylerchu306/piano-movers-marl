import argparse
from pathlib import Path

import torch
import vmas
from PIL import Image

from piano_movers.mappo_network import SharedActor
from piano_movers.scenarios.t_piano import Scenario


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="checkpoints_fixed_attachment/mappo_update_60.pt",
    )
    parser.add_argument("--step", type=int, default=80)
    parser.add_argument("--output", default="fixed_attachment_environment.png")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    observation_dim = checkpoint.get(
        "observation_dim",
        checkpoint["actor"]["network.0.weight"].shape[1],
    )
    action_dim = checkpoint.get("action_dim", 2)

    env = vmas.make_env(
        scenario=Scenario(),
        num_envs=1,
        n_agents=6,
        attachment_mode="fixed",
        max_steps=500,
        terminated_truncated=True,
    )
    actor = SharedActor(observation_dim, action_dim).to(env.device)
    actor.load_state_dict(checkpoint["actor"])
    actor.eval()

    observations = torch.stack(env.reset(), dim=1)
    episode_return = 0.0
    actual_step = 0

    for actual_step in range(1, args.step + 1):
        with torch.no_grad():
            actions = actor.deterministic_action(observations)
        action_list = [actions[:, index, :] for index in range(6)]
        observations_list, rewards, terminated, truncated, _ = env.step(action_list)
        observations = torch.stack(observations_list, dim=1)
        episode_return += rewards[0][0].item()
        if terminated[0] or truncated[0]:
            break

    # On the Windows pyglet backend, the first RGB call initializes the viewer;
    # the following call contains the fully drawn scene.
    env.render(mode="rgb_array", env_index=0)
    frame = env.render(mode="rgb_array", env_index=0)
    output_path = Path(args.output).resolve()
    Image.fromarray(frame).save(output_path)

    if getattr(env, "viewer", None) is not None:
        env.viewer.close()

    print(f"Saved frame: {output_path}")
    print(
        f"step={actual_step} return={episode_return:.4f} "
        f"stage={env.scenario.task_stage[0].item()} "
        f"success={env.scenario.success[0].item()}"
    )


if __name__ == "__main__":
    main()
