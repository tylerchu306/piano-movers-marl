
import argparse
import math
import time
from pathlib import Path

import torch
import vmas

from piano_movers.scenarios.t_piano import Scenario
from piano_movers.mappo_network import SharedActor


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints_fixed_attachment/mappo_update_100.pt",
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--render-every",
        type=int,
        default=5,
        metavar="STEPS",
        help="Render once every STEPS simulation steps, plus the first and last frames.",
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=1,
        help="CPU threads for the single-environment rollout (default: 1).",
    )
    parser.add_argument("--video", type=Path, help="Save one full episode as an MP4.")
    parser.add_argument(
        "--playback-speed", type=float, default=2.0,
        help="Speed of the saved video relative to simulated time (default: 2).",
    )

    args = parser.parse_args()
    if args.render_every < 1:
        parser.error("--render-every must be at least 1")
    if args.torch_threads < 1:
        parser.error("--torch-threads must be at least 1")
    if not math.isfinite(args.playback_speed) or args.playback_speed <= 0:
        parser.error("--playback-speed must be positive and finite")
    if args.video is not None:
        if args.episodes != 1 or args.max_steps < 1:
            parser.error("--video requires one episode and a positive --max-steps")
        if args.video.suffix.lower() != ".mp4" or args.video.exists():
            parser.error("--video must point to a new .mp4 file")
    torch.set_num_threads(args.torch_threads)

    checkpoint_path = Path(args.checkpoint)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    observation_mode = checkpoint.get("observation_mode", "vector")
    observation_dim = checkpoint.get("observation_dim")
    if observation_dim is None and observation_mode == "vector":
        observation_dim = checkpoint["actor"]["network.0.weight"].shape[1]
    action_dim = checkpoint.get("action_dim", 2)
    attachment_mode = checkpoint.get(
        "attachment_mode",
        "fixed" if observation_dim == 40 else "none",
    )
    if attachment_mode != "fixed":
        raise ValueError("This visualizer expects a fixed-attachment checkpoint.")

    scenario = Scenario()
    env = vmas.make_env(
        scenario=scenario,
        num_envs=1,
        payload_type=checkpoint.get("payload_type", "t"),
        curriculum_stage=checkpoint.get("curriculum_stage", "straight"),
        observation_mode=observation_mode,
        attachment_mode=attachment_mode,
        agent_wall_penalty=checkpoint.get("agent_wall_penalty"),
        robot_progress_scale=checkpoint.get("robot_progress_scale", 0.0),
        time_penalty=checkpoint.get("time_penalty", 0.002),
        payload_mass_scale=checkpoint.get("payload_mass_scale", 1.0),
        stem_length=checkpoint.get("stem_length"),
        max_steps=args.max_steps,
        terminated_truncated=True,
    )
    legacy_bar_observation = (
        observation_mode == "vector" and scenario.payload_type == "bar" and observation_dim == 24
    )
    if action_dim != scenario.action_dim or (
        observation_dim != scenario.observation_dim and not legacy_bar_observation
    ):
        raise ValueError("Checkpoint dimensions do not match the selected environment.")
    if observation_mode == "map" and checkpoint.get("map_shape") != scenario.map_shape:
        raise ValueError("Checkpoint map shape does not match the selected environment.")

    actor = SharedActor(
        observation_dim=observation_dim,
        action_dim=action_dim,
        map_shape=scenario.map_shape,
    ).to(env.device)

    actor.load_state_dict(checkpoint["actor"])
    actor.eval()

    print(
        "Loaded checkpoint:",
        checkpoint_path,
        "| updates:",
        checkpoint.get("completed_updates", "unknown"),
    )

    video_writer = None
    try:
        if args.video is not None:
            import imageio.v2 as imageio

            fps = args.playback_speed / env.world.dt
            args.video.parent.mkdir(parents=True, exist_ok=True)
            video_writer = imageio.get_writer(
                str(args.video), fps=fps, codec="libx264", macro_block_size=2
            )
            print(f"Recording {args.video} at {fps:g} FPS", flush=True)

        for episode in range(args.episodes):
            observations = torch.stack(
                env.reset(),
                dim=1,
            )

            episode_return = 0.0

            if video_writer is None:
                env.render(mode="human", env_index=0)
            else:
                # Warm up the Windows RGB renderer before capturing step zero.
                env.render(mode="rgb_array", env_index=0)
                video_writer.append_data(env.render(mode="rgb_array", env_index=0))

            episode_finished = False
            for step in range(args.max_steps):
                with torch.no_grad():
                    actions = actor.deterministic_action(
                        observations[..., :observation_dim]
                    )

                action_list = [
                    actions[:, agent_index, :]
                    for agent_index in range(env.n_agents)
                ]

                (
                    next_observations_list,
                    rewards,
                    terminated,
                    truncated,
                    infos,
                ) = env.step(action_list)

                observations = torch.stack(
                    next_observations_list,
                    dim=1,
                )

                episode_return += rewards[0][0].item()

                done = bool(terminated[0] or truncated[0])
                step_number = step + 1
                if video_writer is not None:
                    video_writer.append_data(env.render(mode="rgb_array", env_index=0))
                elif done or step_number == args.max_steps or step_number % args.render_every == 0:
                    env.render(mode="human", env_index=0)
                    if args.delay > 0:
                        time.sleep(args.delay)

                if done:
                    episode_finished = True
                    print(
                        f"Episode {episode + 1} | "
                        f"return={episode_return:.3f} | "
                        f"length={step + 1} | "
                        f"stage={env.scenario.task_stage[0].item()} | "
                        f"success={terminated[0].item()}"
                    )
                    break

            if not episode_finished:
                print(
                    f"Episode {episode + 1} visualization stopped at "
                    f"max_steps={args.max_steps}"
                )

    finally:
        try:
            if video_writer is not None:
                video_writer.close()
        finally:
            if getattr(env, "viewer", None) is not None:
                env.viewer.close()

    if args.video is not None:
        print(f"Saved replay: {args.video}", flush=True)


if __name__ == "__main__":
    main()
