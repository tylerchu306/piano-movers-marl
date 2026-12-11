import argparse
import math
from collections import deque
from pathlib import Path

import torch
import vmas

from piano_movers.mappo_network import CentralizedCritic, SharedActor
from piano_movers.scenarios.t_piano import CURRICULUM_STAGES, Scenario
from piano_movers.training.rollout_buffer import RolloutBuffer
from piano_movers.training.trainer import MAPPOTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train MAPPO for cooperative transport.")
    parser.add_argument("--payload", choices=("t", "bar"), default="t")
    parser.add_argument("--observation-mode", choices=("vector", "map"), default="vector")
    parser.add_argument("--curriculum-stage", choices=CURRICULUM_STAGES, default="straight")
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--rollout-length", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--checkpoint-interval", type=int, default=10)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        help="Initialize Actor and Critic from a checkpoint with fresh optimizers.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wall-penalty", type=float, help="Per-agent penalty for touching a wall.")
    parser.add_argument("--entropy-coefficient", type=float, default=0.01)
    parser.add_argument("--robot-progress-scale", type=float, default=0.0)
    parser.add_argument("--time-penalty", type=float, default=0.002)
    parser.add_argument("--payload-mass-scale", type=float, default=1.0)
    parser.add_argument("--stem-length", type=float, help="Middle bar length in the two-agent curriculum.")
    args = parser.parse_args()
    if not math.isfinite(args.payload_mass_scale) or args.payload_mass_scale <= 0:
        parser.error("--payload-mass-scale must be positive and finite")

    for name in ("updates", "num_envs", "rollout_length", "max_steps", "checkpoint_interval"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    for name in ("wall_penalty", "entropy_coefficient", "robot_progress_scale", "time_penalty"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    return args


def load_initial_weights(path, actor, critic, scenario):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        checkpoint.get("payload_type", "t") != scenario.payload_type
        or checkpoint.get("attachment_mode", "fixed") != scenario.attachment_mode
        or checkpoint.get("num_agents", scenario.n_agents) != scenario.n_agents
    ):
        raise ValueError(f"Checkpoint {path} does not match the selected scenario.")

    actor_state = checkpoint["actor"]
    critic_state = checkpoint["critic"]
    if checkpoint.get("observation_mode", "vector") != scenario.observation_mode:
        raise ValueError("The source checkpoint uses a different observation mode.")
    if scenario.observation_mode == "map":
        if (
            checkpoint.get("map_shape") != scenario.map_shape
            or checkpoint.get("observation_dim") != scenario.observation_dim
        ):
            raise ValueError("The source checkpoint uses a different map observation layout.")
        actor.load_state_dict(actor_state)
        critic.load_state_dict(critic_state)
        print(f"Initialized Actor and Critic from {path}", flush=True)
        return
    input_weight = "network.0.weight"
    input_dims = (
        actor_state[input_weight].shape[1],
        critic_state[input_weight].shape[1],
    )
    target_dims = (scenario.observation_dim, scenario.global_state_dim)

    if scenario.payload_type == "bar" and input_dims == (24, 26) and target_dims == (26, 28):
        # The two geometry features were appended, so preserve all old columns.
        for state in (actor_state, critic_state):
            weight = state[input_weight]
            state[input_weight] = torch.nn.functional.pad(weight, (0, 2))
        print("Expanded Actor from 24 to 26 and Critic from 26 to 28.", flush=True)
    elif input_dims != target_dims:
        raise ValueError(
            f"Checkpoint input dimensions {input_dims} do not match {target_dims}."
        )

    actor.load_state_dict(actor_state)
    critic.load_state_dict(critic_state)
    print(f"Initialized Actor and Critic from {path}", flush=True)


def train(args, scenario=None, progress=False, *, learning_rate_scale=1.0, device="cpu"):
    torch.manual_seed(args.seed)
    if scenario is None:
        scenario = Scenario()
    env = vmas.make_env(
        scenario=scenario,
        num_envs=args.num_envs,
        device=device,
        payload_type=args.payload,
        curriculum_stage=args.curriculum_stage,
        observation_mode=args.observation_mode,
        attachment_mode="fixed",
        agent_wall_penalty=args.wall_penalty,
        robot_progress_scale=args.robot_progress_scale,
        time_penalty=args.time_penalty,
        payload_mass_scale=args.payload_mass_scale,
        stem_length=args.stem_length,
        max_steps=args.max_steps,
        terminated_truncated=True,
    )
    device = env.device
    num_agents = scenario.n_agents
    observation_dim = scenario.observation_dim
    global_state_dim = scenario.global_state_dim
    action_dim = scenario.action_dim

    actor = SharedActor(observation_dim, action_dim, map_shape=scenario.map_shape).to(device)
    critic = CentralizedCritic(global_state_dim).to(device)
    if args.init_checkpoint is not None:
        load_initial_weights(args.init_checkpoint, actor, critic, scenario)
    trainer = MAPPOTrainer(
        actor=actor,
        critic=critic,
        entropy_coefficient=args.entropy_coefficient,
        learning_rate_scale=learning_rate_scale,
    )
    buffer = RolloutBuffer(
        rollout_steps=args.rollout_length,
        num_envs=args.num_envs,
        num_agents=num_agents,
        observation_dim=observation_dim,
        global_state_dim=global_state_dim,
        action_dim=action_dim,
        device=device,
    )

    observations = torch.stack(env.reset(seed=args.seed), dim=1)
    episode_returns = torch.zeros(args.num_envs, device=device)
    episode_lengths = torch.zeros(args.num_envs, dtype=torch.long, device=device)
    recent_episodes = deque(maxlen=100)
    completed_episodes = 0

    default_checkpoint_dir = "checkpoints_fixed_attachment"
    if args.payload == "bar":
        default_checkpoint_dir = "checkpoints_curriculum_bar"
        if scenario.curriculum_stage != "straight":
            default_checkpoint_dir += "_" + scenario.curriculum_stage.replace("-", "_")
    if scenario.observation_mode == "map":
        default_checkpoint_dir += "_map"
    if args.init_checkpoint is not None:
        default_checkpoint_dir += "_warmstart"
    checkpoint_dir = args.checkpoint_dir or Path(default_checkpoint_dir)
    if args.init_checkpoint is not None and (
        checkpoint_dir.resolve() == args.init_checkpoint.resolve().parent
    ):
        raise ValueError("Select a checkpoint directory separate from the source checkpoint.")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Training payload={args.payload} | curriculum={scenario.curriculum_stage} | "
        f"agents={num_agents} | "
        f"obs={scenario.observation_mode}:{observation_dim} | state={global_state_dim} | "
        f"max_steps={args.max_steps} | seed={args.seed} | "
        f"wall_penalty={scenario.agent_wall_penalty:g} | entropy_coef={trainer.entropy_coefficient:g} | "
        f"actor_lr={trainer.actor_optimizer.param_groups[0]['lr']:g} | "
        f"critic_lr={trainer.critic_optimizer.param_groups[0]['lr']:g} | "
        f"robot_progress_scale={scenario.robot_progress_scale:g} | time_penalty={scenario.time_penalty:g} | "
        f"payload_mass_scale={scenario.payload_mass_scale:g} | "
        f"stem_length={scenario.stem_collision_length:g}",
        flush=True,
    )

    updates = range(1, args.updates + 1)
    if progress:
        from tqdm import tqdm

        updates = tqdm(updates, desc="MAPPO", unit="update")
    for update in updates:
        buffer.reset()
        with torch.no_grad():
            for _ in range(args.rollout_length):
                global_state = scenario.global_state()
                actions, raw_actions, log_probabilities = actor.sample_with_raw(observations)
                values = critic(global_state)

                # VMAS receives one [num_envs, action_dim] tensor per agent.
                next_obs_list, rewards, terminated, truncated, _ = env.step(
                    list(actions.unbind(dim=1))
                )

                # Timeouts bootstrap from the last state of the current episode.
                next_values = critic(scenario.global_state())
                team_reward = rewards[0]
                buffer.add(
                    observations=observations,
                    global_states=global_state,
                    actions=actions,
                    raw_actions=raw_actions,
                    log_probabilities=log_probabilities,
                    rewards=team_reward.unsqueeze(-1),
                    values=values,
                    next_values=next_values,
                    terminated=terminated.unsqueeze(-1),
                    truncated=truncated.unsqueeze(-1),
                )

                episode_returns += team_reward
                episode_lengths += 1
                done_indices = (terminated | truncated).nonzero(as_tuple=True)[0].tolist()
                # reset_at returns observations for the whole batch on this VMAS version.
                # The last call therefore includes all resets from this step.
                for index in done_indices:
                    recent_episodes.append((
                        episode_returns[index].item(),
                        episode_lengths[index].item(),
                        scenario.task_stage[index].item(),
                        terminated[index].item(),
                    ))
                    completed_episodes += 1
                    next_obs_list = env.reset_at(index)
                    episode_returns[index] = 0.0
                    episode_lengths[index] = 0
                observations = torch.stack(next_obs_list, dim=1)

            buffer.compute_gae(gamma=0.99, gae_lambda=0.95)

        metrics = trainer.update(buffer)
        if not all(math.isfinite(value) for value in metrics.values()):
            raise RuntimeError(f"Non-finite MAPPO metrics at update {update}: {metrics}")

        episode_log = "return=n/a | length=n/a | stage1=n/a | stage2=n/a | success=n/a"
        if recent_episodes:
            returns, lengths, stages, successes = zip(*recent_episodes)
            count = len(recent_episodes)
            episode_log = (
                f"return={sum(returns) / count:.2f} | "
                f"length={sum(lengths) / count:.1f} | "
                f"stage1={sum(stage >= 1 for stage in stages) / count:.2%} | "
                f"stage2={sum(stage >= 2 for stage in stages) / count:.2%} | "
                f"success={sum(successes) / count:.2%}"
            )
        print(
            f"Update {update}/{args.updates} | episodes={completed_episodes} | "
            f"{episode_log} | actor={metrics['actor_loss']:.4f} | "
            f"critic={metrics['critic_loss']:.4f} | entropy={metrics['entropy']:.4f} | "
            f"ratio={metrics['ratio_mean']:.4f} | kl={metrics['approx_kl']:.4f} | "
            f"clip={metrics['clip_frac']:.2%}",
            flush=True,
        )

        if update % args.checkpoint_interval == 0 or update == args.updates:
            checkpoint_path = checkpoint_dir / f"mappo_update_{update}.pt"
            torch.save(
                {
                    "actor": actor.state_dict(),
                    "critic": critic.state_dict(),
                    "actor_optimizer": trainer.actor_optimizer.state_dict(),
                    "critic_optimizer": trainer.critic_optimizer.state_dict(),
                    "completed_updates": update,
                    "attachment_mode": "fixed",
                    "payload_type": args.payload,
                    "curriculum_stage": scenario.curriculum_stage,
                    "num_agents": num_agents,
                    "observation_dim": observation_dim,
                    "observation_mode": scenario.observation_mode,
                    "map_shape": scenario.map_shape,
                    "global_state_dim": global_state_dim,
                    "action_dim": action_dim,
                    "max_steps": args.max_steps,
                    "agent_wall_penalty": scenario.agent_wall_penalty,
                    "robot_progress_scale": scenario.robot_progress_scale,
                    "time_penalty": scenario.time_penalty,
                    "payload_mass_scale": scenario.payload_mass_scale,
                    "stem_length": scenario.stem_collision_length if args.payload == "bar" else None,
                    "entropy_coefficient": trainer.entropy_coefficient,
                    "seed": args.seed,
                },
                checkpoint_path,
            )
            print(f"Saved checkpoint: {checkpoint_path}", flush=True)


if __name__ == "__main__":
    train(parse_args())
