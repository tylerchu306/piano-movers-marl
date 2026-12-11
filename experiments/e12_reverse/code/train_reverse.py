import argparse
import math
from pathlib import Path

import torch

from piano_movers.train_mappo import train

from .check_dynamics import LEVELS
from .reverse_reset import ReverseResetScenario


def main():
    parser = argparse.ArgumentParser(description="Train MAPPO on one reverse reset level.")
    parser.add_argument("level", choices=(*LEVELS, "R3"))
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--wall-penalty", type=float, default=0.05)
    parser.add_argument("--lr-scale", type=float, default=1.0)
    cli = parser.parse_args()
    if cli.updates < 1:
        parser.error("--updates must be positive.")
    if not math.isfinite(cli.wall_penalty) or cli.wall_penalty < 0:
        parser.error("--wall-penalty must be finite and nonnegative.")
    if not math.isfinite(cli.lr_scale) or cli.lr_scale <= 0:
        parser.error("--lr-scale must be finite and positive.")
    if not cli.init_checkpoint.is_file():
        parser.error(f"Checkpoint missing: {cli.init_checkpoint}")
    if cli.checkpoint_dir.exists():
        parser.error("Choose a new checkpoint directory.")

    args = argparse.Namespace(
        **vars(cli),
        payload="bar",
        curriculum_stage="full-t",
        observation_mode="map",
        stem_length=0.94,
        payload_mass_scale=0.2,
        robot_progress_scale=0.5,
        time_penalty=0.01,
        entropy_coefficient=0.05,
        max_steps=500,
        num_envs=8,
        rollout_length=128,
        checkpoint_interval=10,
        seed=0,
    )
    torch.set_num_threads(1)
    print(f"Reverse curriculum level={cli.level}", flush=True)
    scenario = None if cli.level == "R3" else ReverseResetScenario(cli.level)
    train(args, scenario=scenario, progress=True, learning_rate_scale=cli.lr_scale)


if __name__ == "__main__":
    main()
