import argparse
import json
from collections import Counter
from pathlib import Path

import torch
import vmas
from tqdm import trange

from piano_movers.mappo_network import SharedActor
from piano_movers.scenarios.t_piano import Scenario

from .check_dynamics import reset_to_poses
from .plan_gate2 import head_centers
from .reverse_reset import ReverseResetScenario


def evaluate(level, checkpoint):
    settings = {
        key: checkpoint[key]
        for key in ("curriculum_stage", "observation_mode", "attachment_mode",
                    "agent_wall_penalty", "robot_progress_scale", "time_penalty",
                    "payload_mass_scale", "stem_length", "max_steps")
    }
    settings["payload_type"] = checkpoint["payload_type"]
    if level == "R3":
        scenario = Scenario()
        env = vmas.make_env(scenario, num_envs=1, terminated_truncated=True, **settings)
        observations = env.reset(seed=0)
        poses = torch.cat((scenario.t_stem.state.pos, scenario.t_stem.state.rot), dim=1)
    else:
        prototype = ReverseResetScenario(level)
        vmas.make_env(prototype, num_envs=1, **settings)
        poses = prototype.reset_pool
        scenario = ReverseResetScenario(level)
        env = vmas.make_env(scenario, num_envs=len(poses), terminated_truncated=True, **settings)
        reset_to_poses(env, poses)
        observations = [scenario.observation(agent) for agent in env.agents]
    actor = SharedActor(scenario.observation_dim, scenario.action_dim, map_shape=scenario.map_shape)
    actor.load_state_dict(checkpoint["actor"])
    actor.eval()
    stem = scenario.t_stem
    gate_x = scenario.gate_2_x
    previous_heads = torch.stack(head_centers(poses, scenario.stem_collision_length), dim=1)
    first = torch.full((len(poses), 2), torch.inf)
    done = torch.zeros(len(poses), dtype=torch.bool)
    success = torch.zeros_like(done)
    lengths = torch.zeros_like(done, dtype=torch.long)
    first_gate = torch.where(scenario.task_stage >= 1, 0, -1)
    with torch.no_grad():
        for step in trange(settings["max_steps"], desc=f"Evaluate {level}", unit="step"):
            action = actor.deterministic_action(torch.stack(observations, dim=1))
            action[done] = 0
            observations, _, terminated, truncated, _ = env.step(list(action.unbind(dim=1)))

            heads = torch.stack(
                head_centers(torch.cat((stem.state.pos, stem.state.rot), dim=1),
                             scenario.stem_collision_length),
                dim=1,
            )
            x0, y0 = previous_heads.unbind(dim=-1)
            x1, y1 = heads.unbind(dim=-1)
            crosses = (x0 < gate_x) & (x1 >= gate_x) & ~done[:, None]
            fraction = (gate_x - x0) / torch.where(crosses, x1 - x0, 1.0)
            crossing_y = torch.lerp(y0, y1, fraction)
            crosses &= (crossing_y - scenario.gate_center_y).abs() < scenario.gate_gap_height / 2
            first = torch.where(crosses & first.isinf(), step + fraction, first)
            previous_heads = heads

            passed_gate_1 = (first_gate < 0) & (scenario.task_stage >= 1) & ~done
            first_gate[passed_gate_1] = step + 1
            lengths += ~done
            success |= terminated & ~done
            done |= terminated | truncated
            if done.all():
                break

    episodes = []
    for pose, (short, long), won, length, gate_1_step in zip(
        poses.tolist(), first.tolist(), success.tolist(), lengths.tolist(), first_gate.tolist()
    ):
        crossing_order = (
            "neither" if short == long == torch.inf
            else "simultaneous" if short == long
            else "short" if short < long
            else "long"
        )
        episodes.append({
            "reset_pose": pose,
            "gate_1_clear_step": None if gate_1_step < 0 else gate_1_step,
            "short_crossing_step": None if short == torch.inf else short,
            "long_crossing_step": None if long == torch.inf else long,
            "first_crossing": crossing_order,
            "steps": length,
            "success": won,
        })
    return {
        "level": level,
        "max_steps": settings["max_steps"],
        "successes": int(success.sum()),
        "first_crossing_counts": dict(Counter(episode["first_crossing"] for episode in episodes)),
        "successes_short_first": sum(
            episode["success"] and episode["first_crossing"] == "short" for episode in episodes
        ),
        "episodes": episodes,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate head order and success over a reset pool.")
    parser.add_argument("level", choices=("R1", "R2", "R3"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path.")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint missing: {args.checkpoint}")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    result = evaluate(args.level, checkpoint)
    result["checkpoint"] = args.checkpoint.as_posix()
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print({key: value for key, value in result.items() if key != "episodes"}, flush=True)


if __name__ == "__main__":
    main()
