import argparse
import json
import math
from pathlib import Path

import torch
import vmas

from piano_movers.scenarios.t_piano import Scenario
from scripts.check_reverse_gate2 import pose_is_clear

from .plan_gate2 import head_centers


LEVELS = {"R0": 810, "R1": 220, "R2": 0}
EXPERIMENT = Path(__file__).resolve().parents[1]


def reset_to_poses(env, poses):
    env.reset()
    scenario = env.scenario
    stem = scenario.t_stem
    stem.set_pos(poses[:, :2], batch_index=None)
    stem.set_rot(poses[:, 2:3], batch_index=None)
    scenario._synchronize_t_parts()
    scenario._reset_attached_agents(None)
    scenario.update_task_stage()
    scenario.update_success()
    scenario.previous_payload_min_x.copy_(scenario.payload_min_x)
    scenario.previous_payload_center_x.copy_(stem.state.pos[:, 0])
    scenario.previous_robot_mean_x.copy_(scenario._robot_mean_x())
    scenario.previous_crossing_potential.copy_(scenario.gate_crossing_potential())
    scenario.previous_passage_stage.copy_(scenario.task_stage.clamp(max=2))
    scenario.previous_success.copy_(scenario.success)


def heading_error(target, actual):
    return torch.remainder(target - actual + math.pi, 2 * math.pi) - math.pi


def follow_route(env, route, max_steps):
    scenario = env.scenario
    stem = scenario.t_stem
    start_indices = torch.tensor(list(LEVELS.values()))
    starts = route[start_indices]
    assert pose_is_clear(scenario, starts).all()
    reset_to_poses(env, starts)
    assert not scenario.success.any()
    initial_stage = scenario.task_stage.tolist()
    first_crossing = [None] * len(LEVELS)
    previous_x = torch.stack(head_centers(starts, scenario.stem_collision_length), dim=1)[..., 0]
    gate_x = scenario.gate_2_x
    already_crossed = (previous_x >= gate_x).any(dim=1)
    target_index = (start_indices + 10).clamp_max(len(route) - 1)
    done = torch.zeros(len(LEVELS), dtype=torch.bool)
    results = {}
    for step in range(1, max_steps + 1):
        target = route[target_index]
        position_error = target[:, :2] - stem.state.pos
        angle_error = heading_error(target[:, 2], stem.state.rot[:, 0])
        close = (position_error.norm(dim=1) < 0.017) & (angle_error.abs() < 0.055)
        target_index = (target_index + 10 * close).clamp_max(len(route) - 1)
        target = route[target_index]
        position_error = target[:, :2] - stem.state.pos
        angle = stem.state.rot[:, 0]
        angle_error = heading_error(target[:, 2], angle)
        translation = 16 * position_error - 3 * stem.state.vel
        rotation = 3 * angle_error - 0.8 * stem.state.ang_vel[:, 0]
        tangent = torch.stack((-angle.sin(), angle.cos()), dim=1)
        torque_force = rotation[:, None] * tangent
        actions = torch.stack((translation - torque_force, translation + torque_force), dim=1)
        actions = actions / actions.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1)
        actions[done] = 0

        _, rewards, terminated, truncated, _ = env.step(list(actions.unbind(dim=1)))
        assert torch.isfinite(rewards[0]).all()
        assert not scenario._payload_overlaps_walls(stem.state.pos, stem.state.rot).any()

        pose = torch.cat((stem.state.pos, stem.state.rot), dim=1)
        heads = torch.stack(head_centers(pose, scenario.stem_collision_length), dim=1)
        centers_crossing = (previous_x < gate_x) & (heads[..., 0] >= gate_x)
        centers_crossing &= (heads[..., 1] - scenario.gate_center_y).abs() < scenario.gate_gap_height / 2
        for i in range(len(LEVELS)):
            if not already_crossed[i] and first_crossing[i] is None and centers_crossing[i].any():
                first_crossing[i] = (
                    "same_step" if centers_crossing[i].all()
                    else "short" if centers_crossing[i, 0]
                    else "long"
                )
        previous_x = heads[..., 0]

        for i in ((terminated | truncated) & ~done).nonzero().flatten().tolist():
            level = list(LEVELS)[i]
            results[level] = {
                "reset_sample": LEVELS[level],
                "reset_pose": starts[i].tolist(),
                "initial_stage": initial_stage[i],
                "steps": step,
                "success": terminated[i].item(),
                "final_stage": scenario.task_stage[i].item(),
                "target_sample": target_index[i].item(),
                "first_crossing": "already_crossed_at_reset" if already_crossed[i] else first_crossing[i],
                "final_pose": pose[i].tolist(),
            }
            print(level, results[level], flush=True)
        done |= terminated | truncated
        if done.all():
            return results
    raise RuntimeError("A dynamic test failed to terminate within its step budget.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=500)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive.")
    if args.output.exists():
        parser.error("Output exists; choose a new --output path.")
    torch.set_num_threads(1)
    with (EXPERIMENT / "gate2_route.json").open(encoding="utf-8") as file:
        route = torch.tensor(json.load(file)["samples"])
    env = vmas.make_env(Scenario(), num_envs=len(LEVELS), payload_type="bar",
                        curriculum_stage="full-t", stem_length=0.94, payload_mass_scale=0.2,
                        agent_wall_penalty=0.05, max_steps=args.max_steps, terminated_truncated=True)
    results = follow_route(env, route, args.max_steps)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()
