"""Plan a collision-free full-course route through both gates for the full T."""

import argparse
import heapq
import json
import math
from pathlib import Path

import numpy as np
import torch
import vmas

from piano_movers.scenarios.t_piano import Scenario


def head_centers(poses, stem_length):
    axis = torch.stack((poses[..., 2].cos(), poses[..., 2].sin()), dim=-1)
    offset = axis * (stem_length / 2)
    return poses[..., :2] - offset, poses[..., :2] + offset


def pose_is_clear(scenario, poses, wall_margin=0.0):
    """Check [x, y, angle] poses against walls for payload and both fixed grips."""
    position = poses[:, :2]
    angle = poses[:, 2:3]

    axis = torch.cat((angle.cos(), angle.sin()), dim=-1)
    offsets = poses.new_tensor([-0.5, 0.5]) * scenario.stem_collision_length
    robots = position[:, None, :] + offsets[None, :, None] * axis[:, None, :]

    delta = (
        (robots[:, :, None, :] - scenario._wall_centers).abs()
        - scenario._wall_half_sizes
    )
    wall_dist_sq = delta.clamp_min(0).square().sum(dim=-1)
    radius = scenario.agent_radius + 0.001 + wall_margin
    robots_clear = (wall_dist_sq > radius**2).all(dim=(-2, -1))

    if wall_margin > 0.0:
        orig_half = scenario._payload_box_half_sizes
        scenario._payload_box_half_sizes = orig_half + wall_margin
        payload_clear = ~scenario._payload_overlaps_walls(position, angle)
        scenario._payload_box_half_sizes = orig_half
    else:
        payload_clear = ~scenario._payload_overlaps_walls(position, angle)
    return payload_clear & robots_clear


def interpolate(poses, samples=11):
    alpha = torch.linspace(0, 1, samples)[None, :, None]
    position = torch.lerp(poses[:-1, None, :2], poses[1:, None, :2], alpha)
    turn = torch.remainder(poses[1:, 2:] - poses[:-1, 2:] + math.pi, 2 * math.pi) - math.pi
    angle = poses[:-1, None, 2:] + alpha * turn[:, None, :]
    return torch.cat((position, angle), dim=-1)


def astar_search(free, goal, start, blocked, goal_x_idx):
    """A* search on 3D (x, y, angle) grid with 6-connectivity."""
    nx, ny, na = free.shape
    g_score = np.full((nx, ny, na), np.inf, dtype=np.float32)
    g_score[start] = 0.0
    parents = {start: None}
    # Slightly prefer translation + small turns; heuristic admissible with weight 1.0.
    heap = [(max(0, goal_x_idx - start[0]), 0.0, start)]
    while heap:
        _, g, node = heapq.heappop(heap)
        if g > g_score[node]:
            continue
        x, y, a = node
        if goal[x, y, a]:
            route = []
            while node is not None:
                route.append(node)
                node = parents[node]
            return route[::-1]
        for dx, dy, da, step_cost in (
            (1, 0, 0, 1.0),
            (-1, 0, 0, 1.0),
            (0, 1, 0, 1.0),
            (0, -1, 0, 1.0),
            (0, 0, 1, 0.7),
            (0, 0, -1, 0.7),
        ):
            i, j, k = x + dx, y + dy, (a + da) % na
            if not (0 <= i < nx and 0 <= j < ny and free[i, j, k]):
                continue
            q = (i, j, k)
            if (node, q) in blocked:
                continue
            ng = g + step_cost
            if ng < g_score[i, j, k]:
                g_score[i, j, k] = ng
                parents[q] = node
                h = max(0.0, float(goal_x_idx - i))
                heapq.heappush(heap, (ng + h, ng, q))
    raise RuntimeError("No full-course route found on this pose grid.")


def plan_full(scenario, wall_margin=0.008):
    xs = torch.arange(-56, 57) * 0.025  # [-1.40, +1.40]
    ys = torch.arange(-34, 35) * 0.025  # [-0.85, +0.85]
    angles = torch.arange(72) * (math.pi / 36)
    shape = (len(xs), len(ys), len(angles))
    grid = torch.cartesian_prod(xs, ys, angles)
    free = torch.cat([
        pose_is_clear(scenario, batch, wall_margin=wall_margin)
        for batch in grid.split(16384)
    ])

    vertices = scenario.payload_vertices_local
    left_extent = (
        vertices[:, 0:1] * angles.cos() - vertices[:, 1:2] * angles.sin()
    ).min(dim=0).values
    left_x = grid[:, 0] + left_extent.repeat(len(xs) * len(ys))
    gate_2_exit = scenario.gate_2_x + scenario.wall_thickness / 2 + scenario.passage_clearance
    goal_line = gate_2_exit + scenario.success_margin_after_gate_2 + 0.015
    goal = (left_x > goal_line).reshape(shape).numpy()
    free = free.reshape(shape).numpy()

    start_x_idx = int(torch.argmin((xs - (-1.08)).abs()).item())
    start_y_idx = int(torch.argmin(ys.abs()).item())
    start_a_idx = 18  # pi/2
    start = (start_x_idx, start_y_idx, start_a_idx)
    if not free[start]:
        raise RuntimeError(f"Start pose {start} is not free.")

    goal_x_idx = int(np.where(goal.any(axis=(1, 2)))[0].min())
    blocked = set()
    for attempt in range(40):
        nodes = astar_search(free, goal, start, blocked, goal_x_idx)
        poses = torch.tensor([(xs[i], ys[j], angles[k]) for i, j, k in nodes])
        # Prepend exact reset pose (-1.08, 0.0, pi/2)
        exact_start = torch.tensor([[-1.08, 0.0, math.pi / 2]])
        full_poses = torch.cat((exact_start, poses), dim=0)
        segments = interpolate(full_poses, samples=11)
        valid = pose_is_clear(
            scenario, segments.reshape(-1, 3), wall_margin=0.0
        ).reshape(segments.shape[:2]).all(dim=1)
        if not valid[0]:
            raise RuntimeError("Initial step from exact reset pose is blocked.")
        bad_edges = (~valid[1:]).nonzero().flatten().tolist()
        if not bad_edges:
            route = torch.cat((segments[:, :-1].reshape(-1, 3), segments[-1, -1:]))
            return full_poses, route
        for edge in bad_edges:
            left, right = nodes[edge], nodes[edge + 1]
            blocked.update(((left, right), (right, left)))

    raise RuntimeError("Failed to verify an interpolated full-course route.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "full_route.json",
    )
    parser.add_argument("--wall-margin", type=float, default=0.008)
    args = parser.parse_args()

    torch.set_num_threads(1)
    scenario = Scenario()
    env = vmas.make_env(
        scenario,
        num_envs=1,
        payload_type="bar",
        curriculum_stage="full-t",
        stem_length=0.94,
        payload_mass_scale=0.2,
    )
    env.reset()
    poses, route = plan_full(scenario, wall_margin=args.wall_margin)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "stem_length": scenario.stem_collision_length,
                "gate_1_x": scenario.gate_1_x,
                "gate_2_x": scenario.gate_2_x,
                "gate_gap_height": scenario.gate_gap_height,
                "wall_margin": args.wall_margin,
                "pose_columns": ["x", "y", "angle_rad"],
                "waypoints": poses.tolist(),
                "samples": route.tolist(),
            },
            file,
            indent=2,
        )
    print(f"Planned {len(poses)} waypoints, {len(route)} collision-free samples -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
