import argparse
import json
import math
from collections import deque
from pathlib import Path

import torch
import vmas

from piano_movers.scenarios.t_piano import Scenario
from scripts.check_reverse_gate2 import pose_is_clear


def search(free, enters_short, enters_long, goal, start, blocked):
    """Search (x index, y index, angle index, short head already crossed)."""
    nx, ny, na = free.shape
    queue = deque([start])
    parents = {start: None}
    while queue:
        node = queue.popleft()
        x, y, a, short_crossed = node
        if short_crossed and goal[x, y, a]:
            route = []
            while node is not None:
                route.append(node)
                node = parents[node]
            return route[::-1]
        for q in ((x+1,y,a), (x-1,y,a), (x,y+1,a), (x,y-1,a),
                  (x,y,(a+1)%na), (x,y,(a-1)%na)):
            i, j, k = q
            if not (0 <= i < nx and 0 <= j < ny and free[q]):
                continue
            if (node[:3], q) in blocked:
                continue
            # Require a pose with the short head over the plane and the long head
            # still behind it before allowing the long head to cross.
            if not short_crossed and enters_long[q]:
                continue
            neighbor = (*q, short_crossed or bool(enters_short[q]))
            if neighbor not in parents:
                parents[neighbor] = node
                queue.append(neighbor)
    raise RuntimeError("No short-head-first route found on this pose grid.")


def interpolate(poses, samples=11):
    alpha = torch.linspace(0, 1, samples)[None, :, None]
    position = torch.lerp(poses[:-1, None, :2], poses[1:, None, :2], alpha)
    turn = torch.remainder(poses[1:, 2:] - poses[:-1, 2:] + math.pi, 2 * math.pi) - math.pi
    angle = poses[:-1, None, 2:] + alpha * turn[:, None, :]
    return torch.cat((position, angle), dim=-1)


def head_centers(poses, stem_length):
    axis = torch.stack((poses[..., 2].cos(), poses[..., 2].sin()), dim=-1)
    offset = axis * (stem_length / 2)
    return poses[..., :2] - offset, poses[..., :2] + offset


def first_crossing(head, gate_x, gate_y, gap_height):
    for i in ((head[:-1, 0] < gate_x) & (head[1:, 0] >= gate_x)).nonzero().flatten():
        start, end = head[i], head[i + 1]
        fraction = (gate_x - start[0]) / (end[0] - start[0])
        y = torch.lerp(start[1], end[1], fraction).item()
        if abs(y - gate_y) < gap_height / 2:
            return {"sample": i.item(), "fraction": fraction.item(), "y": y}
    raise RuntimeError("A head never crosses the open part of gate 2.")


def plan(scenario):
    # Place the reset just beyond gate 1, with both heads still left of gate 2.
    xs = torch.arange(-10, 61) * 0.025
    ys = torch.arange(-36, 37) * 0.025
    angles = torch.arange(72) * (math.pi / 36)
    shape = (len(xs), len(ys), len(angles))
    grid = torch.cartesian_prod(xs, ys, angles)
    free = torch.cat([pose_is_clear(scenario, batch) for batch in grid.split(8192)])
    short, long = head_centers(grid, scenario.stem_collision_length)
    gate_x = scenario.gate_2_x
    enters_short = (short[:, 0] >= gate_x).reshape(shape).numpy()
    enters_long = (long[:, 0] >= gate_x).reshape(shape).numpy()
    vertices = scenario.payload_vertices_local
    left_extent = (
        vertices[:, 0:1] * angles.cos() - vertices[:, 1:2] * angles.sin()
    ).min(dim=0).values
    left_x = grid[:, 0] + left_extent.repeat(len(xs) * len(ys))
    gate_exit = gate_x + scenario.wall_thickness / 2 + scenario.passage_clearance
    goal = (left_x > gate_exit + scenario.success_margin_after_gate_2).reshape(shape).numpy()
    start = (18, 36, 18, False)  # (0.20, 0.0, pi/2)
    free = free.reshape(shape).numpy()
    gate1_exit = scenario.gate_1_x + scenario.wall_thickness / 2 + scenario.passage_clearance
    if not free[start[:3]] or xs[start[0]] + left_extent[start[2]] <= gate1_exit:
        raise RuntimeError("The chamber start pose is not clear of gate 1.")

    blocked = set()
    for _ in range(30):
        nodes = search(free, enters_short, enters_long, goal, start, blocked)
        poses = torch.tensor([(xs[i], ys[j], angles[k]) for i, j, k, _ in nodes])
        segments = interpolate(poses)
        valid = pose_is_clear(scenario, segments.reshape(-1, 3)).reshape(segments.shape[:2]).all(dim=1)
        for edge in (~valid).nonzero().flatten().tolist():
            left, right = (node[:3] for node in nodes[edge:edge+2])
            blocked.update(((left, right), (right, left)))
        if not valid.all():
            continue

        # Each segment includes its start; omit repeated endpoints in the saved route.
        route = torch.cat((segments[:, :-1].reshape(-1, 3), segments[-1, -1:]))
        short, long = head_centers(route, scenario.stem_collision_length)
        crossing_args = (gate_x, scenario.gate_center_y, scenario.gate_gap_height)
        short_event = first_crossing(short, *crossing_args)
        long_event = first_crossing(long, *crossing_args)
        if short_event["sample"] + short_event["fraction"] >= long_event["sample"] + long_event["fraction"]:
            edge = long_event["sample"] // (segments.shape[1] - 1)
            left, right = (node[:3] for node in nodes[edge:edge+2])
            blocked.add((left, right))
            continue
        return poses, route, short_event, long_event

    raise RuntimeError("No interpolated route passed all collision and crossing checks.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "gate2_route.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new --output path.")

    torch.set_num_threads(1)
    scenario = Scenario()
    env = vmas.make_env(scenario, num_envs=1, payload_type="bar",
                        curriculum_stage="full-t", stem_length=0.94, payload_mass_scale=0.2)
    env.reset()
    poses, route, short_event, long_event = plan(scenario)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump({
            "stem_length": scenario.stem_collision_length, "gate_2_x": scenario.gate_2_x,
            "gate_gap_height": scenario.gate_gap_height, "pose_columns": ["x", "y", "angle_rad"],
            "waypoints": poses.tolist(), "samples": route.tolist(),
            "short_head_crossing": short_event, "long_head_crossing": long_event,
        }, file, indent=2)
    print(f"Verified {len(poses)} waypoints and {len(route)} collision-free samples")
    print(f"Short head crosses at {short_event}; long head crosses at {long_event}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
