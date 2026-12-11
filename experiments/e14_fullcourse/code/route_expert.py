"""Shortcut full_route.json with collision checks and test fast dynamic PD expert."""

import json
import math
from pathlib import Path

import torch
import vmas

from piano_movers.scenarios.t_piano import Scenario
from experiments.e14_fullcourse.code.plan_full import interpolate, pose_is_clear


SETTINGS = {
    "payload_type": "bar",
    "curriculum_stage": "full-t",
    "observation_mode": "map",
    "attachment_mode": "fixed",
    "stem_length": 0.94,
    "payload_mass_scale": 0.2,
    "agent_wall_penalty": 0.05,
    "robot_progress_scale": 0.5,
    "time_penalty": 0.01,
    "max_steps": 500,
}


def heading_error(target, actual):
    return torch.remainder(target - actual + math.pi, 2 * math.pi) - math.pi


def shortcut_and_resample(scenario: Scenario, waypoints: torch.Tensor, wall_margin: float = 0.004) -> torch.Tensor:
    """Greedily skip intermediate waypoints whenever the direct interpolated segment is clear."""
    pts = [waypoints[0]]
    i = 0
    n = len(waypoints)
    while i < n - 1:
        best_j = i + 1
        # Binary/linear scan from farthest reachable waypoint
        for j in range(n - 1, i + 1, -1):
            pair = torch.stack((waypoints[i], waypoints[j]), dim=0)
            dist = (waypoints[j, :2] - waypoints[i, :2]).norm().item()
            ang = abs(heading_error(waypoints[j, 2], waypoints[i, 2]).item())
            steps = max(11, int(math.ceil(max(dist / 0.012, ang / 0.03))))
            seg = interpolate(pair, samples=steps).squeeze(0)
            if pose_is_clear(scenario, seg, wall_margin=wall_margin).all():
                best_j = j
                break
        pts.append(waypoints[best_j])
        i = best_j
    smooth_wp = torch.stack(pts, dim=0)

    # Resample at uniform ~0.01m / ~0.02rad arc length so lookahead is constant speed.
    dense = [smooth_wp[0:1]]
    for k in range(len(smooth_wp) - 1):
        pair = smooth_wp[k : k + 2]
        dist = (pair[1, :2] - pair[0, :2]).norm().item()
        ang = abs(heading_error(pair[1, 2], pair[0, 2]).item())
        arc = math.hypot(dist, 0.45 * ang)
        n_seg = max(2, int(math.ceil(arc / 0.01)))
        seg = interpolate(pair, samples=n_seg + 1).squeeze(0)[1:]
        dense.append(seg)
    return smooth_wp, torch.cat(dense, dim=0)


class RouteExpert:
    """Fast lookahead PD force controller tracking a smoothed full-course route."""

    def __init__(self, route: torch.Tensor, lookahead: int = 18, search_window: int = 60):
        self.route = route
        self.lookahead = lookahead
        self.search_window = search_window
        self.progress = None

    def reset(self, batch_size: int, poses: torch.Tensor | None = None, device=None):
        if poses is not None:
            device = poses.device
        if device is not None and self.route.device != device:
            self.route = self.route.to(device)
        if poses is None:
            self.progress = torch.zeros(batch_size, dtype=torch.long, device=self.route.device)
        else:
            pos_dist = (poses[:, None, :2] - self.route[None, :, :2]).square().sum(dim=-1)
            ang_dist = heading_error(self.route[None, :, 2], poses[:, None, 2]).square() * 0.20
            self.progress = (pos_dist + ang_dist).argmin(dim=1)

    def act(self, scenario: Scenario) -> torch.Tensor:
        stem = scenario.t_stem
        device = stem.state.pos.device
        batch_size = stem.state.pos.shape[0]
        if self.route.device != device:
            self.route = self.route.to(device)
        if self.progress is None or len(self.progress) != batch_size or self.progress.device != device:
            poses = torch.cat((stem.state.pos, stem.state.rot), dim=1)
            self.reset(batch_size, poses, device=device)

        n = len(self.route)
        # Vectorized local window search on device
        offsets = torch.arange(-12, self.search_window, device=device)
        cand_idx = (self.progress[:, None] + offsets[None, :]).clamp(0, n - 1)
        seg = self.route[cand_idx]  # [B, W, 3]
        d_pos = (seg[:, :, :2] - stem.state.pos[:, None, :]).square().sum(dim=-1)
        d_ang = heading_error(seg[:, :, 2], stem.state.rot[:, 0:1]).square() * 0.20
        best = (d_pos + d_ang).argmin(dim=1)
        self.progress = cand_idx[torch.arange(batch_size, device=device), best]

        target_idx = (self.progress + self.lookahead).clamp_max(n - 1)
        target = self.route[target_idx]
        pos_err = target[:, :2] - stem.state.pos
        angle = stem.state.rot[:, 0]
        ang_err = heading_error(target[:, 2], angle)

        translation = 22.0 * pos_err - 1.8 * stem.state.vel
        rotation = 8.0 * ang_err - 0.55 * stem.state.ang_vel[:, 0]
        tangent = torch.stack((-angle.sin(), angle.cos()), dim=1)
        torque_force = rotation[:, None] * tangent
        actions = torch.stack((translation - torque_force, translation + torque_force), dim=1)
        scale = actions.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1.0)
        return (actions / scale) * 0.96


def main():
    torch.set_num_threads(1)
    exp_dir = Path(__file__).resolve().parents[1]
    raw_data = json.loads((exp_dir / "full_route.json").read_text(encoding="utf-8"))
    waypoints = torch.tensor(raw_data["waypoints"], dtype=torch.float32)

    scenario = Scenario()
    env = vmas.make_env(scenario, num_envs=1, terminated_truncated=True, **SETTINGS)
    env.reset(seed=0)

    smooth_wp, route = shortcut_and_resample(scenario, waypoints, wall_margin=0.004)
    print(f"Shortened {len(waypoints)} -> {len(smooth_wp)} waypoints, {len(route)} uniform samples", flush=True)
    (exp_dir / "smooth_route.json").write_text(
        json.dumps({"waypoints": smooth_wp.tolist(), "samples": route.tolist()}, indent=2),
        encoding="utf-8",
    )

    expert = RouteExpert(route, lookahead=18)
    expert.reset(1)
    total_r = 0.0
    for step in range(1, SETTINGS["max_steps"] + 1):
        actions = expert.act(scenario)
        _, rewards, terminated, truncated, _ = env.step(list(actions.unbind(dim=1)))
        total_r += rewards[0][0].item()
        if step % 40 == 0 or terminated[0] or truncated[0]:
            pos = scenario.t_stem.state.pos[0].tolist()
            rot = math.degrees(scenario.t_stem.state.rot[0, 0].item())
            print(
                f"step={step:3d} stage={scenario.task_stage[0].item()} "
                f"succ={terminated[0].item()} prog={expert.progress[0].item()}/{len(route)} "
                f"pos=({pos[0]:+.3f},{pos[1]:+.3f}) rot={rot:+6.1f}deg ret={total_r:+.2f}",
                flush=True,
            )
        if terminated[0] or truncated[0]:
            break


if __name__ == "__main__":
    main()
