import math

import torch
import vmas

from piano_movers.scenarios.t_piano import Scenario


def pose_is_clear(scenario, poses):
    """Check [x, y, angle in radians] poses against walls for the payload and both grips."""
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
    radius = scenario.agent_radius + 0.001
    robots_clear = (wall_dist_sq > radius**2).all(dim=(-2, -1))
    payload_clear = ~scenario._payload_overlaps_walls(position, angle)
    return payload_clear & robots_clear


if __name__ == "__main__":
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

    poses = torch.tensor([
        [-1.08, 0.0, math.pi / 2],
        [scenario.gate_2_x, 0.0, 0.0],
        [scenario.gate_2_x, 0.4, 0.0],
    ])
    result = pose_is_clear(scenario, poses).tolist()
    print(result)
    assert result == [True, True, False]
