import math

import torch
import vmas

from piano_movers.scenarios.t_piano import Scenario


def test_swept_short_bottom_collision():
    scenario = Scenario()
    env = vmas.make_env(
        scenario, num_envs=2, payload_type="bar", curriculum_stage="short-bottom"
    )
    env.reset()
    stem = scenario.t_stem
    start = torch.tensor([[-0.52, -0.52], [-0.52, 0.0]])
    end = torch.tensor([[0.02, -0.52], [0.02, 0.0]])
    rotations = torch.tensor([[math.pi / 2], [0.0]])
    stem.set_pos(start, batch_index=None)
    stem.set_rot(rotations, batch_index=None)
    scenario._synchronize_t_parts()
    scenario._reset_attached_agents(None)

    # Both endpoints are clear. Only the first route crosses solid wall.
    assert not scenario._payload_overlaps_walls(start, rotations).any()
    assert not scenario._payload_overlaps_walls(end, rotations).any()
    scenario.pre_step()
    stem.set_pos(end, batch_index=None)
    scenario.post_step()
    torch.testing.assert_close(stem.state.pos[0], start[0])
    torch.testing.assert_close(stem.state.pos[1], end[1])
    assert not scenario._payload_overlaps_walls(stem.state.pos, stem.state.rot).any()


if __name__ == "__main__":
    test_swept_short_bottom_collision()
    print("Short-bottom swept collision test passed")
