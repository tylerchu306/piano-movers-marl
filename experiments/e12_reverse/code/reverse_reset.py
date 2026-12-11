import json

import torch

from piano_movers.scenarios.t_piano import Scenario
from scripts.check_reverse_gate2 import pose_is_clear

from .check_dynamics import EXPERIMENT, LEVELS
from .plan_gate2 import head_centers


class ReverseResetScenario(Scenario):
    def __init__(self, level):
        super().__init__()
        if level not in LEVELS:
            raise ValueError(f"Unknown reverse curriculum level {level}.")
        self.level = level
        self.reset_pool = None

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        if self.reset_pool is None:
            self.reset_pool = self._build_reset_pool()

        stem = self.t_stem
        rows = slice(None) if env_index is None else env_index
        sample_shape = (self.world.batch_dim,) if env_index is None else ()
        indices = torch.randint(len(self.reset_pool), sample_shape, device=self.world.device)
        poses = self.reset_pool[indices]
        stem.set_pos(poses[..., :2], batch_index=env_index)
        stem.set_rot(poses[..., 2:], batch_index=env_index)
        self._synchronize_t_parts(env_index=env_index)
        self._reset_attached_agents(env_index)

        vertices = self.payload_vertices_world()
        min_x = vertices[..., 0].amin(dim=1)
        self.task_stage[rows] = 1
        self.previous_passage_stage[rows] = 1
        self.previous_payload_min_x[rows] = min_x[rows]
        self.previous_payload_center_x[rows] = stem.state.pos[rows, 0]
        self.previous_robot_mean_x[rows] = self._robot_mean_x()[rows]
        self.previous_crossing_potential[rows] = self.gate_crossing_potential(vertices)[rows]
        self.payload_min_x = min_x

    def _build_reset_pool(self):
        if (
            self.curriculum_stage != "full-t"
            or self.n_agents != 2
            or self.attachment_mode != "fixed"
            or self.stem_collision_length != 0.94
            or self.gate_gap_height != 0.48
        ):
            raise ValueError("Reverse resets require the two-agent full-T route geometry.")

        route = json.loads((EXPERIMENT / "gate2_route.json").read_text(encoding="utf-8"))
        center = LEVELS[self.level]
        poses = torch.tensor(
            route["samples"][max(0, center - 10):center + 11],
            device=self.world.device,
        ).unique(dim=0)
        gate_offset = self.wall_thickness / 2 + self.passage_clearance
        gate_1_exit = self.gate_1_x + gate_offset
        gate_2_exit = self.gate_2_x + gate_offset
        vertices = self.payload_vertices_world(poses[:, :2], poses[:, 2:3])
        min_x = vertices[..., 0].amin(dim=1)
        keep = pose_is_clear(self, poses) & (min_x > gate_1_exit) & (min_x <= gate_2_exit)
        short, long = head_centers(poses, self.stem_collision_length)
        if self.level == "R0":
            keep &= (short[:, 0] >= self.gate_2_x) & (long[:, 0] >= self.gate_2_x)
        else:
            keep &= (short[:, 0] < self.gate_2_x) & (long[:, 0] < self.gate_2_x)
        pool = poses[keep]
        if len(pool) < 2:
            raise ValueError(f"{self.level} needs at least two clear gate-2 reset poses.")
        return pool
