"""VMAS environment for cooperative transport of an asymmetric rigid payload."""

from __future__ import annotations

import math
from typing import List, Optional, TYPE_CHECKING

import torch
import torch.nn.functional as F

from vmas import render_interactively
from vmas.simulator.core import Agent, Box, Landmark, Sphere, World
from vmas.simulator.joints import Joint
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.utils import Color, ScenarioUtils

if TYPE_CHECKING:
    from vmas.simulator.rendering import Geom

CURRICULUM_STAGES = ("straight", "short-bottom", "long-top", "full-t")
CURRICULUM_STEM_LENGTH = 0.70


class Scenario(BaseScenario):
    """Cooperative transport with a straight bar or an asymmetric T payload."""

    def make_world(
        self,
        batch_dim: int,
        device: torch.device,
        **kwargs,
    ) -> World:
        self.payload_type = kwargs.pop("payload_type", "t")
        if self.payload_type not in {"t", "bar"}:
            raise ValueError("payload_type must be 't' or 'bar'.")
        self.curriculum_stage = kwargs.pop("curriculum_stage", "straight")
        self.observation_mode = kwargs.pop("observation_mode", "vector")
        if self.observation_mode not in {"vector", "map"}:
            raise ValueError("observation_mode must be 'vector' or 'map'.")
        if self.observation_mode == "map" and self.payload_type != "bar":
            raise ValueError("Map observations require the two-agent bar curriculum.")
        if self.curriculum_stage not in CURRICULUM_STAGES:
            raise ValueError("Unknown curriculum stage.")
        if self.curriculum_stage != "straight" and self.payload_type != "bar":
            raise ValueError("Crossbar curriculum stages require payload_type='bar'.")
        self.payload_angle_offset = 0.0 if self.payload_type == "bar" else math.pi / 2
        fixed_agent_count = 2 if self.payload_type == "bar" else 6
        self.n_agents = kwargs.pop("n_agents", fixed_agent_count)
        self.attachment_mode = kwargs.pop("attachment_mode", "fixed")
        agent_wall_penalty = kwargs.pop("agent_wall_penalty", None)
        self.robot_progress_scale = kwargs.pop("robot_progress_scale", 0.0)
        self.time_penalty = kwargs.pop("time_penalty", 0.002)
        self.payload_mass_scale = kwargs.pop("payload_mass_scale", 1.0)
        stem_length = kwargs.pop("stem_length", None)
        ScenarioUtils.check_kwargs_consumed(kwargs)
        if stem_length is not None and (
            self.payload_type != "bar" or not math.isfinite(stem_length) or stem_length <= 0
        ):
            raise ValueError("stem_length must be positive and finite and requires payload_type='bar'.")
        if not math.isfinite(self.payload_mass_scale) or self.payload_mass_scale <= 0:
            raise ValueError("payload_mass_scale must be positive and finite.")
        for name in ("robot_progress_scale", "time_penalty"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")

        if self.n_agents < 2:
            raise ValueError("The cooperative task requires at least two agents.")
        if self.attachment_mode not in {"none", "fixed"}:
            raise ValueError(
                "attachment_mode must be either 'none' or 'fixed', "
                f"got {self.attachment_mode!r}."
            )
        if self.payload_type == "bar" and self.attachment_mode != "fixed":
            raise ValueError("The bar curriculum requires fixed attachment.")
        if self.attachment_mode == "fixed" and self.n_agents != fixed_agent_count:
            raise ValueError(f"This layout requires exactly {fixed_agent_count} agents.")

        self.x_semidim = 1.60
        self.y_semidim = 1.00
        self.wall_thickness = 0.08
        self.agent_radius = 0.055
        self.success_margin_after_gate_2 = 0.08

        # User-facing dimensions.  The middle stem is centred on two parallel
        # crossbars; the upper and lower crossbars deliberately differ in length.
        is_curriculum = self.payload_type == "bar"
        self.top_bar_length = (
            0.60 if not is_curriculum or self.curriculum_stage in {"long-top", "full-t"} else 0.0
        )
        self.bottom_bar_length = (
            0.30 if not is_curriculum or self.curriculum_stage in {"short-bottom", "full-t"} else 0.0
        )
        self.guard_payload_walls = is_curriculum and self.curriculum_stage != "straight"
        self.crossbar_length_scale = 0.60
        self.middle_stem_length = 0.75
        self.t_thickness = 0.08
        # Fixed-attachment MAPPO interface dimensions.
        self.observation_dim = 20 + 4 * (self.n_agents - 1)
        self.global_state_dim = 16 + 5 * self.n_agents
        if is_curriculum:
            self.observation_dim += 2
            self.global_state_dim += 2
        self.map_shape = (4, 42, 66) if self.observation_mode == "map" else None
        if self.map_shape is not None:
            self.observation_dim = math.prod(self.map_shape) + 7
        self.action_dim = 2

        # Potential-based reward shaping.  Centre progress does not punish a
        # useful rotation merely because the leftmost payload corner moves back.
        self.progress_reward_scale = 3.0
        self.crossing_reward_scale = 5.0
        self.gate_passage_bonus = 5.0
        self.success_bonus = 30.0
        self.control_penalty_scale = 0.0001
        self.agent_wall_penalty = 0.01 if is_curriculum else 0.0
        if agent_wall_penalty is not None:
            if not math.isfinite(agent_wall_penalty) or agent_wall_penalty < 0:
                raise ValueError("agent_wall_penalty must be finite and nonnegative.")
            self.agent_wall_penalty = agent_wall_penalty
        self.crossing_temperature = 0.06

        # Distance between the two crossbar centrelines.  Extending the middle
        # collision box to both centrelines makes all three boxes overlap cleanly.
        self.reward_progress = torch.zeros(batch_dim, device=device)
        self.reward_crossing = torch.zeros(batch_dim, device=device)
        self.reward_passage = torch.zeros(batch_dim, device=device)
        self.reward_success = torch.zeros(batch_dim, device=device)
        self.reward_time = torch.zeros(batch_dim, device=device)
        self.reward_control = torch.zeros(batch_dim, device=device)
        self.reward_agent_wall = torch.zeros(batch_dim, device=device)
        self.reward_robot_progress = torch.zeros(batch_dim, device=device)
        self.crossbar_center_distance = self.middle_stem_length + self.t_thickness
        half_t = self.t_thickness / 2
        half_d = self.crossbar_center_distance / 2
        top_half = self.top_bar_length / 2
        bottom_half = self.bottom_bar_length / 2

        self.payload_vertices_local = torch.tensor(
            [
                # Thanh ngang trên
                [-top_half,     half_d + half_t],
                [ top_half,     half_d + half_t],
                [ top_half,     half_d - half_t],
                [-top_half,     half_d - half_t],

                # Thanh giữa
                [-half_t,       half_d],
                [ half_t,       half_d],
                [ half_t,      -half_d],
                [-half_t,      -half_d],

                # Thanh ngang dưới
                [-bottom_half, -half_d + half_t],
                [ bottom_half, -half_d + half_t],
                [ bottom_half, -half_d - half_t],
                [-bottom_half, -half_d - half_t],
            ],
            dtype=torch.float32,
            device=device,
        )
        self.stem_collision_length = self.crossbar_center_distance
        if self.payload_type == "bar":
            self.stem_collision_length = CURRICULUM_STEM_LENGTH if stem_length is None else stem_length
            half_length = self.stem_collision_length / 2
            vertices = [
                [-half_length, -half_t],
                [half_length, -half_t],
                [half_length, half_t],
                [-half_length, half_t],
            ]
            for side, crossbar_half in ((1, top_half), (-1, bottom_half)):
                if crossbar_half == 0:
                    continue
                # At reset the stem points up; local X selects the upper or lower end.
                center_x = side * half_length
                vertices.extend([
                    [center_x - half_t, -crossbar_half],
                    [center_x + half_t, -crossbar_half],
                    [center_x + half_t, crossbar_half],
                    [center_x - half_t, crossbar_half],
                ])
            self.payload_vertices_local = self.payload_vertices_local.new_tensor(vertices)

        world = World(
            batch_dim,
            device,
            dt=0.05,
            substeps=8,
            drag=0.10 if self.payload_type == "bar" else 0.25,
            collision_force=1800,
            joint_force=1800,
            torque_constraint_force=80,
            x_semidim=self.x_semidim,
            y_semidim=self.y_semidim,
        )

        self.viewer_zoom = 1.75
        self.render_origin = (0.0, 0.0)
        self.plot_grid = False
        self.grid_spacing = 0.10
        self.visualize_semidims = False

        for index in range(self.n_agents):
            agent = Agent(
                name=f"agent_{index}",
                shape=Sphere(radius=self.agent_radius),
                collide=True,
                movable=True,
                silent=True,
                mass=1.0,
                color=Color.BLUE,
                u_range=1.0,
                u_multiplier=0.80,
                max_speed=0.70,
                render_action=True,
            )
            world.add_agent(agent)

        self.t_stem = Landmark(
            name="long_bar" if self.payload_type == "bar" else "t_middle_stem",
            shape=Box(length=self.stem_collision_length, width=self.t_thickness),
            movable=True,
            rotatable=True,
            collide=True,
            mass=3.0 * self.payload_mass_scale,
            color=Color.RED,
        )
        world.add_landmark(self.t_stem)
        if self.payload_type == "bar":
            self.payload_parts = (self.t_stem,)
            payload_offsets = [0.0]
            for side, name, length in (
                (1, "long_top_bar", self.top_bar_length),
                (-1, "short_bottom_bar", self.bottom_bar_length),
            ):
                if length == 0:
                    continue
                crossbar = Landmark(
                    name=name,
                    shape=Box(length=length, width=self.t_thickness),
                    movable=True,
                    rotatable=True,
                    collide=True,
                    mass=self.t_stem.mass * length / CURRICULUM_STEM_LENGTH,
                    color=Color.RED,
                )
                if side == 1:
                    self.t_top_bar = crossbar
                else:
                    self.t_bottom_bar = crossbar
                payload_offsets.append(side * self.stem_collision_length / 2)
                world.add_landmark(crossbar)
                self.payload_parts += (crossbar,)
                world.add_joint(Joint(
                    self.t_stem,
                    crossbar,
                    anchor_a=(float(side), 0.0),
                    anchor_b=(0.0, 0.0),
                    dist=0.0,
                    rotate_a=False,
                    rotate_b=False,
                    fixed_rotation_a=math.pi / 2,
                    fixed_rotation_b=math.pi / 2,
                ))
        else:
            self.t_top_bar = Landmark(
                name="t_top_bar",
                shape=Box(length=self.top_bar_length, width=self.t_thickness),
                movable=True,
                rotatable=True,
                collide=True,
                mass=2.0 * self.payload_mass_scale,
                color=Color.RED,
            )
            self.t_bottom_bar = Landmark(
                name="t_bottom_bar",
                shape=Box(length=self.bottom_bar_length, width=self.t_thickness),
                movable=True,
                rotatable=True,
                collide=True,
                mass=2.0 * self.payload_mass_scale,
                color=Color.RED,
            )
            world.add_landmark(self.t_top_bar)
            world.add_landmark(self.t_bottom_bar)

            # The three overlapping collision proxies belong to one compound body.
            self.payload_parts = (self.t_stem, self.t_top_bar, self.t_bottom_bar)
            # VMAS has no native compound polygon collision shape.  A zero-distance
            # fixed-angle joint transfers contact forces between collision boxes;
            # post_step() then projects all three poses to an exact rigid body.
            self.top_joint = Joint(
                self.t_stem,
                self.t_top_bar,
                anchor_a=(1.0, 0.0),
                anchor_b=(0.0, 0.0),
                dist=0.0,
                rotate_a=False,
                rotate_b=False,
                fixed_rotation_a=math.pi / 2,
                fixed_rotation_b=math.pi / 2,
            )
            self.bottom_joint = Joint(
                self.t_stem,
                self.t_bottom_bar,
                anchor_a=(-1.0, 0.0),
                anchor_b=(0.0, 0.0),
                dist=0.0,
                rotate_a=False,
                rotate_b=False,
                fixed_rotation_a=math.pi / 2,
                fixed_rotation_b=math.pi / 2,
            )
            world.add_joint(self.top_joint)
            world.add_joint(self.bottom_joint)

        for part in self.payload_parts:
            part.collision_filter = lambda entity, parts=self.payload_parts: entity not in parts

        # Fixed-attachment baseline.  Each agent is connected to one predefined
        # point on the compound payload by a short, freely rotating tether.  The
        # physical action stays two-dimensional: an agent pulls by moving away
        # from its payload anchor and the joint transmits that force to the body.
        # A zero-distance joint models a firm grip.  A finite-distance VMAS
        # joint behaves like a stiff rod (not a slack rope) and introduced
        # noticeable constraint stretch in this compound-body setup.
        self.attachment_tether_length = 0.0
        if self.payload_type == "bar":
            self.attachment_specs = [
                (world.agents[0], self.t_stem, (-1.0, 0.0), (-1.0, 0.0)),
                (world.agents[1], self.t_stem, (1.0, 0.0), (1.0, 0.0)),
            ]
        elif self.attachment_mode == "fixed":
            self.attachment_specs = [
                # agent, payload part, payload anchor, outward direction (part-local)
                (world.agents[0], self.t_top_bar, (-1.0, 0.0), (-1.0, 0.0)),
                (world.agents[1], self.t_top_bar, (1.0, 0.0), (1.0, 0.0)),
                (world.agents[2], self.t_bottom_bar, (-1.0, 0.0), (-1.0, 0.0)),
                (world.agents[3], self.t_bottom_bar, (1.0, 0.0), (1.0, 0.0)),
                (world.agents[4], self.t_stem, (0.0, 1.0), (0.0, 1.0)),
                (world.agents[5], self.t_stem, (0.0, -1.0), (0.0, -1.0)),
            ]
        else:
            self.attachment_specs = []
        self.attachment_joints: list[Joint] = []
        if self.attachment_mode == "fixed":
            for agent in world.agents:
                agent.collision_filter = (
                    lambda entity, parts=self.payload_parts: entity not in parts
                )
            for agent, payload_part, payload_anchor, _ in self.attachment_specs:
                attachment_joint = Joint(
                    agent,
                    payload_part,
                    anchor_a=(0.0, 0.0),
                    anchor_b=payload_anchor,
                    dist=self.attachment_tether_length,
                    rotate_a=True,
                    rotate_b=True,
                    collidable=False,
                    width=0.0,
                )
                world.add_joint(attachment_joint)
                self.attachment_joints.append(attachment_joint)

        self._static_specs: list[tuple[Landmark, tuple[float, float], float]] = []

        # Task geometry
        self.gate_1_x = -0.25
        self.gate_2_x = 0.65
        self.gate_center_y = 0.0
        self.gate_gap_height = 0.48
        self.passage_clearance = 0.01

        # Target pose
        self.goal_x = 1.15
        self.goal_y = 0.0
        self.goal_angle = 0.0

        # Success tolerances
        self.goal_position_tolerance = 0.12
        self.goal_angle_tolerance = math.radians(10)
        self.goal_speed_tolerance = 0.10
        self.goal_angular_speed_tolerance = 0.15




        self._build_boundaries_and_gates(world)
        self._wall_centers = torch.tensor(
            [position for _, position, _ in self._static_specs], device=device
        )
        # All gate walls and room boundaries are axis-aligned rectangles.
        self._wall_half_sizes = torch.tensor([
            (wall.shape.width / 2, wall.shape.length / 2)
            if abs(math.sin(angle)) > 0.5
            else (wall.shape.length / 2, wall.shape.width / 2)
            for wall, _, angle in self._static_specs
        ], device=device)
        if self.guard_payload_walls:
            self._payload_box_offsets = torch.tensor(payload_offsets, device=device)
            self._payload_box_half_sizes = torch.tensor([
                (part.shape.length / 2, part.shape.width / 2)
                for part in self.payload_parts
            ], device=device)
        if self.map_shape is not None:
            self._build_observation_map(device)
        self._cached_map_parts = None
        self._gate_exit_x = torch.tensor(
            [
                self.gate_1_x + self.wall_thickness / 2 + self.passage_clearance,
                self.gate_2_x + self.wall_thickness / 2 + self.passage_clearance,
            ],
            device=device,
            dtype=torch.float32,
        )
        self._crossbar_lengths = torch.tensor(
            [self.top_bar_length, self.bottom_bar_length],
            device=device,
            dtype=torch.float32,
        ) / self.crossbar_length_scale
        self._gate_1_pos = torch.tensor(
            [self.gate_1_x, self.gate_center_y],
            device=device,
            dtype=torch.float32,
        )
        self._gate_2_pos = torch.tensor(
            [self.gate_2_x, self.gate_center_y],
            device=device,
            dtype=torch.float32,
        )

        self.goal = Landmark(
            name="goal_region",
            shape=Box(length=0.36, width=0.52),
            movable=False,
            collide=False,
            color=Color.GREEN,
        )
        world.add_landmark(self.goal)
        self.goal.is_rendering.fill_(False)

        self.shared_reward = torch.zeros(batch_dim, device=device)


        self.task_stage = torch.zeros(
            batch_dim,
            dtype=torch.long,
            device=device,
        )

        self.success = torch.zeros(
            batch_dim,
            dtype=torch.bool,
            device=device,
        )
        self.absolute_position_scale = torch.tensor(
            [world.x_semidim, world.y_semidim],
            device=device,
        )

        # Hiệu giữa hai vị trí có thể trải dài toàn bộ chiều rộng thế giới
        self.relative_position_scale = torch.tensor(
            [2 * world.x_semidim, 2 * world.y_semidim],
            device=device,
        )

        self.linear_velocity_scale = 1.0
        self.relative_velocity_scale = 2.0
        self.angular_velocity_scale = 2.0
        self.previous_payload_min_x = torch.zeros(
            batch_dim,
            device=device,
        )
        self.previous_payload_center_x = torch.zeros(batch_dim, device=device)
        self.previous_robot_mean_x = torch.zeros(batch_dim, device=device)
        self.previous_crossing_potential = torch.zeros(batch_dim, device=device)

        self.previous_passage_stage = torch.zeros(
            batch_dim,
            dtype=torch.long,
            device=device,
        )

        self.previous_success = torch.zeros(
            batch_dim,
            dtype=torch.bool,
            device=device,
        )

        return world

    def _add_static_box(
        self,
        world: World,
        name: str,
        length: float,
        width: float,
        position: tuple[float, float],
        rotation: float = 0.0,
    ) -> None:
        wall = Landmark(
            name=name,
            shape=Box(length=length, width=width),
            movable=False,
            rotatable=False,
            collide=True,
            color=Color.BLACK,
        )
        world.add_landmark(wall)
        self._static_specs.append((wall, position, rotation))

    def _add_vertical_gate(
        self,
        world: World,
        name: str,
        x: float,
        gap_center: float,
        gap_height: float,
    ) -> None:
        gap_bottom = gap_center - gap_height / 2
        gap_top = gap_center + gap_height / 2

        lower_length = gap_bottom + self.y_semidim
        upper_length = self.y_semidim - gap_top
        lower_center = (-self.y_semidim + gap_bottom) / 2
        upper_center = (gap_top + self.y_semidim) / 2

        self._add_static_box(
            world,
            f"{name}_lower",
            lower_length,
            self.wall_thickness,
            (x, lower_center),
            math.pi / 2,
        )
        self._add_static_box(
            world,
            f"{name}_upper",
            upper_length,
            self.wall_thickness,
            (x, upper_center),
            math.pi / 2,
        )

    def _build_boundaries_and_gates(self, world: World) -> None:
        # Outer corridor.
        self._add_static_box(
            world,
            "boundary_top",
            2 * self.x_semidim + self.wall_thickness,
            self.wall_thickness,
            (0.0, self.y_semidim),
        )
        self._add_static_box(
            world,
            "boundary_bottom",
            2 * self.x_semidim + self.wall_thickness,
            self.wall_thickness,
            (0.0, -self.y_semidim),
        )
        self._add_static_box(
            world,
            "boundary_left",
            2 * self.y_semidim,
            self.wall_thickness,
            (-self.x_semidim, 0.0),
            math.pi / 2,
        )
        self._add_static_box(
            world,
            "boundary_right",
            2 * self.y_semidim,
            self.wall_thickness,
            (self.x_semidim, 0.0),
            math.pi / 2,
        )

        # Both openings have the same centre, width, and wall rotation: the two
        # narrow gates are parallel and aligned rather than vertically offset.
        self._add_vertical_gate(
            world,
            "gate_1",
            x=self.gate_1_x,
            gap_center=self.gate_center_y,
            gap_height=self.gate_gap_height,
        )

        self._add_vertical_gate(
            world,
            "gate_2",
            x=self.gate_2_x,
            gap_center=self.gate_center_y,
            gap_height=self.gate_gap_height,
        )

    def reset_world_at(self, env_index: Optional[int] = None) -> None:
        self._cached_map_parts = None
        device = self.world.device

        for wall, position, rotation in self._static_specs:
            wall.set_pos(torch.tensor(position, device=device), batch_index=env_index)
            wall.set_rot(torch.tensor([rotation], device=device), batch_index=env_index)

        self.goal.set_pos(
            torch.tensor(
                [self.goal_x, self.goal_y],
                device=device,
                dtype=torch.float32,
            ),
            batch_index=env_index,
        )

        self.goal.set_rot(
            torch.tensor(
                [self.goal_angle],
                device=device,
                dtype=torch.float32,
            ),
            batch_index=env_index,
        )


        payload_center = torch.tensor([-1.08, 0.0], device=device)
        # The gate walls run along Y; rotate the bar before transporting it along X.
        initial_stem_angle = math.pi / 2
        stem_rotation = torch.tensor([initial_stem_angle], device=device)

        # The middle stem is the reference body for the compound payload.
        self.t_stem.set_pos(payload_center, batch_index=env_index)
        self.t_stem.set_rot(stem_rotation, batch_index=env_index)
        self._synchronize_t_parts(env_index=env_index)

        # Hide collision proxies. extra_render() draws one seamless silhouette.
        for part in self.payload_parts:
            part.is_rendering[:] = self.payload_type == "bar"

        if self.attachment_mode == "fixed":
            self._reset_attached_agents(env_index)
        else:
            default_positions = [
                (-1.48, 0.53),
                (-0.68, 0.53),
                (-1.38, -0.53),
                (-0.78, -0.53),
                (-1.48, 0.00),
                (-0.68, 0.00),
            ]
            for index, agent in enumerate(self.world.agents):
                position = default_positions[index % len(default_positions)]
                if index >= len(default_positions):
                    position = (-1.48, -0.65 + 0.13 * (index - len(default_positions)))
                agent.set_pos(
                    torch.tensor(position, device=device), batch_index=env_index
                )
                agent.set_rot(torch.tensor([0.0], device=device), batch_index=env_index)

        # Reset task state before initializing reward memories.  This is
        # especially important for reset_at(), where other vectorized worlds
        # must remain untouched.
        if env_index is None:
            self.task_stage.zero_()
            self.success.zero_()
            self.shared_reward.zero_()
            self.reward_progress.zero_()
            self.reward_crossing.zero_()
            self.reward_passage.zero_()
            self.reward_success.zero_()
            self.reward_time.zero_()
            self.reward_control.zero_()
            self.reward_agent_wall.zero_()
            self.reward_robot_progress.zero_()
        else:
            self.task_stage[env_index] = 0
            self.success[env_index] = False
            self.shared_reward[env_index] = 0.0
            self.reward_progress[env_index] = 0.0
            self.reward_crossing[env_index] = 0.0
            self.reward_passage[env_index] = 0.0
            self.reward_success[env_index] = 0.0
            self.reward_time[env_index] = 0.0
            self.reward_control[env_index] = 0.0
            self.reward_agent_wall[env_index] = 0.0
            self.reward_robot_progress[env_index] = 0.0

        vertices = self.payload_vertices_world()
        current_min_x = vertices[:, :, 0].min(dim=1).values
        current_center_x = self.t_stem.state.pos[:, 0]
        robot_mean_x = self._robot_mean_x()
        current_crossing_potential = self.gate_crossing_potential(vertices)

        if env_index is None:
            self.previous_payload_min_x.copy_(current_min_x)
            self.previous_payload_center_x.copy_(current_center_x)
            self.previous_robot_mean_x.copy_(robot_mean_x)
            self.previous_crossing_potential.copy_(current_crossing_potential)
            self.previous_passage_stage.zero_()
            self.previous_success.zero_()
        else:
            self.previous_payload_min_x[env_index] = current_min_x[env_index]
            self.previous_payload_center_x[env_index] = current_center_x[env_index]
            self.previous_robot_mean_x[env_index] = robot_mean_x[env_index]
            self.previous_crossing_potential[env_index] = (
                current_crossing_potential[env_index]
            )
            self.previous_passage_stage[env_index] = 0
            self.previous_success[env_index] = False

    def _reset_attached_agents(self, env_index: Optional[int]) -> None:
        """Place every agent at its fixed grip point on the payload."""
        for (
            agent,
            payload_part,
            _,
            local_outward_direction,
        ), attachment_joint in zip(self.attachment_specs, self.attachment_joints):
            payload_constraint = attachment_joint.joint_constraints[0]
            anchor_positions = payload_constraint.pos_point(payload_part)

            local_direction = torch.tensor(
                local_outward_direction,
                device=self.world.device,
                dtype=torch.float32,
            )
            part_rotation = payload_part.state.rot
            cos_rotation = torch.cos(part_rotation)
            sin_rotation = torch.sin(part_rotation)
            world_direction = torch.cat(
                [
                    local_direction[0] * cos_rotation
                    - local_direction[1] * sin_rotation,
                    local_direction[0] * sin_rotation
                    + local_direction[1] * cos_rotation,
                ],
                dim=-1,
            )
            agent_positions = (
                anchor_positions
                + self.attachment_tether_length * world_direction
            )

            if env_index is None:
                agent.set_pos(agent_positions, batch_index=None)
            else:
                agent.set_pos(agent_positions[env_index], batch_index=env_index)
            agent.set_rot(
                torch.tensor([0.0], device=self.world.device),
                batch_index=env_index,
            )

    def attachment_distances(self) -> torch.Tensor:
        """Return current agent-to-payload anchor distances as [env, agent]."""
        if self.attachment_mode != "fixed":
            return torch.empty(
                self.world.batch_dim,
                0,
                device=self.world.device,
            )

        distances = []
        for (
            agent,
            payload_part,
            _,
            _,
        ), attachment_joint in zip(self.attachment_specs, self.attachment_joints):
            attachment_constraint = attachment_joint.joint_constraints[0]
            agent_point = attachment_constraint.pos_point(agent)
            payload_point = attachment_constraint.pos_point(payload_part)
            distances.append(torch.linalg.vector_norm(agent_point - payload_point, dim=-1))
        return torch.stack(distances, dim=-1)

    def attachment_vectors(self) -> torch.Tensor:
        """Return payload-anchor minus agent-point vectors as [env, agent, 2]."""
        if self.attachment_mode != "fixed":
            return torch.zeros(
                self.world.batch_dim,
                self.n_agents,
                2,
                device=self.world.device,
            )

        vectors = []
        for (
            agent,
            payload_part,
            _,
            _,
        ), attachment_joint in zip(self.attachment_specs, self.attachment_joints):
            attachment_constraint = attachment_joint.joint_constraints[0]
            agent_point = attachment_constraint.pos_point(agent)
            payload_point = attachment_constraint.pos_point(payload_part)
            vectors.append(payload_point - agent_point)
        return torch.stack(vectors, dim=1)

    def gate_crossing_potential(
        self,
        vertices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Smooth cumulative fraction of the payload lying beyond both gates."""
        if vertices is None:
            vertices = self.payload_vertices_world()

        signed_distance = (
            vertices[:, :, 0].unsqueeze(-1) - self._gate_exit_x.to(vertices.dtype)
        ) / self.crossing_temperature
        return torch.sigmoid(signed_distance).mean(dim=1).sum(dim=-1)

    def _synchronize_t_parts(self, env_index: Optional[int] = None) -> None:
        """Project both crossbars onto the centred stem as one rigid body."""
        if len(self.payload_parts) == 1:
            return
        if env_index is None:
            stem_pos = self.t_stem.state.pos
            stem_vel = self.t_stem.state.vel
            stem_rot = self.t_stem.state.rot
            stem_ang_vel = self.t_stem.state.ang_vel
        else:
            stem_pos = self.t_stem.state.pos[env_index : env_index + 1]
            stem_vel = self.t_stem.state.vel[env_index : env_index + 1]
            stem_rot = self.t_stem.state.rot[env_index : env_index + 1]
            stem_ang_vel = self.t_stem.state.ang_vel[env_index : env_index + 1]

        payload_angle = stem_rot - math.pi / 2
        cos_angle = torch.cos(payload_angle)
        sin_angle = torch.sin(payload_angle)

        def project_crossbar(bar: Landmark, signed_offset: float) -> None:
            local_offset = torch.tensor(
                [0.0, signed_offset],
                device=self.world.device,
                dtype=torch.float32,
            ).repeat(stem_pos.shape[0], 1)
            world_offset = torch.cat(
                [
                    local_offset[:, 0:1] * cos_angle
                    - local_offset[:, 1:2] * sin_angle,
                    local_offset[:, 0:1] * sin_angle
                    + local_offset[:, 1:2] * cos_angle,
                ],
                dim=-1,
            )
            tangential_velocity = torch.cat(
                [
                    -stem_ang_vel * world_offset[:, 1:2],
                    stem_ang_vel * world_offset[:, 0:1],
                ],
                dim=-1,
            )
            bar_pos = stem_pos + world_offset
            bar_vel = stem_vel + tangential_velocity

            if env_index is None:
                bar.set_pos(bar_pos, batch_index=None)
                bar.set_rot(payload_angle, batch_index=None)
                bar.set_vel(bar_vel, batch_index=None)
                bar.set_ang_vel(stem_ang_vel, batch_index=None)
            else:
                bar.set_pos(bar_pos.squeeze(0), batch_index=env_index)
                bar.set_rot(payload_angle.squeeze(0), batch_index=env_index)
                bar.set_vel(bar_vel.squeeze(0), batch_index=env_index)
                bar.set_ang_vel(stem_ang_vel.squeeze(0), batch_index=env_index)

        half_distance = self.stem_collision_length / 2
        if self.top_bar_length > 0:
            project_crossbar(self.t_top_bar, half_distance)
        if self.bottom_bar_length > 0:
            project_crossbar(self.t_bottom_bar, -half_distance)

    def _agents_touching_walls(self) -> torch.Tensor:
        """Return one wall-contact flag per environment and agent."""
        positions = torch.stack([agent.state.pos for agent in self.world.agents], dim=1)
        delta = (
            (positions[:, :, None, :] - self._wall_centers).abs()
            - self._wall_half_sizes
        ).clamp_min(0.0)
        return (delta.square().sum(dim=-1) <= self.agent_radius**2).any(dim=-1)

    def _payload_overlaps_walls(self, position, rotation):
        """Separating-axis test of the rigid curriculum footprint at a batch of poses."""
        cos, sin = rotation.cos(), rotation.sin()
        stem_axis = torch.cat((cos, sin), dim=-1)
        centers = position.unsqueeze(-2) + self._payload_box_offsets[:, None] * stem_axis.unsqueeze(-2)

        # Both crossbars have their length axes perpendicular to the stem.
        crossbars = len(self.payload_parts) - 1
        cos, sin = (
            torch.cat((cos, sin.expand(*sin.shape[:-1], crossbars)), dim=-1),
            torch.cat((sin, -cos.expand(*cos.shape[:-1], crossbars)), dim=-1),
        )
        abs_cos, abs_sin = cos.abs().unsqueeze(-1), sin.abs().unsqueeze(-1)
        cos, sin = cos.unsqueeze(-1), sin.unsqueeze(-1)
        half_length, half_width = self._payload_box_half_sizes.unbind(dim=-1)
        half_length, half_width = half_length[:, None], half_width[:, None]
        wall_x, wall_y = self._wall_half_sizes.unbind(dim=-1)
        dx, dy = (centers.unsqueeze(-2) - self._wall_centers).unbind(dim=-1)
        tolerance = 1e-6
        overlaps = (
            (dx.abs() < wall_x + abs_cos * half_length + abs_sin * half_width - tolerance)
            & (dy.abs() < wall_y + abs_sin * half_length + abs_cos * half_width - tolerance)
            & ((cos * dx + sin * dy).abs() < half_length + abs_cos * wall_x + abs_sin * wall_y - tolerance)
            & ((-sin * dx + cos * dy).abs() < half_width + abs_sin * wall_x + abs_cos * wall_y - tolerance)
        )
        return overlaps.any(dim=(-2, -1))

    def _prevent_payload_wall_crossing(self):
        """Reject compound-body moves whose swept footprint intersects a wall."""
        stem = self.t_stem
        previous_pos, previous_rot = self._pre_step_poses[0]
        distance = (stem.state.pos - previous_pos).norm(dim=-1)
        # A bound on the displacement of any point of either box.
        radius = self.stem_collision_length / 2 + max(self.top_bar_length, self.bottom_bar_length) / 2 + self.t_thickness
        rot_diff = stem.state.rot - previous_rot
        rot_delta = torch.atan2(torch.sin(rot_diff), torch.cos(rot_diff))
        travel = distance + radius * rot_delta.abs().squeeze(-1)
        sample_spacing = self.wall_thickness / 8
        max_samples = 64
        valid = torch.isfinite(travel) & (travel <= sample_spacing * max_samples)
        safe_travel = torch.where(valid, travel, 0.0)
        sample_count = max(1, math.ceil(safe_travel.max().item() / sample_spacing))
        alpha = torch.arange(1, sample_count + 1, device=stem.state.pos.device)
        alpha = alpha[:, None, None] / sample_count
        position = torch.lerp(previous_pos, stem.state.pos, alpha)
        rotation = previous_rot + alpha * rot_delta
        blocked = ~valid | self._payload_overlaps_walls(position, rotation).any(dim=0)
        blocked = blocked.unsqueeze(-1)
        for entity, (pos, rot) in zip((stem, *self.world.agents), self._pre_step_poses):
            entity.set_pos(torch.where(blocked, pos, entity.state.pos), batch_index=None)
            entity.set_rot(torch.where(blocked, rot, entity.state.rot), batch_index=None)
            entity.set_vel(torch.where(blocked, 0.0, entity.state.vel), batch_index=None)
            entity.set_ang_vel(torch.where(blocked, 0.0, entity.state.ang_vel), batch_index=None)

    def pre_step(self) -> None:
        if self.guard_payload_walls:
            self._pre_step_poses = [
                (entity.state.pos.clone(), entity.state.rot.clone())
                for entity in (self.t_stem, *self.world.agents)
            ]
        if self.agent_wall_penalty > 0:
            self._wall_contacts_before_step = self._agents_touching_walls()

    def post_step(self) -> None:
        self._cached_map_parts = None
        if self.agent_wall_penalty > 0:
            contacts = self._wall_contacts_before_step | self._agents_touching_walls()
            self.reward_agent_wall.copy_(-self.agent_wall_penalty * contacts.sum(dim=-1))
        if self.guard_payload_walls:
            self._prevent_payload_wall_crossing()
        self._synchronize_t_parts(env_index=None)
        self.update_task_stage()
        self.update_success()
    def update_success(self) -> None:
        vertices = self.payload_vertices_world()

        # Điểm nằm bên trái nhất của toàn bộ vật.
        payload_min_x = vertices[:, :, 0].min(dim=1).values

        # Mặt phải của tường khe 2 cộng khoảng an toàn.
        success_line_x = (
            self.gate_2_x
            + self.wall_thickness / 2
            + self.passage_clearance
            + self.success_margin_after_gate_2
        )

        success_now = payload_min_x > success_line_x

        # Khi đã thành công thì giữ True cho tới lúc reset.
        self.success.logical_or_(success_now)

        # Stage 3 biểu thị hoàn thành.
        self.task_stage[self.success] = 3

        # Lưu để logging và debug.
        self.payload_min_x = payload_min_x
        self.success_line_x = success_line_x
    def _crossbar_features(self) -> torch.Tensor:
        """Normalized upper and lower crossbar lengths for each environment."""
        pos = self.t_stem.state.pos
        return self._crossbar_lengths.to(pos.dtype).unsqueeze(0).expand(pos.shape[0], -1)

    def _build_observation_map(self, device):
        _, height, width = self.map_shape
        x_extent = self.x_semidim + self.wall_thickness / 2
        y_extent = self.y_semidim + self.wall_thickness / 2
        x = (2 * (torch.arange(width, device=device) + 0.5) / width - 1) * x_extent
        y = (1 - 2 * (torch.arange(height, device=device) + 0.5) / height) * y_extent
        self.map_y, self.map_x = torch.meshgrid(y, x, indexing="ij")
        self.wall_map = torch.zeros_like(self.map_x, dtype=torch.bool)
        for wall, (x, y), angle in self._static_specs:
            self.wall_map |= self._box_map(x, y, math.cos(angle), math.sin(angle), wall.shape)

    def _box_map(self, x, y, cos_angle, sin_angle, shape):
        dx = self.map_x - x
        dy = self.map_y - y
        local_x = cos_angle * dx + sin_angle * dy
        local_y = -sin_angle * dx + cos_angle * dy
        return (local_x.abs() <= shape.length / 2) & (local_y.abs() <= shape.width / 2)

    def _map_observation(self, agent):
        agent_0, agent_1 = self.world.agents[0], self.world.agents[1]
        is_first = agent is agent_0
        other = agent_1 if is_first else agent_0
        batch_size = agent.state.pos.shape[0]

        if is_first or self._cached_map_parts is None:
            payload_map = torch.zeros(
                (batch_size, *self.wall_map.shape),
                dtype=torch.bool,
                device=self.wall_map.device,
            )
            for part in self.payload_parts:
                x, y = part.state.pos.unbind(dim=-1)
                angle = part.state.rot.reshape(batch_size, 1, 1)
                payload_map |= self._box_map(
                    x[:, None, None], y[:, None, None], angle.cos(), angle.sin(), part.shape
                )

            robot_maps = []
            for robot in (agent_0, agent_1):
                x, y = robot.state.pos.unbind(dim=-1)
                distance_squared = (
                    (self.map_x - x[:, None, None]).square()
                    + (self.map_y - y[:, None, None]).square()
                )
                robot_maps.append(distance_squared <= self.agent_radius**2)
            self._cached_map_parts = (payload_map, robot_maps[0], robot_maps[1])
        else:
            payload_map, r0_map, r1_map = self._cached_map_parts
            robot_maps = (r0_map, r1_map)

        ordered_robots = (robot_maps[0], robot_maps[1]) if is_first else (robot_maps[1], robot_maps[0])
        scene = torch.stack(
            (self.wall_map.expand_as(payload_map), payload_map, *ordered_robots), dim=1
        )
        linear_motion = (
            agent.state.vel, other.state.vel, self.t_stem.state.vel
        )
        angular_motion = self.t_stem.state.ang_vel.reshape(batch_size, 1)
        return torch.cat(
            (
                scene.flatten(start_dim=1).to(agent.state.pos.dtype),
                torch.cat(linear_motion, dim=-1) / self.linear_velocity_scale,
                angular_motion / self.angular_velocity_scale,
            ),
            dim=-1,
        )

    def observation(self, agent):
        if self.observation_mode == "map":
            return self._map_observation(agent)
        
        payload_pos = self.t_stem.state.pos
        payload_vel = self.t_stem.state.vel

        theta = self.t_stem.state.rot.squeeze(-1) - self.payload_angle_offset
        angle_features = torch.stack(
            [torch.sin(theta), torch.cos(theta)],
            dim=-1,
        )

        angular_velocity = self.t_stem.state.ang_vel
        if angular_velocity.ndim == 1:
            angular_velocity = angular_velocity.unsqueeze(-1)

        # Tâm hai khe trong tọa độ thế giới
        gate_1 = self._gate_1_pos.expand(agent.state.pos.shape[0], -1)
        gate_2 = self._gate_2_pos.expand(agent.state.pos.shape[0], -1)

        # Hai khe tương đối với tâm chữ T
        gate_features = torch.cat(
            [
                (gate_1 - payload_pos) / self.relative_position_scale,
                (gate_2 - payload_pos) / self.relative_position_scale,
            ],
            dim=-1,
        )

        stage_features = F.one_hot(
            self.task_stage.clamp(0, 3),
            num_classes=4,
        ).float()

        # Thông tin tương đối của 5 agent còn lại
        other_agent_features = []

        for other in self.world.agents:
            if other is agent:
                continue


            relative_position = (
                (other.state.pos - agent.state.pos)
                / self.relative_position_scale
            )

            relative_velocity = (
                (other.state.vel - agent.state.vel)
                / self.relative_velocity_scale
            )

            other_agent_features.extend(
                [relative_position, relative_velocity]
            )

        other_agent_features = torch.cat(
            other_agent_features,
            dim=-1,
        )

        agent_velocity_normalized = (
            agent.state.vel / self.linear_velocity_scale
        )
        payload_relative_position = (
            (payload_pos - agent.state.pos)
            / self.relative_position_scale
        )

        payload_velocity_normalized = (
            payload_vel / self.linear_velocity_scale
        )

        angular_velocity_normalized = (
            angular_velocity / self.angular_velocity_scale
        )

        agent_index = self.world.agents.index(agent)
        grip_vector = self.attachment_vectors()[:, agent_index, :]
        grip_vector_normalized = grip_vector / self.agent_radius
        grip_distance_normalized = torch.linalg.vector_norm(
            grip_vector_normalized,
            dim=-1,
            keepdim=True,
        )
        attachment_features = torch.cat(
            [grip_vector_normalized, grip_distance_normalized],
            dim=-1,
        )

        features = torch.cat(
            [
                agent_velocity_normalized,
                payload_relative_position,
                payload_velocity_normalized,
                angle_features,
                angular_velocity_normalized,
                attachment_features,
                gate_features,
                stage_features,
                other_agent_features,
            ],
            dim=-1,
        )
        if self.payload_type == "bar":
            features = torch.cat([features, self._crossbar_features()], dim=-1)
        return features

    def _robot_mean_x(self):
        return torch.stack([agent.state.pos[:, 0] for agent in self.world.agents]).mean(dim=0)

    def reward(self, agent):
        # Chỉ tính một lần, sau đó dùng chung cho cả 6 agent
        if agent is self.world.agents[0]:
            vertices = self.payload_vertices_world()

            current_min_x = vertices[:, :, 0].min(dim=1).values
            current_center_x = self.t_stem.state.pos[:, 0]
            current_crossing_potential = self.gate_crossing_potential(vertices)

            # 1. Thưởng cho chuyển động sang phải
            progress_reward = self.progress_reward_scale * (
                current_center_x - self.previous_payload_center_x
            )
            robot_mean_x = self._robot_mean_x()
            self.reward_robot_progress = self.robot_progress_scale * (
                robot_mean_x - self.previous_robot_mean_x
            )
            self.previous_robot_mean_x.copy_(robot_mean_x)
            crossing_reward = self.crossing_reward_scale * (
                current_crossing_potential - self.previous_crossing_potential
            )

            # 2. Thưởng khi toàn bộ chữ T vượt khe 1 hoặc khe 2
            current_passage_stage = self.task_stage.clamp(max=2)

            stage_delta = (
                current_passage_stage
                - self.previous_passage_stage
            ).clamp(min=0)

            passage_reward = (
                self.gate_passage_bonus
                * stage_delta.float()
            )

            # 3. Thưởng thành công chỉ một lần
            success_now = (
                self.success
                & ~self.previous_success
            )

            success_reward = (
                self.success_bonus
                * success_now.float()
            )

            # 4. Chi phí lực trung bình của toàn đội
            effort_per_agent = []

            for team_agent in self.world.agents:
                effort = (
                    team_agent.action.u.square().sum(dim=-1)
                )
                effort_per_agent.append(effort)

            mean_team_effort = torch.stack(
                effort_per_agent,
                dim=0,
            ).mean(dim=0)

            control_penalty = (
                self.control_penalty_scale
                * mean_team_effort
            ) 
            self.previous_payload_min_x.copy_(current_min_x)
            self.previous_payload_center_x.copy_(current_center_x)
            self.previous_crossing_potential.copy_(current_crossing_potential)
            self.previous_passage_stage.copy_(
                current_passage_stage
            )
            self.previous_success.copy_(self.success)
            self.reward_progress = progress_reward
            self.reward_crossing = crossing_reward
            self.reward_passage = passage_reward
            self.reward_success = success_reward

            self.reward_time = torch.full_like(
                current_center_x,
                -self.time_penalty,
            )

            self.reward_control = -control_penalty

            self.shared_reward = (
                self.reward_progress
                + self.reward_crossing
                + self.reward_passage
                + self.reward_success
                + self.reward_time
                + self.reward_control
                + self.reward_agent_wall
                + self.reward_robot_progress
            )


            # 5. Reward cuối cùng

  
            # 6. Lưu trạng thái cho simulation step tiếp theo


        return self.shared_reward

    def done(self) -> torch.Tensor:
        return self.success.clone()

    def extra_render(self, env_index: int = 0) -> "List[Geom]":
        """Render one seamless silhouette with unequal parallel crossbars."""
        if self.payload_type == "bar":
            return []
        from vmas.simulator import rendering

        half_thickness = self.t_thickness / 2
        half_distance = self.crossbar_center_distance / 2
        top_half = self.top_bar_length / 2
        bottom_half = self.bottom_bar_length / 2

        top_vertices = [
            (-top_half, half_distance + half_thickness),
            (top_half, half_distance + half_thickness),
            (top_half, half_distance - half_thickness),
            (-top_half, half_distance - half_thickness),
        ]
        stem_vertices = [
            (-half_thickness, half_distance),
            (half_thickness, half_distance),
            (half_thickness, -half_distance),
            (-half_thickness, -half_distance),
        ]
        bottom_vertices = [
            (-bottom_half, -half_distance + half_thickness),
            (bottom_half, -half_distance + half_thickness),
            (bottom_half, -half_distance - half_thickness),
            (-bottom_half, -half_distance - half_thickness),
        ]
        top_bar = rendering.make_polygon(top_vertices, draw_border=False)
        stem = rendering.make_polygon(stem_vertices, draw_border=False)
        bottom_bar = rendering.make_polygon(bottom_vertices, draw_border=False)
        payload = rendering.Compound([top_bar, stem, bottom_bar])
        transform = rendering.Transform()
        payload.add_attr(transform)
        transform.set_translation(*self.t_stem.state.pos[env_index])
        transform.set_rotation(self.t_stem.state.rot[env_index] - math.pi / 2)
        payload.set_color(*Color.RED.value)
        return [payload]

    def payload_vertices_world(self, center=None, rotation=None) -> torch.Tensor:
        """Return world-space vertices for the current or supplied payload poses."""
        if center is None:
            center = self.t_stem.state.pos
            rotation = self.t_stem.state.rot
        angle = rotation - self.payload_angle_offset

        cos_angle = torch.cos(angle)
        sin_angle = torch.sin(angle)

        local_x = self.payload_vertices_local[:, 0].unsqueeze(0)
        local_y = self.payload_vertices_local[:, 1].unsqueeze(0)

        world_x = (
            local_x * cos_angle
            - local_y * sin_angle
            + center[:, 0:1]
        )

        world_y = (
            local_x * sin_angle
            + local_y * cos_angle
            + center[:, 1:2]
        )

        return torch.stack([world_x, world_y], dim=-1)
    def update_task_stage(self) -> None:
        """Cập nhật tiến độ dựa trên toàn bộ footprint của vật."""

        vertices = self.payload_vertices_world()
        payload_min_x = vertices[:, :, 0].min(dim=1).values

        gate_1_exit_x = (
            self.gate_1_x
            + self.wall_thickness / 2
            + self.passage_clearance
        )

        gate_2_exit_x = (
            self.gate_2_x
            + self.wall_thickness / 2
            + self.passage_clearance
        )

        passed_gate_1_now = payload_min_x > gate_1_exit_x
        passed_gate_2_now = payload_min_x > gate_2_exit_x

        new_stage = torch.zeros_like(self.task_stage)

        new_stage = torch.where(
            passed_gate_1_now,
            torch.ones_like(new_stage),
            new_stage,
        )

        new_stage = torch.where(
            passed_gate_2_now,
            torch.full_like(new_stage, 2),
            new_stage,
        )

        # Stage chỉ tăng, không giảm nếu vật tạm thời đi lùi.
        self.task_stage.copy_(
            torch.maximum(self.task_stage, new_stage)
        )
    def global_state(self):
        agent_features = []
        for agent in self.world.agents:
            normalized_position = (
                agent.state.pos / self.absolute_position_scale
            )

            normalized_velocity = (
                agent.state.vel / self.linear_velocity_scale
            )

            agent_features.extend(
                [normalized_position, normalized_velocity]
            )

        agent_features = torch.cat(agent_features, dim=-1)

        theta = self.t_stem.state.rot.squeeze(-1) - self.payload_angle_offset
        angle_features = torch.stack(
            [torch.sin(theta), torch.cos(theta)],
            dim=-1,
        )

        angular_velocity = self.t_stem.state.ang_vel
        if angular_velocity.ndim == 1:
            angular_velocity = angular_velocity.unsqueeze(-1)

        payload_features = torch.cat(
            [
                self.t_stem.state.pos / self.absolute_position_scale,
                self.t_stem.state.vel / self.linear_velocity_scale,
                angle_features,
                angular_velocity / self.angular_velocity_scale,
            ],
            dim=-1,
        )

        batch_size = self.t_stem.state.pos.shape[0]
        device = self.t_stem.state.pos.device

        gate_features = torch.tensor(
            [
                self.gate_1_x / self.world.x_semidim,
                self.gate_center_y / self.world.y_semidim,
                self.gate_2_x / self.world.x_semidim,
                self.gate_center_y / self.world.y_semidim,
                self.gate_gap_height / (2 * self.world.y_semidim),
            ],
            device=device,
        ).expand(batch_size, -1)

        stage_features = F.one_hot(
            self.task_stage.clamp(0, 3),
            num_classes=4,
        ).float()

        if self.attachment_mode == "fixed":
            attachment_features = self.attachment_distances() / self.agent_radius
        else:
            attachment_features = torch.zeros(
                batch_size,
                self.n_agents,
                device=device,
            )

        features = torch.cat(
            [
                agent_features,
                payload_features,
                gate_features,
                stage_features,
                attachment_features,
            ],
            dim=-1,
        )
        if self.payload_type == "bar":
            features = torch.cat([features, self._crossbar_features()], dim=-1)
        return features

    def info(self, agent):
        return {
            "reward_progress": self.reward_progress.clone(),
            "reward_crossing": self.reward_crossing.clone(),
            "reward_passage": self.reward_passage.clone(),
            "reward_success": self.reward_success.clone(),
            "reward_time": self.reward_time.clone(),
            "reward_control": self.reward_control.clone(),
            "reward_agent_wall": self.reward_agent_wall.clone(),
            "reward_robot_progress": self.reward_robot_progress.clone(),
            "reward_total": self.shared_reward.clone(),
            "payload_min_x": self.previous_payload_min_x.clone(),
            "payload_center_x": self.previous_payload_center_x.clone(),
            "crossing_potential": self.previous_crossing_potential.clone(),
            "attachment_max_error": self.attachment_distances().max(
                dim=-1
            ).values.clone() if self.attachment_mode == "fixed" else torch.zeros_like(
                self.shared_reward
            ),
            "task_stage": self.task_stage.clone(),
            "success": self.success.clone(),
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", choices=("t", "bar"), default="t")
    parser.add_argument("--curriculum-stage", choices=CURRICULUM_STAGES, default="straight")
    args = parser.parse_args()

    render_interactively(
        Scenario(),
        control_two_agents=True,
        display_info=True,
        payload_type=args.payload,
        curriculum_stage=args.curriculum_stage,
    )

