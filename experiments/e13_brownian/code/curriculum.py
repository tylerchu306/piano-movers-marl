import argparse
import json
from collections import Counter
from pathlib import Path

import torch
import vmas
from tqdm import trange

from piano_movers.mappo_network import SharedActor
from piano_movers.scenarios.t_piano import Scenario
from piano_movers.train_mappo import train
from scripts.check_reverse_gate2 import pose_is_clear


SETTINGS = {
    "payload_type": "bar", "curriculum_stage": "full-t", "observation_mode": "map",
    "attachment_mode": "fixed", "stem_length": 0.94, "payload_mass_scale": 0.2,
    "agent_wall_penalty": 0.05, "robot_progress_scale": 0.5, "time_penalty": 0.01,
    "max_steps": 500,
}
WALKS = 24
WALK_STEPS = 96
NEW_STARTS = 4
OLD_STARTS = 2
PROBES = 3


class PoseResetScenario(Scenario):
    def __init__(self, poses, exact=False):
        super().__init__()
        self.poses = poses
        self.exact = exact

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        rows = slice(None) if env_index is None else env_index
        if self.exact:
            poses = self.poses[rows]
        else:
            shape = (self.world.batch_dim,) if env_index is None else ()
            poses = self.poses[torch.randint(len(self.poses), shape)]
        self.t_stem.set_pos(poses[..., :2], batch_index=env_index)
        self.t_stem.set_rot(poses[..., 2:], batch_index=env_index)
        self._synchronize_t_parts(env_index=env_index)
        self._reset_attached_agents(env_index)

        vertices = self.payload_vertices_world()
        min_x = vertices[..., 0].amin(dim=1)
        gap_margin = self.wall_thickness / 2 + self.passage_clearance
        past_1 = min_x > self.gate_1_x + gap_margin
        past_2 = min_x > self.gate_2_x + gap_margin
        stages = past_1.long() + past_2.long()
        self.task_stage[rows] = stages[rows]
        self.previous_passage_stage[rows] = stages[rows]
        self.previous_payload_min_x[rows] = min_x[rows]
        self.previous_payload_center_x[rows] = self.t_stem.state.pos[rows, 0]
        self.previous_robot_mean_x[rows] = self._robot_mean_x()[rows]
        self.previous_crossing_potential[rows] = self.gate_crossing_potential(vertices)[rows]
        self.payload_min_x = min_x


def create_env(scenario, count):
    return vmas.make_env(scenario, num_envs=count, terminated_truncated=True, **SETTINGS)


def footprint_min_x(scenario, poses):
    return scenario.payload_vertices_world(poses[:, :2], poses[:, 2:])[:, :, 0].amin(dim=1)


@torch.no_grad()
def sample_nearby(frontier):
    scenario = PoseResetScenario(frontier)
    env = create_env(scenario, WALKS)
    assert pose_is_clear(scenario, frontier).all()
    positions = []
    active = torch.ones(WALKS, dtype=torch.bool)
    for step in trange(1, WALK_STEPS + 1, desc="Brownian walks", mininterval=3):
        actions = torch.randn((2, WALKS, 2)).clamp(-1, 1)
        actions[:, ~active] = 0
        _, _, terminated, truncated, _ = env.step(list(actions.unbind()))
        active &= ~(terminated | truncated)
        if step % 8 == 0:
            stem = scenario.t_stem
            poses = torch.cat((stem.state.pos, stem.state.rot), dim=1)[active]
            positions.append(poses)

    candidates = torch.cat(positions).unique(dim=0)
    min_x = footprint_min_x(scenario, candidates)
    margin = scenario.wall_thickness / 2 + scenario.passage_clearance
    goal_x = scenario.gate_2_x + margin + scenario.success_margin_after_gate_2
    keep = pose_is_clear(scenario, candidates) & (min_x <= goal_x)
    candidates = candidates[keep]
    if len(candidates) < NEW_STARTS:
        raise RuntimeError("Too few feasible new resets from the Brownian walks.")
    metrics = {
        "accepted_candidates": len(candidates),
        "candidates_not_clear_of_gate_1": int(
            (min_x[keep] <= scenario.gate_1_x + margin).sum()
        ),
        "candidate_center_x_range": [
            float(candidates[:, 0].min()), float(candidates[:, 0].max())
        ],
    }
    return candidates, metrics


@torch.no_grad()
def score_starts(poses, checkpoint):
    starts = poses.repeat_interleave(PROBES, dim=0)
    scenario = PoseResetScenario(starts, exact=True)
    env = create_env(scenario, len(starts))
    observations = env.reset(seed=1)
    assert pose_is_clear(scenario, starts).all()
    assert torch.equal(torch.cat((scenario.t_stem.state.pos, scenario.t_stem.state.rot), dim=1), starts)
    actor = SharedActor(scenario.observation_dim, scenario.action_dim, map_shape=scenario.map_shape)
    actor.load_state_dict(checkpoint["actor"])
    actor.eval()
    done = torch.zeros(len(starts), dtype=torch.bool)
    success = torch.zeros_like(done)
    for _ in trange(SETTINGS["max_steps"], desc="Score starts", mininterval=3):
        actions, _ = actor.sample(torch.stack(observations, dim=1))
        actions[done] = 0
        observations, _, terminated, truncated, _ = env.step(list(actions.unbind(dim=1)))
        success |= terminated & ~done
        done |= terminated | truncated
        if done.all():
            break
    return success.view(len(poses), PROBES).sum(dim=1)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Run one Brownian reverse-curriculum iteration.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("pool", type=Path, help="Initial pool or previous iteration's pool_next.json.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--updates", type=int, default=1)
    args = parser.parse_args()
    if args.updates < 1 or args.output.exists():
        parser.error("Use positive updates and a new output directory.")
    if not args.checkpoint.is_file() or not args.pool.is_file():
        parser.error("The source checkpoint and reset pool must exist.")

    torch.set_num_threads(1)
    torch.manual_seed(0)
    pool = json.loads(args.pool.read_text(encoding="utf-8"))
    frontier = torch.tensor(pool["frontier"], dtype=torch.float32)
    history = torch.tensor(pool["history"], dtype=torch.float32)
    if frontier.numel() == 0 or len(history) < OLD_STARTS:
        raise ValueError("The reset pool needs a nonempty frontier and at least two historical poses.")

    candidates, metrics = sample_nearby(frontier)
    new = candidates[torch.randperm(len(candidates))[:NEW_STARTS]]
    old = history[torch.randperm(len(history))[:OLD_STARTS]]
    mixed = torch.cat((new, old))
    args.output.mkdir(parents=True)
    write_json(args.output / "pool_train.json", {"new": new.tolist(), "old": old.tolist(), **metrics})
    print(metrics, flush=True)

    training = argparse.Namespace(
        **{key: value for key, value in SETTINGS.items()
           if key not in ("payload_type", "attachment_mode", "agent_wall_penalty")},
        payload=SETTINGS["payload_type"], wall_penalty=SETTINGS["agent_wall_penalty"],
        num_envs=8, rollout_length=128, entropy_coefficient=0.05, seed=0,
        init_checkpoint=args.checkpoint, checkpoint_dir=args.output,
        updates=args.updates, checkpoint_interval=10,
    )
    train(training, scenario=PoseResetScenario(mixed), progress=True)
    checkpoint = torch.load(
        args.output / f"mappo_update_{args.updates}.pt", map_location="cpu", weights_only=True
    )
    wins = score_starts(mixed, checkpoint)
    good = mixed[(wins > 0) & (wins < PROBES)]
    next_pool = {
        "frontier": good.tolist(),
        "history": torch.cat((history, good)).unique(dim=0).tolist(),
        "episodes_per_pose": PROBES,
        "wins_per_pose": wins.tolist(),
    }
    write_json(args.output / "pool_next.json", next_pool)
    print("Start win counts:", dict(Counter(wins.tolist())), "| next frontier:", len(good), flush=True)


if __name__ == "__main__":
    main()
