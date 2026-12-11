# e14_fullcourse — Full-course full-T (stem=0.94) via DAgger warm-start + MAPPO RL

Solve the complete two-gate cooperative transport task from the original upright
chamber-1 reset `(-1.08, 0.0, π/2)` through both gates (`task_stage = 3`,
`success = True`) within `max_steps = 500`, using the unmodified VMAS `Scenario`
and unmodified `SharedActor` (`MapPolicy`, `4 × 42 × 66` + 7 motion scalars) /
`CentralizedCritic` (`28`-dim global state).

## Method and Training Configuration

1. **Full-course collision-free route planning ([code/plan_full.py](code/plan_full.py)):**
   - A* over `(x, y, θ)` with `0.025 m` position spacing, `5°` heading spacing,
     `0.008 m` extra wall margin → `175` waypoints / `1741` collision-free samples
     ([full_route.json](full_route.json)).
   - Greedy collision-checked shortcutting + uniform `0.01 m` arc-length
     resampling ([code/route_expert.py](code/route_expert.py)) → `8` waypoints /
     `398` samples ([smooth_route.json](smooth_route.json)).
   - Dynamic VMAS lookahead PD expert completed the full course in `430` steps
     (`return = +52.79`).
2. **DAgger warm-start + MAPPO RL fine-tuning ([code/train_fullcourse.py](code/train_fullcourse.py)):**
   - Hardware: `marinelab-server` (`NVIDIA GeForce RTX 5050`, PyTorch `2.11.0+cu128`),
     tmux session `ssh_tmux`, window `e14_full`, local log `train.log`.
   - Scene settings: `payload_type="bar"`, `curriculum_stage="full-t"`,
     `observation_mode="map"`, `attachment_mode="fixed"`, `stem_length=0.94`,
     `payload_mass_scale=0.2`, `agent_wall_penalty=0.05`,
     `robot_progress_scale=0.5`, `time_penalty=0.01`, `max_steps=500`.
   - **DAgger:** 6 rounds × `16` envs (`40,433` aggregated samples), `SmoothL1` on
     `SharedActor` + `MSE` on `CentralizedCritic` against discounted returns
     (`γ = 0.99`), then `actor.log_std` set to `-1.6` (`std ≈ 0.20`) →
     `dagger_init.pt` in the project release.
   - **MAPPO RL fine-tuning:** 40 updates on the unmodified `Scenario`, `16` envs,
     `rollout_length=256`, `4` PPO epochs, `minibatch_size=256`, `entropy_coef=0.002`,
     `actor_lr=7.5e-5`, `critic_lr=2.5e-4`, `seed=0`, exact pre-tanh `raw_actions`
     log-probabilities → original local `mappo/` directory.

## Results

- **Post-DAgger deterministic R3 (`dagger_init.pt`, CUDA):** `success = True`,
  `stage = 3`, `steps = 397/500`, `return = +53.277`.
- **MAPPO RL training (40 updates, 399 stochastic episodes):** `success = 98–100%`,
  mean episode length reduced from `419.5` (update 2) to `393.8` (update 40),
  `approx_kl ≈ 0.005–0.009`, `clip_frac ≈ 5–12%`.
- **Deterministic R3 checkpoint evaluations ([eval_summary.json](eval_summary.json)):**
  all evaluated checkpoints (`u5, u10, u15, u20, u25, u30, u35, u40`) succeeded:
  - `mappo_update_20.pt`: `368` steps / `+53.52` (CUDA); `403` steps / `+53.305` (Windows CPU).
  - `mappo_update_35.pt` (best): `365` steps / `+53.562` (CUDA); `389` steps (Windows CPU, [evaluation](eval_u35_r3.json)). Gate 1 cleared at step `214`. The long head entered gate 2 first.

The [v1.0.0 release](https://github.com/tylerchu306/piano-movers-marl/releases/tag/v1.0.0)
contains u35, its reference replay, and the DAgger warm-start. New training
runs write to a fresh `--output-dir`. See the [project README](../../README.md)
for the reproduction command.

## Code Provenance (Shared Sources)

| File | SHA-256 |
| --- | --- |
| `piano_movers/mappo_network.py` | `0C84ABDCD86B1F85FB6213274B2747692138A68C6C88A6F02437F67883730D5A` |
| `piano_movers/train_mappo.py` | `D05A2A2EC22A1BFD4D5DCB4F19A9C324223ADE62C57D2ACCE3AF8DB9A50FD020` |
| `piano_movers/scenarios/t_piano.py` | `A5E997C03DF8072B39625D56FCD038D9FF2BCDB31F7182EA47DC5F3D134968D4` |
| `piano_movers/training/loss.py` | `4B90D2D32E35E3ADE62F365976448FDFACBB365807619C89467E07763E57C002` |
| `piano_movers/training/rollout_buffer.py` | `CFE3D60E0FC1E78112812FBC119133BFDE2ED593D4DDCB06FD20B5DD71B47765` |
| `piano_movers/training/trainer.py` | `3DBC8AD1C7FD9EEBBA028D95AF76E6EF5CAB71F6F4BD93D203FB4B159BA474F7` |
