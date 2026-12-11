# Piano Movers MARL

Two agents learn to move a rigid full-T payload through two narrow gates in
VMAS. The completed long-stem task (`stem_length=0.94`) uses a route-tracking
expert to warm-start a shared actor and centralized critic with DAgger, then
fine-tunes both with MAPPO. Evaluation begins at the original upright R3 start
and ends when the entire payload clears the finish line after gate 2.

## Result

Checkpoint **u35** completed the course in **389/500 steps on Windows CPU**
and **365/500 steps in the original CUDA evaluation**. The deterministic CPU
run cleared gate 1 at step 214. Its long head entered gate 2 first. This run
solves the full-course clearance objective.

[Evaluation data](experiments/e14_fullcourse/eval_u35_r3.json) ·
[Experiment configuration](experiments/e14_fullcourse/README.md) ·
[Checkpoint and replay release](https://github.com/tylerchu306/piano-movers-marl/releases/tag/v1.0.0)

## Quick start

From the checkout root, install [uv](https://docs.astral.sh/uv/getting-started/installation/)
and set up Python 3.10:

```sh
uv venv --python 3.10
uv pip install -r requirements.txt
```

Download the checkpoint with an authenticated GitHub CLI session, then
evaluate it on CPU:

```sh
gh release download v1.0.0 --repo tylerchu306/piano-movers-marl --pattern mappo_update_35.pt --dir artifacts
uv run --no-project python -m experiments.e12_reverse.code.eval_gate2 R3 artifacts/mappo_update_35.pt artifacts/eval_u35.json
```

Export a replay at 2× with the VMAS renderer:

```sh
uv run --no-project python -m piano_movers.visualize --checkpoint artifacts/mappo_update_35.pt --max-steps 500 --playback-speed 2 --video artifacts/replay_u35.mp4
```

The evaluator and renderer require new output filenames. The release also
includes an encoded replay for systems without a graphics context.

## Train and test

Re-run the full-course experiment on a CUDA-capable PyTorch installation
using the checked-in expert route:

```sh
uv run --no-project python -u -m experiments.e14_fullcourse.code.train_fullcourse --device cuda --num-envs 16 --dagger-rounds 6 --mappo-updates 40 --output-dir runs/e14_repro
```

The launcher writes the DAgger checkpoint, MAPPO checkpoints, and evaluation
summary under a fresh output directory. Use `--device cpu` for CPU execution.
The original run used PyTorch 2.11.0+cu128, and the released checkpoint was
also verified with the Python 3.10 Windows CPU environment.

```sh
uv run --no-project python -m piano_movers.test.test_gae
uv run --no-project python -m piano_movers.test.test_trainer
uv run --no-project python -m piano_movers.test.test_short_bottom_collision
```

## Repository layout

| Path | Contents |
| --- | --- |
| [`piano_movers/`](piano_movers/) | VMAS scenario, policy networks, MAPPO and visualization |
| [`scripts/`](scripts/) | Scenario inspection and collision geometry checks |
| [`experiments/e12_reverse/`](experiments/e12_reverse/) | Reverse curriculum reset levels and gate-order evaluation |
| [`experiments/e13_brownian/`](experiments/e13_brownian/) | Brownian start-state curriculum experiments |
| [`experiments/e14_fullcourse/`](experiments/e14_fullcourse/) | Final route, expert, DAgger warm-start and MAPPO results |
| [`docs/research/REPORT.md`](docs/research/REPORT.md) | Research progression, final result and scope |

Historical experiment notes preserve the original artifact paths. Checkpoints,
videos and full training logs are local artifacts. The release contains the
final checkpoint, DAgger warm-start, and reference replay.
