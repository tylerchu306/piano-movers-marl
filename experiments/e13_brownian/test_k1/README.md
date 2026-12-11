# Brownian curriculum one-update smoke test

Generate a new reset pool near R2, run one MAPPO update, and score
the resulting policy per start. See [code, hashes, and source
provenance](../README.md).

- [Exact configuration and entry point](../code/curriculum.py).
  [Source weights](../source_r2.pt) are R2 update 100 and the
  [initial pool](../seeds_r2.json) has all eleven R2 poses.
- Generation uses seed 0, 24 independent walks, 96 steps each,
  clipped standard Gaussian forces and pose snapshots every 8 steps.
  Generated 288 valid poses. Of these, 17 had not fully cleared gate 1.
  Center x ranged from 0.066 to 0.298.
- [Training pool](pool_train.json) samples four new and two historical
  poses uniformly. All six sampled starts had already cleared gate 1.
  Online VMAS with 8 environments, horizon 500, rollout 128, seed 0.
  Both networks train with fresh Adam optimizers, actor LR `3e-4`,
  critic LR `1e-3`, 4 PPO epochs, batch 256. Each agent outputs two
  continuous force components in `[-1, 1]`.
- One update completed and saved [checkpoint 1](mappo_update_1.pt).
  Actor loss `-0.0567`, critic loss `0.0281`, entropy `1.0030`,
  ratio `0.9993`. Reset isolation, observation dimensions, and zero
  initial progress and passage reward were checked separately.
- Evaluation uses checkpoint 1 on all six training starts, three
  sampled-action episodes each, seed 1, cap 500 steps, no video.
  All six starts scored 3/3, so the selection rule retained zero new
  frontier poses. The [resulting pool](pool_next.json) preserves the old
  history. This run did not test the original R3 start.
- The configured SSH host timed out and local WSL had no attached
  `ssh_tmux` session. A full training run is pending.

```powershell
uv run --no-project --python .\.venv310\Scripts\python.exe python -u -m experiments.e13_brownian.code.curriculum experiments/e13_brownian/source_r2.pt experiments/e13_brownian/seeds_r2.json experiments/e13_brownian/test_k1_2
```
