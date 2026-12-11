# R0 MAPPO smoke test

Verify that the randomized R0 scenario works with the existing map policy
and that MAPPO can save and reload an updated checkpoint. No Git metadata
is available locally. See the [shared source hashes](../README.md#code-provenance).

## Training

- [Launcher and configuration](../code/train_reverse.py).
- Source [e11_long update 100](../../../e11_long/mappo_update_100.pt),
  SHA-256 `B5652926237624DE99F846887C77B0758422D96CF3A1037F675B108BA5B066A8`.
- Online VMAS full-T scene with two fixed grips. Uniform sampling from 21
  verified R0 poses, seed 0, 8 environments, 128 steps per rollout, 500-step
  episode cap, one update. No offline dataset.
- Both networks train with fresh Adam optimizers. Actor learning rate
  `3e-4`, critic `1e-3`, 4 PPO epochs, 256 environment-time samples per
  minibatch. Each robot outputs a two-axis continuous force in `[-1, 1]`.
- Complete. 29 of 29 completed rollout episodes succeeded before the update.
  Mean return 35.56 and mean length 31.4 steps. The update produced finite
  metrics and saved [checkpoint 1](mappo_update_1.pt).

```powershell
uv run --no-project --python .\.venv310\Scripts\python.exe python -u -m experiments.e12_reverse.code.train_reverse R0 --init-checkpoint e11_long/mappo_update_100.pt --checkpoint-dir experiments/e12_reverse/test_k1_2 --updates 1
```

## Checkpoint test

Reloaded update 1 into the shared actor and used its deterministic mean
action. One batch of 8 R0 episodes with seed 1, cap 500 steps each, no
action noise, and no rendered frames. All 8 succeeded, in
`[18, 19, 25, 19, 21, 29, 26, 22]` steps. An initial evaluation invocation
called a nonexistent actor method and ended before rollout. The results
above are from the rerun with `deterministic_action`.

R1, R2, and short-head-first policy performance were not evaluated.
