# R1 MAPPO transfer smoke test

Check that MAPPO can initialize R1 from the trained R0 weights, collect a
rollout, update both networks, and save a checkpoint.

- [Training configuration](../code/train_reverse.py).
- Source [R0 update 1](../test_k1/mappo_update_1.pt), SHA-256
  `A7BF59DC40DC6B69F8FE9759C497D2B844354AF4293198F320D05BED00B69F35`.
- Online VMAS, full T, two fixed grips, 21 verified R1 reset poses, uniform
  sampling, seed 0, 8 environments, 128 rollout steps, 500-step episode cap.
- Trainable actor and critic use fresh Adam optimizers, actor rate `3e-4`,
  critic rate `1e-3`, 4 PPO epochs, 256 environment-time samples per
  minibatch. Each robot outputs a two-axis normalized force in `[-1, 1]`.
- Complete. One update, actor loss `-0.0571`, critic loss `0.7112`,
  entropy `1.1031`, ratio `1.0020`. No episode finished within the rollout.
  Saved [R1 update 1](mappo_update_1.pt).
- Post-update checkpoint evaluation: not run. The [pre-update R1 baseline](../test_r1/README.md)
  evaluates the source weights. Full R1 training is pending. SSH to the
  configured host timed out and the local WSL instance has no `ssh_tmux` session.

Re-run with a fresh output path:

```powershell
uv run --no-project --python .\.venv310\Scripts\python.exe python -u -m experiments.e12_reverse.code.train_reverse R1 --init-checkpoint experiments/e12_reverse/test_k1/mappo_update_1.pt --checkpoint-dir experiments/e12_reverse/test_r1_k1_2 --updates 1
```

No Git metadata is available locally. See the [shared source hashes](../README.md#code-provenance).
