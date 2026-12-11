# R2 MAPPO transfer smoke test

Verify that training on R2 can initialize from the validated R1 policy.

- Source [R1 update 100](../r1/mappo_update_100.pt), SHA-256
  `D1825D297EE707D1AA3B0E78B2890A39838B55CE8FB7782548543A75B11BD98B`.
- [Training configuration](../code/train_reverse.py). Full T with two
  fixed grips, uniform sampling from 11 R2 poses, seed 0, 8 environments,
  rollout 128 steps, episode budget 500 steps. Online VMAS with no dataset.
- Both networks train with fresh Adam optimizers, actor LR `3e-4`,
  critic LR `1e-3`, 4 PPO epochs, minibatch of 256 environment-time
  samples. Each robot outputs a two-axis normalized force in `[-1, 1]`.
- Complete. One update. Actor loss `-0.0115`, critic loss `0.2331`,
  entropy `0.2383`, ratio `1.0016`. No episode completed within
  the first rollout. Saved [R2 update 1](mappo_update_1.pt).
- Post-update evaluation has not run. The [R2 baseline](../test_r2/README.md)
  uses the original R1 weights. The full training run is pending. The
  configured SSH host timed out and local WSL did not have an attached
  `ssh_tmux` session.

```powershell
uv run --no-project --python .\.venv310\Scripts\python.exe python -u -m experiments.e12_reverse.code.train_reverse R2 --init-checkpoint experiments/e12_reverse/r1/mappo_update_100.pt --checkpoint-dir experiments/e12_reverse/test_r2_k1_2 --updates 1
```

See the [shared source hashes](../README.md#code-provenance).
