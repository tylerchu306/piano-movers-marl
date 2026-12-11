# R3 MAPPO transfer smoke test

Verify that the R2 weights can train from the original pre-gate reset.

- [R2 update 100](../r2/mappo_update_100.pt), SHA-256
  `84365DB06EB15215117104E6C61CA7FA8E5D2FA00C66199A76328EAF80C672BC`.
- [Launcher](../code/train_reverse.py), SHA-256
  `3EC98C0819E3A1710E9DA44B2958FE600A67A23F501FEADAF227C731110E65E7`.
- Online VMAS full T, two fixed grips, original start `(-1.08, 0, π/2)`,
  seed 0, 8 environments, 128 rollout steps, 500-step episode cap.
- Both networks train with fresh Adam optimizers. Actor LR `3e-4`,
  critic LR `1e-3`, 4 PPO epochs, 256 environment-time samples per
  minibatch. Each robot outputs two continuous force components in `[-1, 1]`.
- Complete. One update with actor loss `-0.0447`, critic loss `0.0627`,
  entropy `0.8569`, and ratio `1.0014`. No episode completed within the
  rollout. Saved [R3 update 1](mappo_update_1.pt).
- [Full-course baseline](../test_r3/README.md) uses the R2 weights before
  R3 updates. Post-update evaluation was not run. Full R3 training is
  pending because the SSH host timed out and local WSL had no attached
  `ssh_tmux` session.

```powershell
uv run --no-project --python .\.venv310\Scripts\python.exe python -u -m experiments.e12_reverse.code.train_reverse R3 --init-checkpoint experiments/e12_reverse/test_r3_k1/mappo_update_1.pt --checkpoint-dir experiments/e12_reverse/r3 --updates 100
```

See the [shared source hashes](../README.md#code-provenance).
