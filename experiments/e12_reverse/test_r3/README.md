# R3 full-course baseline

Measure the R2 policy on the full course before any R3 updates.

- Source [R2 update 100](../r2/mappo_update_100.pt), SHA-256
  `84365DB06EB15215117104E6C61CA7FA8E5D2FA00C66199A76328EAF80C672BC`.
  The evaluation loads the actor and performs no parameter updates.
  See the [training configuration](../code/train_reverse.py).
- [Evaluator](../code/eval_gate2.py), SHA-256
  `A3D90353BD0049B02582EA705A40D43393823FD81A2DFD32B0636CCFFD893058`.
- Original VMAS reset with the full T upright in the first chamber,
  two fixed grips, seed 0. One mean-action episode, no exploration
  noise, 500-step budget, no rendered frames. Track the first complete
  gate 1 clearance and the order of head centers through gate 2.

Complete. The policy hit the 500-step cap without clearing gate 1.
Neither head crossed gate 2. See [rollout results](baseline.json).

```powershell
uv run --no-project --python .\.venv310\Scripts\python.exe python -u -m experiments.e12_reverse.code.eval_gate2 R3 experiments/e12_reverse/r2/mappo_update_100.pt experiments/e12_reverse/test_r3/baseline_repeat.json
```
