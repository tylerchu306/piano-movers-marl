# R2 update 100 reset-pool evaluation

Measure success and gate 2 crossing order after R2 training.

- Source [R2 update 100](../mappo_update_100.pt), SHA-256
  `84365DB06EB15215117104E6C61CA7FA8E5D2FA00C66199A76328EAF80C672BC`.
  The evaluation loads the actor and performs no parameter updates.
  See the [training configuration](../../code/train_reverse.py).
- [Evaluator](../../code/eval_gate2.py) at its original revision,
  SHA-256 `32379BE1012EFEBFEA7B470E601BB7875991CEB49D00F501E44582BF198FF901`.
- All 11 verified R2 reset poses once, full T, two fixed grips, seed 0.
  Mean action, no exploration noise, 500 steps per episode, no rendered frames.

Complete. All 11 episodes succeeded with the short head crossing first.
Completion took 276–406 steps (mean 322.6). See [per-pose results](results.json).

```powershell
uv run --no-project --python .\.venv310\Scripts\python.exe python -u -m experiments.e12_reverse.code.eval_gate2 R2 experiments/e12_reverse/r2/mappo_update_100.pt experiments/e12_reverse/r2/test_pool/results_repeat.json
```
