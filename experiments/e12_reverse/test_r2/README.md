# R2 baseline before transfer

Measure the R1 policy on the R2 start distribution before any R2 updates.

- [R1 update 100](../r1/mappo_update_100.pt), SHA-256
  `D1825D297EE707D1AA3B0E78B2890A39838B55CE8FB7782548543A75B11BD98B`.
  This evaluation only loads the actor. No parameter updates, dataset,
  optimizer, or minibatches are used. See the [training launcher](../code/train_reverse.py).
- [Evaluator](../code/eval_gate2.py), SHA-256
  `32379BE1012EFEBFEA7B470E601BB7875991CEB49D00F501E44582BF198FF901`.
- Full T with two fixed grips, mean action with no exploration noise,
  seed 0, every R2 reset pose once (11 episodes), cap 500 steps per episode,
  no video frames. Crossings are measured at the gate 2 center plane.

Complete. All 11 episodes reached the 500-step cap. The long head crossed
first in 9 episodes and neither head crossed in 2. The short head did
not cross in any episode. See [per-pose results](baseline.json).

```powershell
uv run --no-project --python .\.venv310\Scripts\python.exe python -u -m experiments.e12_reverse.code.eval_gate2 R2 experiments/e12_reverse/r1/mappo_update_100.pt experiments/e12_reverse/test_r2/baseline_repeat.json
```
