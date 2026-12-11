# R1 baseline

Measure transfer from the R0 checkpoint before updating on R1.

- Training in this output folder: none. The [source R0 run](../test_k1/README.md)
  records source weights and optimizer settings.
- [Evaluation code](../code/eval_gate2.py), SHA-256
  `32379BE1012EFEBFEA7B470E601BB7875991CEB49D00F501E44582BF198FF901`.
- [R0 update 1](../test_k1/mappo_update_1.pt), SHA-256
  `A7BF59DC40DC6B69F8FE9759C497D2B844354AF4293198F320D05BED00B69F35`.
- Full T on VMAS, two fixed grips, R1. Each of the 21 verified reset poses
  appears once. Mean action with no action noise, seed 0, 500-step cap.
  No rendered frames. Crossing is measured by the head center moving left
  to right through the opening at the center plane of gate 2.

## Results

[Per-pose results](baseline.json) and [evaluation log](eval.log).
The short head crossed first in 21/21 episodes, between simulation steps
13.82 and 33.02. The long head did not cross in any episode. All 21 reached
the 500-step cap with zero task successes. This establishes that the
transferred policy can enter the gate from R1, while clearing the rest of
the payload is the bottleneck for this checkpoint and step cap.

Run with a fresh output path:

```powershell
uv run --no-project --python .\.venv310\Scripts\python.exe python -u -m experiments.e12_reverse.code.eval_gate2 R1 experiments/e12_reverse/test_k1/mappo_update_1.pt experiments/e12_reverse/test_r1/baseline_repeat.json
```
