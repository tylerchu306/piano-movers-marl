# Gate 2 force rollout with a longer horizon

Repeat the [500-step test](../test_k500/README.md) with a 1200-step budget to
separate slow tracking from a controller getting stuck. Use the same three
reset poses, geometry, route and Cartesian force controller.

- Scene and controller: [experiment README](../README.md) and
  [code/check_dynamics.py](../code/check_dynamics.py).
- No training, checkpoint, datasets, optimizer, action noise or video rendering.
- Status: completed. [Results](results.json).
- R0 succeeded in 59 steps. R1 and R2 both crossed short-head-first and
  succeeded in 1038 and 1165 steps, respectively. The longer horizon verifies
  this controller can complete the route, but is not a 500-step benchmark result.
