# Gate 2 force rollout

Validate the R0–R2 reset poses and run one deterministic VMAS episode per pose
with the [waypoint controller](../code/check_dynamics.py) and
[geometric route](../gate2_route.json).

- Scene: full T, stem 0.94, mass scale 0.2, gate width 0.48, two fixed grips.
- Test: 500-step budget, three environments, no checkpoint, no action noise.
- Actions: two Cartesian force components per robot. No training, optimizer,
  datasets, gradient updates or video rendering.
- Status: completed. [Results](results.json).
- R0 succeeded in 59 steps. R1 and R2 both crossed short-head-first but
  timed out at task stage 1 after 500 steps.
