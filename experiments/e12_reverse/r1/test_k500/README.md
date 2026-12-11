# R1 update 100 replay at 2×

Visualize a single episode from the exact R1 reference pose.

- Source [R1 checkpoint at update 100](../mappo_update_100.pt), SHA-256
  `D1825D297EE707D1AA3B0E78B2890A39838B55CE8FB7782548543A75B11BD98B`.
  This replay performs no training or parameter updates. See the
  [R1 training configuration](../../code/train_reverse.py).
- VMAS full T, two fixed grips, 0.94 stem length, 0.2 payload mass scale,
  route sample 220 from [the geometric route](../../gate2_route.json).
  One deterministic mean-action episode with seed 0 and no action noise.
- Budget 500 simulation steps. Capture frame zero and one frame per step.
  Encode MP4 at twice the physics step rate.

The episode succeeded after 192 steps without truncation. The short and
long head centers crossed gate 2 at steps 20.27 and 162.86, respectively.
The [video](r1_u100_2x.mp4) contains 193 frames at 40 FPS. See the
[rollout metrics](result.json).
