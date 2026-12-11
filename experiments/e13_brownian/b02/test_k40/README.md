# Brownian b02 update 40 — R3 replay at 2×

Record one episode from the original R3 start before gate 1.

- [b02 checkpoint at update 40](../mappo_update_40.pt), SHA-256
  `41E2C23537F33A7213938100B923E8A44C3D4B1E1CCEE02FD409216B3F9D7E40`.
  See the [training launcher](../../code/curriculum.py) and the
  [actual reset pool](../pool_train.json). No training in this replay.
- VMAS full T, two fixed grips, upright start at `(-1.08, 0, π/2)`.
  Mean actions, no exploration or reset noise, cap 500 simulation steps.
  Record the reset and every physics step at 40 FPS.
- Visualizer SHA-256 `BD253C564BF7E63D3460641493FDB20CC120C827CE7B18212DC55329675103A7`.

The episode reached the 500-step limit at stage 0 without clearing gate 1.
Return was 2.474. The [replay](b02_u40_r3_2x.mp4) contains 501 frames at
40 FPS and runs for 12.53 seconds.
