# Brownian b02 update 50 — R3 replay at 2×

Record one episode from the original R3 start before gate 1.

- [b02 checkpoint at update 50](../mappo_update_50.pt), SHA-256
  `8CDB237F7239C0F4CDE6E57FAF8562CBB8E4FD83481DFE38F787BA0A94C44BB5`.
  See the [training launcher](../../code/curriculum.py) and
  [actual reset pool](../pool_train.json). This replay does no training.
- VMAS full T, two fixed grips, upright start at `(-1.08, 0, π/2)`.
  Mean actions, no action or reset noise, 500-step cap. Capture the
  reset and every physics step at 40 FPS.
- Visualizer source SHA-256 `BD253C564BF7E63D3460641493FDB20CC120C827CE7B18212DC55329675103A7`.

The episode hit the 500-step cap at stage 0 without clearing gate 1.
Return was 1.398. The [replay](b02_u50_r3_2x.mp4) contains 501 frames at
40 FPS and runs for 12.53 seconds.
