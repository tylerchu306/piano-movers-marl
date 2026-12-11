# Brownian b02 update 100 — R3 replay at 2×

Record one episode from the original R3 reset before gate 1.

- [Checkpoint 100](../mappo_update_100.pt), SHA-256
  `7EAB4219605FD94CC77CFE238782690BEF583A3944D17F6A560CA74719D5F660`.
  See the [training configuration](../../code/curriculum.py) and
  [actual reset pool](../pool_train.json). No parameter updates in this replay.
- Full T, two fixed grips, upright reset at `(-1.08, 0, π/2)`.
  One episode with mean actions, no action or reset noise, and a
  500-step cap. Capture the reset and every physics step at 40 FPS.
- [Visualizer](../../../../piano_movers/visualize.py), SHA-256
  `BD253C564BF7E63D3460641493FDB20CC120C827CE7B18212DC55329675103A7`.

Reached the 500-step cap at stage 0 without clearing gate 1. Return
was −0.374. The [replay](b02_u100_r3_2x.mp4) has 501 frames at 40 FPS
and runs for 12.53 seconds.
