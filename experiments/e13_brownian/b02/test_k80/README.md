# Brownian b02 update 80 — R3 replay at 2×

Record one episode from the original R3 reset before gate 1.

- [Checkpoint 80](../mappo_update_80.pt), SHA-256
  `79A3D4FD64E8E5C2A5D97CFB5FA8CEA4D7C9C4096D026672A79FCD85EC204F35`.
  See the [training configuration](../../code/curriculum.py) and
  [actual reset pool](../pool_train.json). No training during replay.
- Full T, two fixed grips, upright reset at `(-1.08, 0, π/2)`.
  One episode with mean actions and no noise. Cap 500 simulation steps.
  Capture the initial frame and every physics step at 40 FPS.
- [Visualizer](../../../../piano_movers/visualize.py), SHA-256
  `BD253C564BF7E63D3460641493FDB20CC120C827CE7B18212DC55329675103A7`.

Reached the 500-step cap at stage 0 without clearing gate 1.
Return was 2.175. The [replay](b02_u80_r3_2x.mp4) runs for 12.53 seconds
and contains 501 frames at 40 FPS.
