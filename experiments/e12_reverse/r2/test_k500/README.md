# R2 update 100 replay at 2×

Record one episode from the exact upright R2 reference pose.

- Source [R2 checkpoint at update 100](../mappo_update_100.pt), SHA-256
  `84365DB06EB15215117104E6C61CA7FA8E5D2FA00C66199A76328EAF80C672BC`.
  No parameter updates. See the [training configuration](../../code/train_reverse.py).
- VMAS full T, two fixed grips, stem length 0.94, payload mass scale 0.2.
  Start from sample 0 of the [geometric route](../../gate2_route.json).
  Use mean action with no action noise and seed 0.
- Budget 500 physics steps, one frame at reset and one per step.
  Encode H.264 at 40 FPS, twice the simulation step rate.

The episode succeeded at step 357 without truncation. The short head
crossed at step 123.11, followed by the long head at step 281.73.
The [video](r2_u100_2x.mp4) contains 358 frames and runs for 8.95 seconds.
See the [rollout metrics](result.json).
