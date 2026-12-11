# R3 update 100 replay at 2×

Record one episode from the original start before gate 1.

- [R3 checkpoint at update 100](../mappo_update_100.pt), SHA-256
  `997EC035C8A238AB2701122056C7E2F88A42F747D6779C6ECEEC2F6BB56BA9F8`.
  No parameter updates, datasets, or batches. See the
  [training configuration](../../code/train_reverse.py).
- VMAS full T, two fixed grips, stem length 0.94, payload mass scale 0.2,
  upright reset at `(-1.08, 0, π/2)`. One deterministic mean-action
  episode, seed 0, no action noise.
- Budget 500 physics steps. Record frame zero and one frame per step.
  Encode H.264 at 40 FPS, twice the simulation step rate.

The episode reached the 500-step cap at stage 0 without clearing gate 1.
The [video](r3_u100_2x.mp4) contains 501 frames and runs for 12.53 seconds.
See the [rollout metrics](result.json).
