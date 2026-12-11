# R3b update 200 replay at 2×

Record one episode from the original start before gate 1.

- Source [R3b update 200](../mappo_update_200.pt), SHA-256
  `543EB13D4051799BC47E5967B85C05462ACA74CC43397DCBF1A4173CA4E64C28`.
  This replay performs no training or parameter updates. See the
  [R3 training configuration](../../code/train_reverse.py).
- VMAS full T, two fixed grips, stem length 0.94, payload mass scale 0.2,
  upright reset at `(-1.08, 0, π/2)`. One deterministic mean-action
  episode with seed 0 and no action noise.
- Budget 500 physics steps. Capture frame zero and one frame per step.
  Encode H.264 at 40 FPS, twice the simulation step rate.

The episode reached the 500-step cap at stage 0 without clearing gate 1.
The [video](r3b_u200_2x.mp4) contains 501 frames and runs for 12.53 seconds.
See [rollout metrics](result.json).
