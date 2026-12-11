# Brownian update 1 — R3 replay at 2×

Record one full-course rollout to test transfer from the Brownian smoke
training pool to the original R3 reset.

- [Checkpoint update 1](../mappo_update_1.pt), SHA-256
  `8BD8D0CD6B3426E64F73C84E4330049979261D42174415CA7267D0030A008281`.
  The [source run](../README.md) records its training configuration.
  The replay performs no training or parameter updates.
- Original upright reset at `(-1.08, 0, π/2)` before gate 1, full T,
  two fixed grips. One episode with mean actions and no action or reset
  noise. Budget 500 simulation steps. Record every step at 40 FPS.
- Visualizer source SHA-256 `BD253C564BF7E63D3460641493FDB20CC120C827CE7B18212DC55329675103A7`.

The episode reached step 500 at stage 0 without clearing gate 1.
Return was −1.159. The [verified MP4](brownian_u1_r3_2x.mp4) has
501 frames at 40 FPS and runs for 12.53 seconds.

```powershell
uv run --no-project --python .\.venv310\Scripts\python.exe python -u -m piano_movers.visualize --checkpoint experiments/e13_brownian/test_k1/mappo_update_1.pt --max-steps 500 --playback-speed 2 --video experiments/e13_brownian/test_k1/test_r3/brownian_u1_r3_repeat_2x.mp4
```
