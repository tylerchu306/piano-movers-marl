# R3c update 30 replay at 3×

Record one full-course episode from the original R3 start.

- [R3c update 30](../mappo_update_30.pt), SHA-256
  `988A8569F8CBBC8F9CBDB314CED9155B7A84B17B1435BF5B0F32CBAB8E4AA13D`.
  See the [training launcher](../../code/train_reverse.py). No training
  during replay.
- VMAS full T, two fixed grips, upright reset at `(-1.08, 0, π/2)).
  One episode with mean actions and no noise. Cap 500 physics steps,
  with a frame at reset and each step. H.264 at 60 FPS.
- [Visualizer](../../../../piano_movers/visualize.py).

The episode reached the 500-step cap at stage 0 without clearing gate 1.
Return was 2.358. The [replay](r3c_u30_3x.mp4) contains 501 frames at 60 FPS
and runs for 8.35 seconds.

```powershell
uv run --no-project --python .\.venv310\Scripts\python.exe python -u -m piano_movers.visualize --checkpoint experiments/e12_reverse/r3c/mappo_update_30.pt --max-steps 500 --playback-speed 3 --video experiments/e12_reverse/r3c/test_k30/r3c_u30_repeat_3x.mp4
```
