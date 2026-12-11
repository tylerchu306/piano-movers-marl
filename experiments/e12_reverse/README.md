# e12_reverse — Gate 2 geometric route

Find a collision-checked route for the short head of the full T to enter the
second gate before its long head. The route is intended for selecting reset poses
in a later reverse curriculum.

## Configuration and results

- Planner: [code/plan_gate2.py](code/plan_gate2.py).
- Scene: `full-t`, two robot circles at their fixed grips, stem length `0.94`,
  gate width `0.48`, payload mass scale `0.2`, start pose `(0.20, 0, π/2)`.
- Deterministic search: position grid spacing `0.025`, heading spacing `5°`,
  11 collision checks per accepted edge, including endpoints. A crossing event
  is recorded when the center of a head moves from left to right through the
  opening at the gate center plane.
- [Result](gate2_route.json): 86 waypoints and 851 sampled poses. The short head
  crosses at sample 244.270, the long head at 724.001 (zero-based fractional
  indices). The final payload left edge is `0.788619`, past the `0.78` success
  line. The route remains beyond the first gate's exit clearance.
- Training and checkpoint evaluation: not run. The geometry test uses no
  datasets, source weights, optimizer, action rollout, random noise, or video
  frame budget.
- Deterministic reset and force-controller validation:
  [500-step test](test_k500/README.md) and
  [1200-step diagnostic](test_k1200/README.md).

## Randomized resets and MAPPO

- [Reverse reset scenario](code/reverse_reset.py) samples uniformly from the
  verified route within 10 samples on either side of the selected reset anchor.
  R0 (sample 810) has both head centers beyond the gate 2 plane. R1 (220)
  and R2 (0) start before either center crosses. All candidates are clear
  of walls for both grips and the payload, start at task stage 1, and
  retain the original success condition. Pool sizes are 21, 21, and 11.
- [Reset validation](code/check_resets.py) covers seed reproducibility,
  per-environment reset, zero initial progress and passage bonuses, and
  observation compatibility. Reset reference renders: [R0](reset_r0.png),
  [R1](reset_r1.png), [R2](reset_r2.png).
- [MAPPO entry point](code/train_reverse.py) trains one level at a time.
  Use the successful R0 checkpoint to initialize R1, then use the
  successful R1 checkpoint to initialize R2. Checkpoints contain the
  network weights and optimizer states, while initialization reuses the
  network weights with fresh optimizers.
- [R0 smoke test](test_k1/README.md) uses the weights from
  [e11_long at update 100](../../e11_long/mappo_update_100.pt).
  R1 uses this smoke-test checkpoint as its source. See the
  [R1 baseline](test_r1/README.md) and [R1 one-update run](test_r1_k1/README.md).
  R1 update 100 then passed all 21 resets with the short head first
  ([R1 evaluation](r1/test_pool/README.md)). The same checkpoint reached
  zero successes in 11 R2 starts before updating ([R2 baseline](test_r2/README.md)).
  [R2 transfer smoke test](test_r2_k1/README.md) completed one update.

R2 update 100 passed [all 11 R2 resets](r2/test_pool/README.md) with the
short head first. R3 uses the original upright reset in the first chamber.
The [R3 baseline](test_r3/README.md) before R3 updates did not clear gate 1.
The [R3 transfer smoke test](test_r3_k1/README.md) completed one update.

The [gate-2 evaluator](code/eval_gate2.py) runs one deterministic episode
per valid reset pose for R1 or R2, and one from the original reset for R3.
It records the first left-to-right crossing
through the opening for each head separately, alongside full task success.
It uses the checkpoint's episode cap. Compare checkpoints at the same cap.

```powershell
uv run --no-project --python .\.venv310\Scripts\python.exe python -m experiments.e12_reverse.code.check_resets
```

Re-run from the repository directory with a new output name:

```powershell
uv run --no-project --python .\.venv310\Scripts\python.exe python -m experiments.e12_reverse.code.plan_gate2 --output experiments/e12_reverse/gate2_route_check.json
```

## Code provenance

This local directory has no Git metadata. SHA-256 identifies the source files
used for this check.

| File | SHA-256 |
| --- | --- |
| `piano_movers/scenarios/t_piano.py` | `B67C8FDDB7A1670D8CCC48FC81AB2E7A9000483C6183F4FA45484B4A3A642FA1` |
| `scripts/check_reverse_gate2.py` | `8119C7B5764AFF2B427368F0B1AE7D9348588CF870554405CC9FDCCAEE641E73` |
| `experiments/e12_reverse/code/plan_gate2.py` | `2FEDC7C57E0B847707CAC2E58125B17E4BBF77A8A1FE4390F6BA0F0F52AB4D0E` |
| `experiments/e12_reverse/code/check_dynamics.py` | `399289FF357B1D9BCC82CCB38C531EEAFD850B1D748A256257531D3275180B50` |
| `experiments/e12_reverse/gate2_route.json` | `D51A63F6871095126163562FAC2379BBE2F84ED377866BEC6BCD30CF406684D` |

Shared sources used for the reverse MAPPO step (the table above describes
the original deterministic checks):

| File | SHA-256 |
| --- | --- |
| `piano_movers/train_mappo.py` | `7EE1EEB17DE281256307B536CC6A98E3FC16D9AC358868EF757B1E4AB546815B` |
| `piano_movers/scenarios/t_piano.py` | `EBEDBFBE42BC98415B1930A7410A3FF5F2E81DFE39C5BBD5BC9BC5446D1D241B` |
| `piano_movers/mappo_network.py` | `C25C3B89EC73B26007E18AE4A677E7622750EBFB5B4E590C609E43F6E4ED7EB2` |
| `piano_movers/training/trainer.py` | `A6835F71080ECB430FFBFB6D1B6AC87C10D98624953D2F39664465B1240B6B8D` |
| `piano_movers/training/rollout_buffer.py` | `0397259CA396F1B1C610888751B65551834A8C48E12FC3F377F8F5864AD934FB` |
| `piano_movers/training/loss.py` | `7B5B5B472EB40CF513F23FC419914EFBBCCB75F340A8511E90C6C04D317F44E1` |
