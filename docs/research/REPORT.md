# Piano Movers MARL research report

## Objective

Train two agents to transport a rigid full-T payload with two fixed grips
through two gates. The final VMAS task starts at `(-1.08, 0, π/2)`, uses
a 0.94 m stem and a 500-step budget, and succeeds when the complete payload
passes the final clearance line beyond gate 2.

## Research progression

1. **Reverse curriculum.** Starts near the finish were expanded backward
   through R1 and R2. The R2 policy succeeded on all 11 R2 reset poses with
   its short head entering gate 2 first. Training from the original R3
   start remained blocked at gate 1 in the recorded deterministic replays.
   [Reverse curriculum](../../experiments/e12_reverse/README.md)
2. **Brownian starts.** Sampled feasible starts using random force rollouts
   near R2 and mixed them with historical resets. In the reported trial,
   every selected start had already cleared gate 1. R3 evaluation still
   failed to clear the first gate.
   [Brownian experiment](../../experiments/e13_brownian/README.md)
3. **Full-course expert and learning.** Planned a collision-checked route
   on `(x, y, θ)`, shortened it, and tracked it with a lookahead PD expert.
   Six DAgger rounds produced 40,433 samples. The warm-started policy
   completed R3 in 397 CUDA steps. MAPPO then fine-tuned the shared actor
   and centralized critic for 40 updates.
   [Final experiment](../../experiments/e14_fullcourse/README.md)

## Final result

The best recorded CUDA checkpoint, u35, finished in 365 steps. Its Windows
CPU evaluation reproduced full-course success in 389 steps and cleared
gate 1 at step 214. At gate 2 the long head entered at step 255.96 and the
short head at step 369.45. These numbers describe the canonical R3 reset,
and the crossing order is reported separately from task success.
[CUDA summary](../../experiments/e14_fullcourse/eval_summary.json) ·
[CPU evaluation](../../experiments/e14_fullcourse/eval_u35_r3.json)
