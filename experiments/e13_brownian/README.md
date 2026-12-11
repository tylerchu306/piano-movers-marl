# e13_brownian — reverse curriculum with Brownian starts

Try one iteration of [Florensa et al., Algorithm 1](https://proceedings.mlr.press/v78/florensa17a/florensa17a.pdf)
for the two-agent full T. Keep the final success condition after gate 2
and use the existing shared actor and centralized critic. No temporary
goal or policy switch is used.

[Implementation](code/curriculum.py). Each round samples feasible poses
from short VMAS rollouts under clipped Gaussian forces, mixes 4 new starts
with 2 historical starts, updates MAPPO, and measures success per start.
Starts with both successes and failures become the next frontier and
are added to the historical pool.

The trial begins at the already-trained R2 frontier to reuse existing
learning. The paper starts its curriculum from a goal state. This
prototype stores payload pose only and resets with zero velocity,
uses MAPPO in place of TRPO, and uses three evaluation episodes per
pose with success bounds strictly between zero and one. Adam is initialized
fresh each time the one-round entry point loads network weights.

- [Initial pose pool](seeds_r2.json) copied from the
  [recorded R2 evaluation poses](../e12_reverse/r2/test_pool/results.json).
  SHA-256 `323F23104C258C4EE5E739FE5827A8E6809BDAD2ADE2EBC5F2E8C174D70853F3`.
- [Source weights](source_r2.pt) copied from
  [R2 update 100](../e12_reverse/r2/mappo_update_100.pt).
  SHA-256 `84365DB06EB15215117104E6C61CA7FA8E5D2FA00C66199A76328EAF80C672BC`.
- [One-update smoke test](test_k1/README.md) and [execution log](test_k1.log).

This directory has no Git metadata. Shared source hashes used in the trial:

| File | SHA-256 |
| --- | --- |
| `piano_movers/train_mappo.py` | `7EE1EEB17DE281256307B536CC6A98E3FC16D9AC358868EF757B1E4AB546815B` |
| `piano_movers/scenarios/t_piano.py` | `EBEDBFBE42BC98415B1930A7410A3FF5F2E81DFE39C5BBD5BC9BC5446D1D241B` |
| `piano_movers/mappo_network.py` | `C25C3B89EC73B26007E18AE4A677E7622750EBFB5B4E590C609E43F6E4ED7EB2` |
| `piano_movers/training/trainer.py` | `A6835F71080ECB430FFBFB6D1B6AC87C10D98624953D2F39664465B1240B6B8D` |
| `piano_movers/training/rollout_buffer.py` | `0397259CA396F1B1C610888751B65551834A8C48E12FC3F377F8F5864AD934FB` |
| `piano_movers/training/loss.py` | `7B5B5B472EB40CF513F23FC419914EFBBCCB75F340A8511E90C6C04D317F44E1` |
| `scripts/check_reverse_gate2.py` | `8119C7B5764AFF2B427368F0B1AE7D9348588CF870554405CC9FDCCAEE641E73` |
