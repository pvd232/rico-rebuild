# Quick frozen-initial-basis control: 128/32

**Direction: freeze the response basis under the current training procedure.** The frozen control outperformed the learned arm at every pass after basis learning began. This overturns the earlier interpretation that the leading rank configurations themselves provided evidence for beneficial basis learning.

Both arms use the same initial rank-128 response basis and rank-32 activity representation, seed 123460, initial teacher and dependencies, predictor initialization, objective, minibatch/hiding streams, and learning-rate schedule. The frozen arm keeps the basis fixed throughout; the activity map, predictor and teacher continue learning. Both arms are compared over the first eight passes. The existing learned arm supplies the comparator, avoiding an unnecessary rerun.

| Best TUNE-selected checkpoint within eight passes | Selected pass | TUNE | Development HOLD |
|---|---:|---:|---:|
| Learned response basis | 5 | 0.660639 | 0.620660 |
| Frozen initial response basis | 8 | **0.662043** | **0.621907** |

Frozen minus learned: **+0.001404 TUNE and +0.001247 HOLD**. The selected-checkpoint HOLD paired 95% identity-bootstrap interval is [-0.000491, +0.002983], so this one-seed probe is directional evidence, not a definitive population-level claim.

The same-pass comparison supports that direction independently of checkpoint selection. At pass 5, frozen achieves TUNE 0.660951 and HOLD 0.620955. Its HOLD advantage over learned is +0.000295, with paired 95% interval [+0.000164, +0.000438].

| Pass | Learned TUNE | Frozen TUNE | Frozen advantage |
|---|---:|---:|---:|
| 1 | 0.639625 | 0.639625 | 0.000000 |
| 2 | 0.651969 | 0.651969 | 0.000000 |
| 3 | 0.658053 | 0.658053 | 0.000000 |
| 4 | 0.660014 | 0.660014 | 0.000000 |
| 5 | 0.660639 | 0.660951 | +0.000312 |
| 6 | 0.660527 | 0.661327 | +0.000801 |
| 7 | 0.660081 | 0.661443 | +0.001361 |
| 8 | 0.660056 | 0.662043 | +0.001987 |

The common first four passes matched exactly in TUNE, basis hashes, main/control Family64 hashes, and teacher-key hashes. Per-identity predictions reproduced within an absolute tolerance of 1e-6. The initialization receipt also matched. Original warmup already suppressed basis updates in those passes; the frozen control then disables basis gradients while the comparator starts learning. The growing separation begins at that intervention.

Learning includes the necessary response-dependent feature/control refits and changing teacher targets. Thus the causal comparison concerns enabling basis learning in this alternating pipeline. It does not isolate parameter updates from their required downstream changes. The activity composition remains V = D A: D stays fixed in the control while A and the rest of the predictor learn.

Retain the frozen pass-8 checkpoint as the promising compact candidate. It was still improving at the end of this short probe; convergence and its best eventual checkpoint were not tested. No extra epochs or ranks were launched. This probe covers 128/32 only. HOLD is previously used development evidence; intervals bootstrap identities 2,000 times, not seeds.

Training took **3 minutes 54 seconds**, including setup and sealing; scoring took 6 seconds. Exactly eight new passes were run. Predictions were sealed and hashes checked before HOLD scoring. Artifacts were uploaded before the GPU VM shutdown command was issued.

[Run 36969014390](https://github.com/pvd232/rico-rebuild/actions/runs/36969014390) · [source ac90fffa](https://github.com/pvd232/rico-rebuild/commit/ac90fffaf136e10eed808deec6dcec67162ca156). Method hash: `7c7f737475d7896449d2a7debb3e1515966425e951132a66c4905b80770259d9`.

Evidence: [results](../../../../../archive/reports/direct_mil_gap/regulatory_priors/frozen_initial_basis_probe/results.json), [training history](../../../../../archive/reports/direct_mil_gap/regulatory_priors/frozen_initial_basis_probe/training.json), [method receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/frozen_initial_basis_probe/method_receipt.json), [prediction seal](../../../../../archive/reports/direct_mil_gap/regulatory_priors/frozen_initial_basis_probe/seal.json), [per-identity scores](../../../../../archive/reports/direct_mil_gap/regulatory_priors/frozen_initial_basis_probe/per_identity_scores.npz), [execution and shutdown receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/frozen_initial_basis_probe/execution_receipt.json).
