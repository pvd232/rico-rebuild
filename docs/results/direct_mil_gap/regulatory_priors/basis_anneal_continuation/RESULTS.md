# Basis annealing continuation: no recovery after pass 16

Completed on 2026-10-01. Four matched continuations added 16 full-FIT passes each, with no repeated training prefix. Neither annealing nor freezing the basis recovered the earlier winner for either rank. All four full-trajectory selections retain their original pass-5 checkpoint. At the fixed pass-32 endpoint, annealing was slightly worse on TUNE than freezing for both ranks.

The result supports retaining the early checkpoints. It does not establish optimization convergence, nor show that an annealing schedule started earlier would fail. The specific tested hypothesis—smaller basis updates after pass 16 would unlock a better late checkpoint—was not supported.

## Selected models remain unchanged

Selection uses TUNE, never HOLD. Here, 128/32 means a full response basis of rank 128 and 32 activity programs composed from that basis. The fixed reference uses full rank 210 and 64 shared activity programs.

| Model | Selected pass | TUNE | Development HOLD |
|---|---:|---:|---:|
| Learned 128/32 | 5 | 0.660639 | 0.620660 |
| Learned 256/64 | 5 | 0.660781 | 0.620635 |
| Fixed shared 210/64 reference | 6 | 0.659273 | 0.618911 |

The learned configurations still lead this reference on point estimates. Their HOLD advantages, +0.001749 and +0.001724, have paired 95% identity-bootstrap intervals of [-0.000424, +0.004004] and [-0.000638, +0.004156]. This remains one-seed development evidence. It does not isolate early basis learning from the benefit of the initial rank-specific representation and its rederived inputs.

## What the additional training did

Each pair starts from the same original pass-16 model, teacher, dependency state, and optimizer states. The annealed fork uses cosine basis LR 1e-5 → 1e-6 over passes 17–32. The frozen fork fixes the response basis exactly. Both use the original phase-3 predictor base LR 1e-4, gain LR 0.005, and one teacher-adaptation epoch per pass. The teacher retains its existing LR 0.001; it was not annealed. The activity coefficients and shared decoder continue learning in both forks.

| Rank / continuation | Full-FIT change, 16→32 | TUNE at 32 | HOLD at 32 | HOLD change from 16 |
|---|---:|---:|---:|---:|
| 128/32 annealed | +0.005549 | 0.651869 | 0.613277 | -0.001292 |
| 128/32 frozen | +0.004887 | 0.652506 | 0.613721 | -0.000848 |
| 256/64 annealed | +0.006746 | 0.646925 | 0.612416 | -0.002015 |
| 256/64 frozen | +0.004695 | 0.647525 | 0.612442 | -0.001990 |

FIT correlation improved while TUNE and HOLD declined. The sum of recorded training-loss components also fell in every fork; most of that reduction came from the alignment term. Full-FIT MSE improved slightly in three forks and worsened slightly in 128/32 frozen. These trajectories are consistent with continued fitting without improved generalization. They do not identify overfitting, objective mismatch, or changing teacher inputs as the sole cause.

Allowing selection within the late interval does not rescue the comparison:

| Rank / continuation | Best pass within 16–32 | TUNE | HOLD |
|---|---:|---:|---:|
| 128/32 annealed | 17 | 0.653869 | 0.614450 |
| 128/32 frozen | 17 | 0.653929 | 0.614480 |
| 256/64 annealed | 16, the starting checkpoint | 0.649812 | 0.614432 |
| 256/64 frozen | 17 | 0.649844 | 0.614276 |

Every late selection remains substantially below its original pass-5 winner. The tiny first-pass TUNE upticks in three forks did not translate into HOLD improvements over the common starting point.

![Training and continuation curves](../../../../../archive/reports/direct_mil_gap/regulatory_priors/basis_anneal_continuation/learning_curves.png)

## Does continued basis learning help?

At the matched pass-32 endpoint:

| Annealed minus frozen | TUNE difference | HOLD difference | HOLD paired 95% interval |
|---|---:|---:|---|
| 128/32 | -0.000637 | -0.000444 | [-0.000607, -0.000293] |
| 256/64 | -0.000600 | -0.000025 | [-0.000267, +0.000219] |

There is no positive late-learning signal here. For 128/32, the small HOLD disadvantage is consistent across the identity bootstrap; for 256/64, HOLD is indistinguishable at this resolution. These intervals condition on one seed and the tested schedules. They do not correct for multiple comparisons or measure seed variability. The much larger common deterioration from the early checkpoints cannot be attributed solely to further basis updates, because the frozen continuations also deteriorate.

## Convergence evidence

The bases genuinely changed their expression subspaces, rather than merely changing coordinates within a fixed span. From pass 16 to 32, the maximum principal angle was 5.108° for 128/32 and 7.682° for 256/64; the RMS sine of the principal angles was 0.01209 and 0.01234. The frozen bases had exactly zero movement.

| Annealed model | Projected gradient RMS at 17 | At 32 | Subspace step at 17 | At 32 |
|---|---:|---:|---:|---:|
| 128/32 | 0.015900 | 0.015725 | 0.001628 | 0.000162 |
| 256/64 | 0.015410 | 0.015335 | 0.001661 | 0.000163 |

Subspace steps are RMS sines of successive principal angles. Gradients are minibatch norms projected onto the Stiefel tangent space, before clipping. The roughly tenfold smaller steps track the tenfold learning-rate reduction; the gradient norms barely decline. Stochastic gradient norms alone neither establish nor rule out convergence to a stationary point of the expected objective. Together with continuing FIT improvement, these records do not support a claim that optimization had finished.

The teacher is also still changing. Over the last four passes, retrieval-key relative Frobenius change averages about 11.82% per pass for 128/32 and 14.02% for 256/64, with almost the same movement in the frozen controls. This identifies a remaining moving input and limits any convergence claim about the full alternating system. It is not a causal demonstration that teacher drift caused the validation loss; key movement can include changes of coordinate frame. Annealing the basis alone did not stabilize or improve validation.

![Basis movement and projected gradients](../../../../../archive/reports/direct_mil_gap/regulatory_priors/basis_anneal_continuation/basis_diagnostics.png)

## Implication for the next model

Retain the pass-5 checkpoints and stop this continuation trajectory. The 128/32 model remains a sensible compact candidate: its HOLD point estimate is effectively tied with 256/64 while using a smaller basis. The slightly higher TUNE score of 256/64 does not establish a material advantage from the larger rank.

The next useful scheduling question would start from the early peak and address the predictor and teacher schedules together with the basis, rather than extending the already degraded pass-16 state again. That experiment was not run here. A claim that learning the basis itself improves prediction still requires a matched control frozen from the same initialization; freezing after pass 16 does not answer that question.

## Verification, scope, and cost

- All four restored checkpoints reproduced saved TUNE exactly (reported replay error 0.0). Complete student, gain, teacher, and optimizer states were restored.
- Batch and hiding sequence hashes match between forks for all 32 passes. The two frozen bases and their main/control Family64 representations stayed exactly unchanged.
- Annealed forks rebuilt every basis-dependent feature/control input after each pass. Teacher adaptation continued in both forks. Earlier source checkpoints were hash-verified as unchanged.
- All new prediction files and selected-checkpoint hashes were sealed before the scoring process opened HOLD outcomes. The scorer verified these hashes before reading truth. The original HOLD truth hash was checked.
- Upstream feature, control, and teacher fitting remains alternating; gradients do not flow through every upstream refit. This continuation is not a new fully end-to-end fit from raw inputs.
- Seed 123460; 1,703 FIT, 82 TUNE, 272 HOLD identities. HOLD was already used for development. Paired intervals resample identities 5,000 times and are exploratory.
- Exactly 64 additional predictor passes, in two resident training processes. Their combined wall time was 30:00: 23:26 inside predictor updates, 3:47 in per-pass dependency/teacher/evaluation work, and 2:47 in setup, restore, checkpoint/prediction persistence and other work outside timed passes (rounded). Separate scoring took 10 seconds. No training retries or repeated prefix fits were needed.

Run: [36936964129](https://github.com/pvd232/rico-rebuild/actions/runs/36936964129). Training/scoring source: [a447f574](https://github.com/pvd232/rico-rebuild/commit/a447f574bf11a5d7f32590e60c1c3561f5c46e08). Parent experiment: [full basis dependency sweep](../full_basis_dependency_sweep/RESULTS.md). Method hash: `cda4f970f716caf2150f885ff6263d5ab73adb0d4eff4d7f7de51a1a4609abf8`.

Machine-readable evidence: [results](../../../../../archive/reports/direct_mil_gap/regulatory_priors/basis_anneal_continuation/results.json), [trajectory analysis](../../../../../archive/reports/direct_mil_gap/regulatory_priors/basis_anneal_continuation/analysis.json), [execution receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/basis_anneal_continuation/execution_receipt.json), [protocol](PROTOCOL.md), [method receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/basis_anneal_continuation/method_receipt.json), [per-identity scores](../../../../../archive/reports/direct_mil_gap/regulatory_priors/basis_anneal_continuation/per_identity_scores.npz), and the four arm directories containing training histories, fork receipts and seals. [Scorer output](SCORER_RESULTS.md) preserves the automatically generated tables. Figures can be regenerated with `tools/analyze_basis_anneal_continuation.py`.
