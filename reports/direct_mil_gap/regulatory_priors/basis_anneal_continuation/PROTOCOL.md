# Annealed and frozen basis continuations

Follow-up authorized on 2026-10-01 after the original one-seed screen. Full128/activity32 and full256/activity64 were competitive on TUNE and development HOLD. They stopped at pass16 before the final predictor learning-rate phase; no claim of optimization convergence was established.

For each rank pair, fork the exact original pass16 model, teacher, optimizer states and refreshed dependencies into two continuations. Complete passes17–32 without a validation plateau cutoff. A numerical failure aborts the run. No prefix training is repeated.

| Fork | Basis update | Other training |
|---|---|---|
| Annealed | Cosine LR from1e-5 at17 to1e-6 at32; orthogonality retraction; refresh all basis-dependent inputs after each pass | Original phase3 predictor base LR1e-4 and gain LR0.005; one teacher-adaptation epoch per pass |
| Frozen | No basis gradient, optimizer update or retraction; keep basis-dependent feature and control fits fixed | Identical predictor and teacher schedule |

The two forks share their initial checkpoint and per-pass batch/hiding streams. Every resumed checkpoint must replay its saved TUNE score. Preserve earlier checkpoints and optimizer histories. All four forks run in two resident processes, one per rank pair.

Record TUNE each pass and full-FIT scores every four passes. Measure actual coordinate changes, subspace changes and principal angles, Stiefel-projected minibatch gradient norms, Family64 drift and teacher-key drift. A smaller step caused by lowering the learning rate does not by itself prove convergence.

Report three endpoints: best TUNE among16–32; fixed pass32; best TUNE over the original and extended trajectory. The last endpoint retains the earlier best checkpoint if continuation never improves it. Seal all new predictions before separate HOLD scoring. Compare annealed versus frozen at both matched pass32 and TUNE-selected late endpoints, with paired identity intervals. HOLD has already been used for development; this is exploratory, not a fresh test or a seed-robust result.

The frozen control isolates additional basis updates after16. Both forks already inherit12 passes of basis learning. It does not establish whether the earlier gain came from learning versus the SVD initialization, nor whether an annealing schedule started before16 would perform differently. The upstream fits remain alternating and outside autograd.

Expected new predictor budget:64 full-FIT passes, roughly30 minutes based on the previous measured timings. No larger rank sweep is part of this continuation.
