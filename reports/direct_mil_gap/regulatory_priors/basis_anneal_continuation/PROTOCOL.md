# Annealed and frozen basis continuations

Follow-up authorized on 2026-10-01 after the original one-seed screen. Full 128 / activity 32 and full 256 / activity 64 were competitive on TUNE and development HOLD. They stopped at pass 16 before the final predictor learning-rate phase; optimization convergence had not been established.

Here, 128/32 means a learned 128-dimensional response basis and 32 activity programs. The program gene map is composed from that same basis: \(V=DA\), with \(D\in\mathbb{R}^{5000\times K}\) and \(A\in\mathbb{R}^{K\times r}\). Freezing the basis fixes \(D\); activity coefficients and the shared decoder continue learning.

For each rank pair, fork the exact original pass-16 model, teacher, optimizer states and refreshed dependencies into two continuations. Complete passes 17–32 without a validation plateau cutoff. A numerical failure aborts the run. No prefix training is repeated.

| Fork | Basis update | Other training |
|---|---|---|
| Annealed | Cosine LR from 1e-5 at pass 17 to 1e-6 at pass 32; orthogonality retraction; refresh all basis-dependent inputs after each pass | Original phase-3 predictor base LR 1e-4 and gain LR 0.005; one teacher-adaptation epoch per pass |
| Frozen | No basis gradient, optimizer update or retraction; keep basis-dependent feature and control fits fixed | Identical predictor and teacher schedule |

The two forks share their initial checkpoint and per-pass batch/hiding streams. Every resumed checkpoint must replay its saved TUNE score. Preserve earlier checkpoints and optimizer histories. All four forks run in two resident processes, one per rank pair.

Record TUNE each pass and full-FIT scores every four passes. Measure actual coordinate changes, subspace changes and principal angles, Stiefel-projected minibatch gradient norms, Family64 drift and teacher-key drift. A smaller step caused by lowering the learning rate does not by itself prove convergence.

Report three endpoints: best TUNE among passes 16–32; fixed pass 32; best TUNE over the original and extended trajectory. The last endpoint retains the earlier best checkpoint if continuation never improves it. Seal all new predictions before separate HOLD scoring. Compare annealed versus frozen at both matched pass 32 and TUNE-selected late endpoints, with paired identity intervals. HOLD has already been used for development; this is exploratory, not a fresh test or a seed-robust result.

The frozen control isolates additional basis updates after pass 16. Both forks already inherit 12 passes of basis learning. It does not establish whether the earlier gain came from learning versus the SVD initialization, nor whether an annealing schedule started before pass 16 would perform differently. The upstream fits remain alternating and outside autograd.

Expected new predictor budget: 64 full-FIT passes, roughly 30 minutes based on the previous measured timings. No larger rank sweep is part of this continuation.
