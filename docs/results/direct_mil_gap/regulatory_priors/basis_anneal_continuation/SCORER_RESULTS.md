# Basis annealing and frozen-basis continuations

Four matched forks from the original pass16 checkpoints. Each ran16 additional full-FIT passes. Annealed basis LR decreased from1e-5 to1e-6; frozen controls retained the identical starting basis. Both used the original phase3 predictor schedule and teacher adaptation.

| Configuration | Pass16 TUNE | Best late pass | Best late TUNE | Best late HOLD | Pass32 TUNE | Pass32 HOLD | Overall selected pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128/32 annealed | 0.653670 | 17 | 0.653869 | 0.614450 | 0.651869 | 0.613277 | 5 |
| 128/32 frozen | 0.653670 | 17 | 0.653929 | 0.614480 | 0.652506 | 0.613721 | 5 |
| 256/64 annealed | 0.649812 | 16 | 0.649812 | 0.614432 | 0.646925 | 0.612416 | 5 |
| 256/64 frozen | 0.649812 | 17 | 0.649844 | 0.614276 | 0.647525 | 0.612442 | 5 |

| Matched comparison: annealed minus frozen | Endpoint | TUNE delta | HOLD delta | HOLD paired95% |
|---|---|---:|---:|---|
| B128_S32 | final32 | -0.000637 | -0.000444 | [-0.000607, -0.000293] |
| B128_S32 | late_selected | -0.000060 | -0.000030 | [-0.000048, -0.000013] |
| B256_S64 | final32 | -0.000600 | -0.000025 | [-0.000267, +0.000219] |
| B256_S64 | late_selected | -0.000031 | +0.000155 | [-0.000199, +0.000497] |

| Configuration | Final basis LR | Pass32 subspace step (RMS sine) | Pass16-to32 max principal angle | Projected gradient RMS at32 |
|---|---:|---:|---:|---:|
| 128/32 annealed | 1e-06 | 0.000161664 | 5.10761 degrees | 0.0157252 |
| 128/32 frozen | 0 | 0 | 0 degrees | frozen |
| 256/64 annealed | 1e-06 | 0.000163105 | 7.68239 degrees | 0.0153351 |
| 256/64 frozen | 0 | 0 | 0 degrees | frozen |

Select checkpoints by TUNE only. Best late includes the common pass16 start; overall selection also retains the earlier best checkpoint when continuation fails to exceed it. HOLD is a previously used development set; all current endpoints were sealed before scoring. Paired intervals bootstrap identities5000 times and do not measure seed variability or correct for multiple comparisons.

The frozen control isolates further basis changes after pass16. Both forks already contain12 passes of earlier basis learning. This does not isolate learning versus SVD initialization during the earlier prefix. Feature/teacher fitting remains alternating; there is no gradient through every upstream refit. Smaller steps under a reduced learning rate alone do not prove convergence; projected gradients, training loss and validation trajectories must be considered together.
