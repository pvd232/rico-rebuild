# Donor confirmation and FIT-calibrated reconstruction

This is an exploratory extension: the previous +0.0002 donor confirmation gate was not met. The full 128D teacher anchor still fades from 1 to 0.1; teacher epoch 15 and student epoch 32 are fixed. All new teacher/student/metric states are freshly initialized. Targets are observed FIT responses. No ensembles or historical predictor supervision. Historical student states are used only in a separate FIT readout calibration process; only a scalar ridge crosses into fresh training. The authoritative frozen pointer is unchanged.

## Donor withholding

| Panel | Variant | Mean HOLD | Worst HOLD | Mean TUNE | HOLD change | Wins |
|---|---|---:|---:|---:|---:|---:|
| confirmation | baseline | 0.578255359 | 0.577985609 | 0.348910091 | +0.000000000 | 0/2 |
| confirmation | episodic | 0.578313546 | 0.578038964 | 0.348985325 | +0.000058187 | 2/2 |
| aggregate | baseline | 0.578549511 | 0.577985609 | 0.348960091 | +0.000000000 | 0/6 |
| aggregate | episodic | 0.578638345 | 0.578038964 | 0.349036215 | +0.000088833 | 6/6 |

| Teacher | Student | Baseline HOLD | Withholding HOLD | HOLD change | TUNE change |
|---|---|---:|---:|---:|---:|
| 123460 | 123460 | 0.579008275 | 0.579076869 | +0.000068594 | +0.000090562 |
| 123460 | 123461 | 0.579190667 | 0.579228786 | +0.000038119 | +0.000049620 |
| 123461 | 123460 | 0.578265342 | 0.578489583 | +0.000224241 | +0.000104491 |
| 123461 | 123461 | 0.578322066 | 0.578407739 | +0.000085673 | +0.000061598 |
| 123462 | 123460 | 0.578525110 | 0.578588127 | +0.000063017 | +0.000117407 |
| 123462 | 123461 | 0.577985609 | 0.578038964 | +0.000053356 | +0.000033061 |

Donor withholding improves both new student seeds on HOLD and TUNE. Across all three teachers, all six matched pairs improve both metrics at the fixed32 endpoint; all six also improve both at16. The aggregate HOLD gain is +0.000088833 and TUNE gain +0.000076123. This supports retaining donor withholding as a modest research improvement, while the three-teacher mean0.578638345 remains0.001361655 below0.58. It does not justify a claim of reaching the target or broad robustness.

The aggregate combines scores from six separate models; it does not average their predictions. Three teacher seeds remain a small panel. Only the third-teacher comparisons are new; the first four comparisons are the prior exploratory screen. HOLD is adaptive development data.

## FIT-only ridge calibration

Selected ridge: **0.01**, compared with the original 1e-4. Original CV MSE 1.021222782; selected 0.952116107; training-fold intercept 1.001556430. Selected decoder beats the intercept in 4/4 baseline states. Fresh-training gate passed: True.

The grid uses two fixed fivefold partitions of FIT and the four baseline student32 embeddings. No HOLD/TUNE arrays or scores are accessed by calibration. Embeddings and fixed upstream preprocessing already saw FIT: this is readout-only calibration, not unbiased validation of the whole model. The ridge is selected adaptively within these diagnostic folds.

| Ridge | Mean CV MSE |
|---:|---:|
| 1e-06 | 1.053335752 |
| 3e-06 | 1.052279147 |
| 1e-05 | 1.048807888 |
| 3e-05 | 1.040436228 |
| 0.0001 | 1.021222782 |
| 0.0003 | 0.995729349 |
| 0.001 | 0.968530344 |
| 0.003 | 0.953247814 |
| 0.01 | 0.952116107 |
| 0.03 | 0.963271073 |
| 0.1 | 0.980069097 |
| 0.3 | 0.991712869 |
| 1 | 0.998114785 |
| 3 | 1.000349685 |
| 10 | 1.001187604 |

## Fresh training with calibrated ridge

| Variant | Mean HOLD | Worst HOLD | Mean TUNE | HOLD change | Wins |
|---|---:|---:|---:|---:|---:|
| baseline | 0.578696587 | 0.578265342 | 0.348985092 | +0.000000000 | 0/4 |
| varpro | 0.578714928 | 0.578302689 | 0.348957005 | +0.000018341 | 3/4 |

The 100-fold stronger ridge fixes the poor decoder-only CV result in this diagnostic, but contributes little to the deployed retrieval predictor. Mean HOLD improves only0.000018341, with3/4 wins, while TUNE declines in all four pairs. At the same calibrated ridge, reconstruction training improves fivefold decoder MSE from0.952585874 to0.951510048, a small incremental change. The weighted reconstruction gradient at32 is0.006260737 versus0.229821555 for alignment; it is much smaller than with the original weak ridge. That may limit its effect, but gradient magnitude alone does not establish the cause. Reconstruction weight stayed0.1 by protocol. I would park this auxiliary objective at its tested strength and retain donor withholding; no combined arm or additional strength search was run.

| Epoch | Raw alignment | Raw reconstruction | Weighted reconstruction | Weighted ridge penalty | Weighted alignment gradient | Weighted reconstruction gradient |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.996651351 | 0.940182874 | 0.094018287 | 0.001959798 | 0.621526539 | 0.005641441 |
| 16 | 0.231126741 | 0.899712188 | 0.089971219 | 0.002983671 | 0.225384779 | 0.005745930 |
| 32 | 0.202307418 | 0.894246280 | 0.089424628 | 0.003153681 | 0.229821555 | 0.006260737 |

| Variant | Epoch | Optimal FIT MSE | Decoder-only fivefold MSE | Ridge penalty |
|---|---:|---:|---:|---:|
| baseline | 0 | 0.940182874 | 0.997202487 | 0.019597982 |
| baseline | 16 | 0.901458254 | 0.956554344 | 0.029172674 |
| baseline | 32 | 0.896140317 | 0.952585874 | 0.030812025 |
| varpro | 0 | 0.940182874 | 0.997202487 | 0.019597982 |
| varpro | 16 | 0.899712188 | 0.955607540 | 0.029836709 |
| varpro | 32 | 0.894246280 | 0.951510048 | 0.031536807 |

The post-training diagnostic uses the first fivefold partition at the fixed selected ridge for both variants. It shares the calibration limitations. Weighted reconstruction in the preceding table is MSE only; the weighted ridge penalty is also included in the actual training objective. Gradient probes evaluate the fixed128 FIT queries using the decoder fitted on all FIT; actual reconstruction updates use all FIT.


## Receipts and checks

Fixed epoch-32 endpoint, with epoch 16 reported in the machine-readable summary. No best-epoch selection. Every saved checkpoint was replayed in a fresh process, including loss/readout/prediction checks; cloud files were verified individually. Third-teacher historical baseline reproduction is not applicable: it has no earlier full fading-anchor baseline. Fresh initialization and replay are verified. The two-teacher ridge baseline exactly reproduces the historical baseline metrics.

### donor_confirm_20260928

- [Run](https://github.com/pvd232/rico-rebuild/actions/runs/36405437227), executed source `9382b25925d244755b55f362981e84e75e3f00aa`.
- Cloud revision `07489a82d2a3523d56995cb19d886c927614ee2a2622ed2675751ed6a8ee290d`.
- Checkpoints 20; replay max error 0.0; verified cloud files 137.
- [Exact checkpoint receipts](donor_confirm_20260928/receipt.json), [protocol](donor_confirm_20260928/protocol.json), [student loss logs](donor_confirm_20260928/student_loss_trajectories.csv), [teacher loss logs](donor_confirm_20260928/teacher_loss_trajectories.csv), [loss figure](donor_confirm_20260928/loss_trajectories.png).

### ridge_calibrated_20260928

- [Run](https://github.com/pvd232/rico-rebuild/actions/runs/36405437227), executed source `9382b25925d244755b55f362981e84e75e3f00aa`.
- Cloud revision `04fc7e92844e4331598843dd2582bb0815f71948098650aaa88a570d4d6e1c43`.
- Checkpoints 40; replay max error 0.0; verified cloud files 229.
- [Exact checkpoint receipts](ridge_calibrated_20260928/receipt.json), [protocol](ridge_calibrated_20260928/protocol.json), [student loss logs](ridge_calibrated_20260928/student_loss_trajectories.csv), [teacher loss logs](ridge_calibrated_20260928/teacher_loss_trajectories.csv), [loss figure](ridge_calibrated_20260928/loss_trajectories.png).
