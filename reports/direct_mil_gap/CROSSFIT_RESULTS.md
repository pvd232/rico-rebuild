# FIT cross-fitting and teacher-input probes

> Teacher restoration completed: [full contract screen and confirmed raw210 follow-up](TEACHER_RESTORATION_RESULTS.md). Canonical HOLD **0.589169143**; mean HOLD **0.589480016**. Prior checkpoints remain pinned.

> September27 teacher-input continuation: [all probes, seed confirmations and promoted response210 candidate](TEACHER_PROBE_RESULTS.md). Canonical HOLD **0.589303211**; three-seed mean HOLD **0.588972465**.

All experiments ran through GitHub Actions on `mantra-rico-l4` (NVIDIA L4). Metrics here use the adopted historical-treated/current-controls evaluation population unless explicitly marked otherwise. The cluster control predictor, control descriptors, control-program bank, and alpha10000 gene shift remained frozen.

## Cross-fitted calibration result

The seven-variant canonical screen selected `OOF_lower_shrink` on TUNE (+0.000542072). Only that arm and the immutable reference were confirmed across the other two seeds. The final paired mean-TUNE winner is **`OOF_lower_shrink`**.

| Three-seed comparison | Mean TUNE | Mean HOLD | Delta TUNE | Delta HOLD |
|---|---:|---:|---:|---:|
| Frozen reference | 0.366201450 | 0.587319453 | — | — |
| OOF lower shrink | 0.366788628 | 0.587171514 | +0.000587178 | -0.000147938 |

The historical-strength residual corrections failed TUNE. Adding route16 did not rescue them. The lower-shrink result is the predeclared alpha1400/shrink0.20/no-slope readout over coefficient210 plus the existing control20. Selection never used HOLD. A small TUNE advantage is not evidence that the historical HOLD gap has been recovered.

## Every completed calibration arm

Each arm retains the exact full-FIT selected production student. Calibration arms additionally trained fold-specific students to produce their FIT readout-training predictions. The delta is paired against the same frozen seed.

| Arm | Changed from frozen current | Retrained? | TUNE PD | Step02 HOLD | Step03 HOLD | Paired delta HOLD | Run |
|---|---|---|---:|---:|---:|---:|---|
| reference_s123460 | none | OOF only: False | 0.367101382 | 0.585620926 | 0.585620926 | +0.000000000 | [36337302608](https://github.com/pvd232/rico-rebuild/actions/runs/36337302608) |
| OOF_historical_s123460 | {'alpha': 1400.0, 'features': 'coeff_control', 'shrink': 0.58, 'slopes': True} | OOF only: True | 0.364408002 | 0.585620926 | 0.580159144 | -0.005461782 | [36337302608](https://github.com/pvd232/rico-rebuild/actions/runs/36337302608) |
| OOF_no_slopes_s123460 | {'alpha': 1400.0, 'features': 'coeff_control', 'shrink': 0.58, 'slopes': False} | OOF only: True | 0.364415411 | 0.585620926 | 0.579998382 | -0.005622543 | [36337302608](https://github.com/pvd232/rico-rebuild/actions/runs/36337302608) |
| OOF_routes16_s123460 | {'alpha': 1400.0, 'features': 'coeff_routes_control', 'shrink': 0.58, 'slopes': False} | OOF only: True | 0.364013237 | 0.585620926 | 0.580118528 | -0.005502397 | [36337302608](https://github.com/pvd232/rico-rebuild/actions/runs/36337302608) |
| OOF_stronger_ridge_s123460 | {'alpha': 14000.0, 'features': 'coeff_control', 'shrink': 0.58, 'slopes': False} | OOF only: True | 0.367056293 | 0.585620926 | 0.584116528 | -0.001504398 | [36337302608](https://github.com/pvd232/rico-rebuild/actions/runs/36337302608) |
| OOF_lower_shrink_s123460 | {'alpha': 1400.0, 'features': 'coeff_control', 'shrink': 0.2, 'slopes': False} | OOF only: True | 0.367643454 | 0.585620926 | 0.585633461 | +0.000012535 | [36337302608](https://github.com/pvd232/rico-rebuild/actions/runs/36337302608) |
| OOF_coefficients_only_s123460 | {'alpha': 1400.0, 'features': 'coeff', 'shrink': 0.58, 'slopes': False} | OOF only: True | 0.366742905 | 0.585620926 | 0.583181583 | -0.002439343 | [36337302608](https://github.com/pvd232/rico-rebuild/actions/runs/36337302608) |
| OOF_slope_only_s123460 | {'alpha': None, 'features': 'none', 'shrink': 0.0, 'slopes': True} | OOF only: True | 0.367112855 | 0.585620926 | 0.585612205 | -0.000008721 | [36337302608](https://github.com/pvd232/rico-rebuild/actions/runs/36337302608) |
| reference_s123461 | none | OOF only: False | 0.365706533 | 0.588071575 | 0.588071575 | +0.000000000 | [36337643480](https://github.com/pvd232/rico-rebuild/actions/runs/36337643480) |
| OOF_lower_shrink_s123461 | {'alpha': 1400.0, 'features': 'coeff_control', 'shrink': 0.2, 'slopes': False} | OOF only: True | 0.366374935 | 0.588071575 | 0.587849757 | -0.000221818 | [36337643480](https://github.com/pvd232/rico-rebuild/actions/runs/36337643480) |
| reference_s123462 | none | OOF only: False | 0.365796434 | 0.588265858 | 0.588265858 | +0.000000000 | [36337643480](https://github.com/pvd232/rico-rebuild/actions/runs/36337643480) |
| OOF_lower_shrink_s123462 | {'alpha': 1400.0, 'features': 'coeff_control', 'shrink': 0.2, 'slopes': False} | OOF only: True | 0.366347493 | 0.588265858 | 0.588031326 | -0.000234531 | [36337643480](https://github.com/pvd232/rico-rebuild/actions/runs/36337643480) |

## Cross-fitting scope and limitations

Three balanced perturbation folds were fixed with seed20260927. Each fold rebuilt response210 SVD/decoder/targets, teacher response64 projection, current Family64 conditioning/similarity, modern supervised shared encoder and student descriptor, teacher10, and student16 without that fold’s response labels. All treated cells of a perturbation remained together. Each held-out FIT prediction was decoded with that fold’s decoder before mapping to the calibrator’s common full-FIT coefficient frame. No common-frame information fed back into a fold model.

The existing control system and fixed gene axis were conditioned on throughout. This is response-path cross-fitting conditional on that fixed control system, not a fully cross-fitted control pipeline. Fold models have951 or952 donors; the deployed frozen model has1427. That training-size and distribution mismatch remains. A failure of this readout recipe does not exclude all possible cross-fitting methods.

Raw FIT cell projections used the restored202537 treated cells, the unchanged10576 controls, and frozen transport/mean anchors. The maximum projected mean consistency error was3.4347176551818848e-06. There was no lossy inverse reconstruction of210-D cells from saved64-D bags.

All three original students replayed byte-exactly (maximum prediction error0.0) before the first intervention. Every fold student and fitted readout also passed fresh-process exact prediction replay. The canonical screen’s144 cloud files were verified; fold states, preprocessing, cell IDs, and source hashes are pinned.

## Every completed fold model

These are diagnostic OOF generators, not production candidates. All fold HOLD predictions were frozen before the calibration screen opened new-arm HOLD truth.

| Fold | Seed | Training donors | Held-out FIT PD | TUNE PD | HOLD PD | Query-only HOLD |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 123460 | 951 | 0.364054125 | 0.354471563 | 0.572404505 | 0.546073629 |
| 1 | 123460 | 951 | 0.367956195 | 0.361445435 | 0.573391040 | 0.543585812 |
| 2 | 123460 | 952 | 0.374099554 | 0.356031578 | 0.567233759 | 0.540082953 |
| 0 | 123461 | 951 | 0.364676575 | 0.355453722 | 0.572649309 | 0.544305850 |
| 1 | 123461 | 951 | 0.367388875 | 0.360185243 | 0.572884405 | 0.543541893 |
| 2 | 123461 | 952 | 0.376067906 | 0.355469893 | 0.568868489 | 0.540815052 |
| 0 | 123462 | 951 | 0.364349220 | 0.354344913 | 0.571596483 | 0.543865813 |
| 1 | 123462 | 951 | 0.368181385 | 0.360816555 | 0.572099441 | 0.543904877 |
| 2 | 123462 | 952 | 0.374705330 | 0.354400274 | 0.566957980 | 0.539826392 |

Student identity rank/cosine/alignment, per-term losses, coefficient correlations and donor concentration/logit diagnostics are in each run’s JSON. For fold-training histories, the internal `tune` batch concatenates held-out FIT and external TUNE rows; those combined loss/correlation diagnostics must not be called external-TUNE-only. The table’s TUNE PD uses external TUNE alone. Calibration-arm student diagnostics are inherited unchanged from the frozen full-FIT upstream model.

## Original scoring truth, kept separate

This table applies the originally requested nominal recovery formula against0.574751 and0.6025499489 using original scoring truth. It must not be mixed with the adopted-population table above. Only canonical arms are included.

| Arm | Original-truth HOLD | Delta vs0.574751 | Nominal recovered fraction |
|---|---:|---:|---:|
| reference_s123460 | 0.573235198 | -0.001515802 | -5.453% |
| OOF_historical_s123460 | 0.568795756 | -0.005955244 | -21.423% |
| OOF_no_slopes_s123460 | 0.568644920 | -0.006106080 | -21.965% |
| OOF_routes16_s123460 | 0.568894579 | -0.005856421 | -21.067% |
| OOF_stronger_ridge_s123460 | 0.572162222 | -0.002588778 | -9.313% |
| OOF_lower_shrink_s123460 | 0.573513590 | -0.001237410 | -4.451% |
| OOF_coefficients_only_s123460 | 0.570948883 | -0.003802117 | -13.677% |
| OOF_slope_only_s123460 | 0.573249811 | -0.001501189 | -5.400% |

## Teacher normalization screen

Only the current64-D teacher cell-input normalization changed. Response information, Family64 conditioning, architecture/objective, teacher10/student16, student descriptor, donors, scorer and control branch remained fixed. The full-FIT current teacher was first reconstructed exactly as a code-path gate. This does not claim to reconstruct the full historical teacher.

TUNE gate outcome: `reference`; promotion gate passed: `False`.

| Arm | TUNE PD | HOLD PD | Delta HOLD vs frozen canonical | Query-only HOLD |
|---|---:|---:|---:|---:|
| sampled_valid_cells_s123460 | 0.366789191 | 0.585469782 | -0.000151144 | 0.551787329 |
| historical_padding_inclusive_s123460 | 0.366713113 | 0.585483063 | -0.000137863 | 0.551587910 |

## Provenance and legality

For fitted interventions: FIT used for fitting=yes; TUNE used for selection only=yes; FIT+TUNE refit=no; new-arm HOLD response truth accessed before prediction/configuration freeze=no. The source commit, checkpoint/readout hashes, input hashes, chosen epoch/config and HOLD prediction hash are recorded per arm in JSON. All cloud revisions below are verified.

| Actions run | Source commit | Viper revision | Verified files |
|---|---|---|---:|
| [36337302608](https://github.com/pvd232/rico-rebuild/actions/runs/36337302608) | `6c17c9f0f31e97f5d4d202cf172e3d27dfaab0ab` | `eb35c74742da8805f56eeeac66908fdaebdbde950652da245fc5545425dc4fe3` | 144 |
| [36337643480](https://github.com/pvd232/rico-rebuild/actions/runs/36337643480) | `3fe013ae24df40e4549d6ac8da6e78ca6a0d7a57` | `04ab5fd94bd4ce20a29660a9e8bc054c420ab9d271c5291bf557096503248a76` | 67 |
| [36337723199](https://github.com/pvd232/rico-rebuild/actions/runs/36337723199) | `062723c57e09e61990ee6491eb4b731bad202d60` | `db22f0de3addd31a868c67584f3b5a2dae1d9cc4d8b7501e3efafc0fbed89a4b` | 29 |

The first readiness Action completed its GPU/artifact check but hit GitHub’s artifact quota during upload. The first restore attempt failed because the empty cache root had not yet been created; that was fixed before successful exact replay. Neither was a completed numerical arm. Results were persisted through the existing ViperCloud path.
