# Teacher-input probes and promoted response210 candidate

> Teacher restoration completed: [full contract screen and confirmed raw210 follow-up](TEACHER_RESTORATION_RESULTS.md). Canonical HOLD **0.589169143**; mean HOLD **0.589480016**. Prior checkpoints remain pinned.

Promoted candidate: [`response_complement146:none`](../../../archive/configs/frozen_direct_mil_teacher_response210_candidate_2026-09-27.json). The teacher receives the full210-D cell-response information; the student retains its current176-D descriptor and is retrained against the resulting teacher keys. Canonical HOLD is **0.589303211**, versus **0.585620926** for the paired frozen reference.

Canonical TUNE also increases: 0.367101382383 → 0.367111318054, delta **+0.000009935671**. The user waived the original+0.0002 screening cutoff and approved promotion of this TUNE-positive A/B. Both canonical TUNE and HOLD had been reported by that point. The original screening freeze remains unchanged; the promotion decision is recorded separately in the candidate config. This is a paired acceptance versus the reference, not a claim that this arm maximizes TUNE across all probes.

The two extra student seeds used the same exact selected teacher checkpoint and fixed16 epochs. Their configurations were fixed before their HOLD scores were opened. They are a robustness check, with no new hyperparameter or checkpoint selection.

All numerical work ran in GitHub Actions on `mantra-rico-l4` (NVIDIA L4). The adopted evaluation contract is `historical_treated_current_controls_v1`. No control predictor, control program, ctrl19/control20 prediction, matched-control anchor or gene-shift regression was refitted.

## Paired three-seed results

| Configuration | Mean TUNE | Mean HOLD | Delta TUNE | Delta HOLD |
|---|---:|---:|---:|---:|
| Frozen reference | 0.366201450 | 0.587319453 | — | — |
| Response210 (promoted) | 0.366682845 | 0.588972465 | +0.000481396 | +0.001653013 |
| Frozen control20 in teacher conditioning | 0.366475178 | 0.587260918 | +0.000273728 | -0.000058535 |

## Every completed teacher arm

Step02 and Step03 scores coincide here because these arms add no Step03 calibration. Deltas are paired by seed. The recovery column is the incremental fraction of the same-seed gap between the frozen reference and0.608486435; it is not the original-population nominal formula.

| Arm | Changed from current | Retrained? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Paired delta HOLD | Incremental recovered gap |
|---|---|---|---:|---:|---:|---:|---:|
| Frozen canonical | None | No | 0.367101382 | 0.585620926 | 0.585620926 | +0.000000000 | 0.000% |
| sampled_valid_cells_s123460 | Teacher normalization over valid sampled cells | Teacher + student | 0.366789191 | 0.585469782 | 0.585469782 | -0.000151144 | -0.661% |
| historical_padding_inclusive_s123460 | Teacher normalization including sampled padding | Teacher + student | 0.366713113 | 0.585483063 | 0.585483063 | -0.000137863 | -0.603% |
| response_complement146_s123460 | Cell response64 →210; same first64 coordinates | Teacher + student | 0.367111318 | 0.589303211 | 0.589303211 | +0.003682285 | 16.104% |
| frozen_cell_control20_s123460 | Append frozen cell control20 to response64 bags | Teacher + student | 0.367242838 | 0.585773899 | 0.585773899 | +0.000152973 | 0.669% |
| conditioning_route16_s123460 | Append FIT observed response routes16 to teacher query | Teacher + student | 0.366655540 | 0.586355809 | 0.586355809 | +0.000734883 | 3.214% |
| conditioning_control20_s123460 | Append frozen predicted control20 to teacher query | Teacher + student | 0.367527640 | 0.585364446 | 0.585364446 | -0.000256480 | -1.122% |
| conditioning_route16_control20_s123460 | Append routes16 and frozen control20 to query | Teacher + student | 0.366876117 | 0.586143404 | 0.586143404 | +0.000522478 | 2.285% |
| conditioning_response64_s123460 | Append continuous FIT observed response64 to query | Teacher + student | 0.367385357 | 0.586037636 | 0.586037636 | +0.000416710 | 1.822% |
| response_complement146_s123461 | Cell response64 →210; same first64 coordinates | Student; exact teacher reused | 0.366489565 | 0.589665900 | 0.589665900 | +0.001594325 | 7.810% |
| response_complement146_s123462 | Cell response64 →210; same first64 coordinates | Student; exact teacher reused | 0.366447653 | 0.587948285 | 0.587948285 | -0.000317572 | -1.571% |
| conditioning_control20_s123461 | Append frozen predicted control20 to teacher query | Student; exact teacher reused | 0.365962299 | 0.588085755 | 0.588085755 | +0.000014180 | 0.069% |
| conditioning_control20_s123462 | Append frozen predicted control20 to teacher query | Student; exact teacher reused | 0.365935594 | 0.588332552 | 0.588332552 | +0.000066695 | 0.330% |

## What the interventions establish

The response210 intervention recovers **16.10%** of the canonical remaining gap from0.585620926 to0.608486435. The remaining canonical gap is **0.019183224**. This measures the effect of making the omitted146 response coordinates available to the teacher under the current training recipe. It does not establish that the remaining historical differences are irrelevant.

The existing64 coordinates were retained byte-for-byte. The other146 coordinates were projected from restored raw FIT cells into the orthogonal complement of the same FIT response210 basis, using the frozen matching/control anchors. Maximum projected mean consistency error was8.717179298400879e-07. Existing teacher weights were copied and added input columns started at zero. Teacher10, student16, objectives, coefficient donors, student descriptor, Family64 similarity, inference scorer, decoder and shift were held fixed.

Normalization-only alternatives both lost TUNE and were stopped. Route16 conditioning, alone or combined with frozen control20, also lost TUNE and was stopped. The conditioning screen selected the control20-query arm on canonical TUNE and confirmed that single configuration on two more student seeds. These probes reuse existing control predictions; they do not rebuild the control system.

The historical core83+response40 conditioning contract is not exactly reproduced by these probes. In particular, the old control-coefficient SVD tail and rotated soft/spectral response40 mapping remain separate untested contract pieces. No arbitrary40-D PCA is labeled as the historical response40.

The [cross-fitted calibration screen](CROSSFIT_RESULTS.md) was completed separately. Its selected lower-shrink readout improved mean TUNE by0.000587178 but lowered mean HOLD by0.000147938. It is not added to the response210 candidate without an interaction experiment.

## Diagnostics

FIT identity diagnostics below refer to the student query, not the unchanged Family64 descriptor. Donor/logit summaries use HOLD predictions. Privileged teacher alignment on TUNE is not applicable: the experiment did not construct teacher embeddings from TUNE response cells.

| Arm | FIT coefficient r | TUNE coefficient r | FIT teacher cosine | FIT query stable rank | FIT mean pair cosine | Query-only HOLD PD |
|---|---:|---:|---:|---:|---:|---:|
| sampled_valid_cells_s123460 | 0.705704 | 0.618493 | 0.847458 | 6.360612 | 0.113336 | 0.551787329 |
| historical_padding_inclusive_s123460 | 0.705883 | 0.618250 | 0.846441 | 6.319204 | 0.110243 | 0.551587910 |
| response_complement146_s123460 | 0.706787 | 0.618462 | 0.818329 | 7.073915 | 0.056533 | 0.548208321 |
| frozen_cell_control20_s123460 | 0.704640 | 0.619077 | 0.845225 | 6.334047 | 0.110572 | 0.551988687 |
| conditioning_route16_s123460 | 0.701687 | 0.617990 | 0.841490 | 6.676377 | 0.134504 | 0.546527922 |
| conditioning_control20_s123460 | 0.704552 | 0.619570 | 0.844879 | 6.339397 | 0.106444 | 0.551625068 |
| conditioning_route16_control20_s123460 | 0.701766 | 0.618252 | 0.842319 | 6.651754 | 0.135335 | 0.545874961 |
| conditioning_response64_s123460 | 0.704909 | 0.619235 | 0.843679 | 6.487984 | 0.109243 | 0.551931344 |
| response_complement146_s123461 | 0.706678 | 0.618671 | 0.817010 | 6.993296 | 0.059361 | 0.547933127 |
| response_complement146_s123462 | 0.707310 | 0.617475 | 0.818095 | 6.971321 | 0.058171 | 0.545575856 |
| conditioning_control20_s123461 | 0.704022 | 0.617930 | 0.842831 | 6.309461 | 0.107668 | 0.552388269 |
| conditioning_control20_s123462 | 0.705187 | 0.617276 | 0.845233 | 6.276617 | 0.103365 | 0.553102634 |

| Arm | Effective donors (entropy) | Entropy | Top1 mass | Top10 mass | Family logits mean / SD | Response logits mean / SD |
|---|---:|---:|---:|---:|---|---|
| sampled_valid_cells_s123460 | 227.006 | 4.783671 | 0.090524 | 0.415902 | 0.014954 / 0.677611 | 0.283731 / 1.077582 |
| historical_padding_inclusive_s123460 | 226.398 | 4.779994 | 0.090930 | 0.416793 | 0.014954 / 0.677611 | 0.272356 / 1.077160 |
| response_complement146_s123460 | 231.730 | 4.802214 | 0.095187 | 0.423143 | 0.014954 / 0.677611 | 0.151447 / 0.967161 |
| frozen_cell_control20_s123460 | 226.693 | 4.781663 | 0.090633 | 0.416385 | 0.014954 / 0.677611 | 0.279974 / 1.076215 |
| conditioning_route16_s123460 | 238.073 | 4.837707 | 0.090199 | 0.411321 | 0.014954 / 0.677611 | 0.424291 / 1.029926 |
| conditioning_control20_s123460 | 223.923 | 4.770763 | 0.091463 | 0.418537 | 0.014954 / 0.677611 | 0.266916 / 1.064318 |
| conditioning_route16_control20_s123460 | 237.895 | 4.838825 | 0.090378 | 0.411278 | 0.014954 / 0.677611 | 0.435917 / 1.027054 |
| conditioning_response64_s123460 | 227.147 | 4.786095 | 0.090971 | 0.416277 | 0.014954 / 0.677611 | 0.278420 / 1.066007 |
| response_complement146_s123461 | 229.333 | 4.789571 | 0.095899 | 0.424911 | 0.014954 / 0.677611 | 0.143274 / 0.972922 |
| response_complement146_s123462 | 236.705 | 4.814319 | 0.094732 | 0.421470 | 0.014954 / 0.677611 | 0.151936 / 0.963337 |
| conditioning_control20_s123461 | 219.817 | 4.750684 | 0.092553 | 0.422047 | 0.014954 / 0.677611 | 0.264289 / 1.072122 |
| conditioning_control20_s123462 | 226.399 | 4.770258 | 0.092656 | 0.419482 | 0.014954 / 0.677611 | 0.271985 / 1.061556 |

All FIT/TUNE loss terms and epoch histories, as well as FIT/TUNE donor summaries, are retained in the raw per-run JSON linked below. Calibration does not change the upstream identity diagnostics.

## Original-truth accounting, kept separate

This is the originally requested nominal formula against0.574751 and0.6025499489, using the original evaluation truth. It must not be combined with the adopted-population table above.

| Canonical arm | Original-truth HOLD | Delta vs0.574751 | Nominal recovered fraction |
|---|---:|---:|---:|
| sampled_valid_cells_s123460 | 0.573125681 | -0.001625319 | -5.847% |
| historical_padding_inclusive_s123460 | 0.573157302 | -0.001593698 | -5.733% |
| response_complement146_s123460 | 0.576963432 | +0.002212432 | 7.959% |
| frozen_cell_control20_s123460 | 0.573381856 | -0.001369144 | -4.925% |
| conditioning_route16_s123460 | 0.573918648 | -0.000832352 | -2.994% |
| conditioning_control20_s123460 | 0.572972073 | -0.001778927 | -6.399% |
| conditioning_route16_control20_s123460 | 0.573698339 | -0.001052661 | -3.787% |
| conditioning_response64_s123460 | 0.573672088 | -0.001078912 | -3.881% |

## Provenance and fitting contract

Every fitted arm uses FIT only. TUNE is used for evaluation/selection, not fitting. FIT+TUNE refit=no. HOLD responses are not used for fitting, and all new-arm HOLD predictions are hashed before their scores are opened. The canonical promotion exception to the minimum-effect screen is explicitly recorded above; original screen decisions are not rewritten.

| Actions run | Source commit | Viper revision | Verified files | Result records |
|---|---|---|---:|---|
| [36337723199](https://github.com/pvd232/rico-rebuild/actions/runs/36337723199) | `062723c57e09e61990ee6491eb4b731bad202d60` | `db22f0de3addd31a868c67584f3b5a2dae1d9cc4d8b7501e3efafc0fbed89a4b` | 29 | [JSON](../../../archive/reports/direct_mil_gap/crossfit/36337723199/results.json) |
| [36338248321](https://github.com/pvd232/rico-rebuild/actions/runs/36338248321) | `48b97825293f775292d9f2d9e2b455b10d2422d0` | `167c746767db2fb5f1e50fe6bef03d16482238687d622301f3e38771aa141238` | 27 | [JSON](../../../archive/reports/direct_mil_gap/crossfit/36338248321/results.json) |
| [36338641213](https://github.com/pvd232/rico-rebuild/actions/runs/36338641213) | `ccc869acb4c6662e675c7ffa4fd527d96f42ca60` | `0c525d5c70501bb0adc858940d193ff9a43f0cec792934ec7363a3444f96779f` | 48 | [JSON](../../../archive/reports/direct_mil_gap/crossfit/36338641213/results.json) |
| [36339349819](https://github.com/pvd232/rico-rebuild/actions/runs/36339349819) | `05dc95810dc07f145033e004809d978b140a25bc` | `e339fccea12f86e4185dc9e98fdd070295b1beaa8360a71a3ed261f20902d572` | 16 | [JSON](../../../archive/reports/direct_mil_gap/crossfit/36339349819/results.json) |
| [36339349869](https://github.com/pvd232/rico-rebuild/actions/runs/36339349869) | `05dc95810dc07f145033e004809d978b140a25bc` | `cb72afdde3521bd49a6aa5d3c2fdb6b310d9fad7ff267081f039450ffda4a93c` | 17 | [JSON](../../../archive/reports/direct_mil_gap/crossfit/36339349869/results.json) |

Each JSON row records input artifact hashes, teacher checkpoint/key hashes, student checkpoint hash, HOLD prediction hash, fixed epoch and exact component changes. Every completed student and teacher passed fresh-process replay with maximum absolute error0.0. The original cell-information results inherited an incorrect `cell_normalization` metadata prefix; the derived accounting corrects that label to `cell_information` and retains the original label alongside it. No predictions or raw results were changed.

The first response210 confirmation attempt (36339221788) failed before training because the variant metadata was a list where initialization expected a mapping. The wrapper was corrected; this failed run produced no numerical arm.
