# Direct-MIL gap decomposition — measured results

Status: investigation in progress. All model execution uses GitHub Actions on mantra-rico-l4-regular-2. Selection is TUNE-only.

Frozen CURRENT is 0.574751385138619 at seed 123460, aligned_legacy epoch 16. The immutable source commit is 95187fabb09db342ab848f5c9c77c2a9c8eb4f2a.

Baseline replay run 36266353390 recovered all three checkpoints with maximum absolute array error 0.0. Canonical checkpoint SHA256: 3a64a2580ed159a0297767a509cf985fa16bfc54c81d4feeda42cbf8e2afb8e1. Epoch selection remains the original TUNE selection.

## Two necessary corrections to the proposed decomposition

1. The archived final predictions reproduce 0.6025499488874759 on historical HOLD truth but 0.596684811734316 on current HOLD truth. The perturbation and gene axes are verified, including explicit Ensembl-to-symbol matching against immutable atlas var metadata. The response matrices differ. At fixed historical predictions, the scoring-surface change contributes 0.0058651371531599 (21.1% of the nominal gap); this is an evaluation difference, not a model gain. CURRENT scores 0.5786988771610662 on historical truth.
2. The exact selected student descriptor archive (SHA256 1240821cbc704a898127c7fc305719c68a898cadf7bc006fd50a9cafb32793e5) is 144+32, despite its family64_raw_interaction name. The 144-D block uses alphagenome97_raw, esmc_prior770_raw, rna_biology, joung_ppr_src, interaction. Its builder records a 32-D raw-interaction append. The seven-block 64+112 recipe is a distinct builder contract; it must not be presented as those selected bytes.

Historical lineage includes FIT+TUNE completion and an archived gene-shift FIT+TUNE refit. Archived interventions are diagnostics until their entire upstream contract is certified. New FIT-only refits do not retroactively certify their archived upstream inputs.

## Main A/B table

Recovered gap is R=(arm−CURRENT)/(0.6025499488874759−CURRENT). Full-precision CURRENT is used. For single-factor arms this is the recovered fraction relative to CURRENT, not an additive cumulative attribution. Step02=Step03 for the current identity readout. A dagger marks an archival diagnostic. Every duration checkpoint is shown; * identifies the TUNE-selected checkpoint.

| Arm | Changed from current | Retrained? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Δ HOLD vs CURRENT | Cumulative recovered gap |
|---|---|---|---:|---:|---:|---:|---:|
| CURRENT | none | No | 0.347988726 | 0.574751385 | 0.574751385 | +0.000000000 | 0.00% |
| scorer_temperature | inference.temperature | No | 0.341631135 | 0.563576051 | 0.563576051 | -0.011175334 | -40.20% |
| scorer_family_weight | inference.family_weight | No | 0.334517704 | 0.549696422 | 0.549696422 | -0.025054964 | -90.13% |
| scorer_all_donors | inference.support (no-op: both use all 1427 FIT donors) | No | 0.347988726 | 0.574751385 | 0.574751385 | +0.000000000 | 0.00% |
| scorer_historical | inference.scorer | No | 0.332291418 | 0.547106402 | 0.547106402 | -0.027644983 | -99.45% |
| memory_whiten | memory.ridge_whiten | No | 0.339333505 | 0.568727183 | 0.568727183 | -0.006024202 | -21.67% |
| memory_whiten_smooth | memory.ridge_whiten_teacher_smooth | No | 0.339252785 | 0.568099160 | 0.568099160 | -0.006652225 | -23.93% |
| duration@8 | training.duration | Yes | 0.347743057 | 0.572316566 | 0.572316566 | -0.002434819 | -8.76% |
| duration@16 * | training.duration | Yes | 0.347988726 | 0.574751385 | 0.574751385 | +0.000000000 | 0.00% |
| duration@32 | training.duration | Yes | 0.347002225 | 0.574933080 | 0.574933080 | +0.000181695 | 0.65% |
| duration@48 | training.duration | Yes | 0.346376768 | 0.573864675 | 0.573864675 | -0.000886710 | -3.19% |
| duration@64 | training.duration | Yes | 0.344820035 | 0.572851342 | 0.572851342 | -0.001900043 | -6.84% |
| duration@80 | training.duration | Yes | 0.344558669 | 0.573446795 | 0.573446795 | -0.001304590 | -4.69% |
| duration@96 | training.duration | Yes | 0.345208549 | 0.572996823 | 0.572996823 | -0.001754563 | -6.31% |
| train_temperature@16 * | training.temperature | Yes | 0.348032245 | 0.574558622 | 0.574558622 | -0.000192763 | -0.69% |
| train_family_weight@16 * | training.family_weight | Yes | 0.347979985 | 0.574858445 | 0.574858445 | +0.000107060 | 0.39% |
| train_historical_scorer@16 * | training.scorer | Yes | 0.348626239 | 0.575200882 | 0.575200882 | +0.000449497 | 1.62% |
| loss_identity_MSE@16 * | loss.identity_cosine_to_MSE | Yes | 0.343943430 | 0.570960575 | 0.570960575 | -0.003790810 | -13.64% |
| loss_correlation_zero@16 * | loss.coefficient_correlation_weight | Yes | 0.348004828 | 0.574891047 | 0.574891047 | +0.000139662 | 0.50% |
| descriptor_archived@16 † * | student.descriptor | Yes | 0.358641974 | 0.583248681 | 0.583248681 | +0.008497296 | 30.57% |
| family144_student@16 † * | student.family_block_64_to_144 | Yes | 0.353639840 | 0.580598042 | 0.580598042 | +0.005846657 | 21.03% |
| interaction32_student@16 † * | student.interaction_block_112_to_32 | Yes | 0.343297377 | 0.568539723 | 0.568539723 | -0.006211662 | -22.35% |
| family144_similarity@16 † * | similarity.family | No | 0.343623174 | 0.573834875 | 0.573834875 | -0.000916511 | -3.30% |
| family144_both@16 † * | student.family_block_64_to_144, similarity.family | Yes | 0.348360227 | 0.574856260 | 0.574856260 | +0.000104875 | 0.38% |
| initial_archived@16 † * | student.initial_state | Yes | 0.347988726 | 0.574751385 | 0.574751385 | +0.000000000 | 0.00% |
| train_memory_whiten_smooth@16 * | training.value_memory | Yes | 0.347973013 | 0.574983600 | 0.574983600 | +0.000232215 | 0.84% |
| teacher_archived@16 † * | teacher.keys | Yes | 0.336905267 | 0.554538358 | 0.554538358 | -0.020213027 | -72.71% |
| response_basis_archived@16 † * | coefficient_targets_and_decoder | Yes | 0.342938908 | 0.572171336 | 0.572171336 | -0.002580049 | -9.28% |
| descriptor_exact@16 † * | student.descriptor_exact_bytes | Yes | 0.358641976 | 0.583248684 | 0.583248684 | +0.008497298 | 30.57% |
| descriptor_FIT_only_completion@16 † * | student.descriptor_FIT_only_historical_family_completion | Yes | 0.354128109 | 0.580328230 | 0.580328230 | +0.005576845 | 20.06% |
| family_similarity_exact@16 † * | similarity.historical_family | No | 0.343623174 | 0.573834875 | 0.573834875 | -0.000916510 | -3.30% |
| current_current | current, current | No | 0.347988726 | 0.574751385 | 0.574751385 | +0.000000000 | 0.00% |
| historical_step02_current_readout † | historical_step02, current | No | 0.346592052 | 0.583753956 | 0.583753956 | +0.009002571 | 32.39% |
| current_historical_readout † | current, historical_246 | Readout only | 0.361829721 | 0.574751385 | 0.579035198 | +0.004283813 | 15.41% |
| historical_step02_historical_readout † | historical_step02, historical_246 | Readout only | 0.365554027 | 0.583753956 | 0.596655094 | +0.021903709 | 78.79% |
| current_FIT_only_readout | current, legal_coeff_ctrl | Readout only | 0.346224335 | 0.574751385 | 0.567825971 | -0.006925414 | -24.91% |
| control_archived_shift † | control.gene_shift_path | No | 0.391635459 | 0.576359697 | 0.576359697 | +0.001608312 | 5.79% |
| control_archived_predicted_FIT_ridge † | control.gene_shift_path | No | 0.359208662 | 0.580714376 | 0.580714376 | +0.005962991 | 21.45% |
| control19_rebuilt_FIT † | control.gene_shift_path | No | 0.348554328 | 0.575035419 | 0.575035419 | +0.000284033 | 1.02% |
| historical_shift_targets_current_controls † | control.gene_shift_path | No | 0.348202938 | 0.573871223 | 0.573871223 | -0.000880162 | -3.17% |

## Current conclusions and limits

At matched current settings, historical temperature, family weight, full scorer, and inference memory transforms all reduce TUNE and HOLD. All-donor support is already identical (1427 FIT donors), so that arm is a no-op.

The 8/16/32/48/64/80/96 checkpoint curve selects epoch 16 on TUNE. Epoch 96 scores 0.572996823 HOLD. Exact recovered historical initialization gives the same result as the clean current constructor; it explains zero in this matched test.

The exact archived student descriptor alone gives 0.583248684 HOLD (+0.008497298; 30.6% nominal recovery). Its archived FIT-only completion counterpart gives 0.580328230 (+0.005576845; 20.1%), pending full upstream certification. Historical teacher keys alone give 0.554538358. These effects must not be added without interactions.

The mandatory readout 2×2 holds the current shift fixed and fits the historical 246-feature calibration method on common current FIT global-control truth. For current coefficients its historical route is obtained by fixed decoder projection into the archived coefficient basis. It is an explicitly adapted historical diagnostic, not an assertion of native historical prediction parity. Native archival output parity is checked separately.

Historical calibration adds 0.004283813 on current Step02 and 0.012901138 on archived Step02. The difference-in-differences is +0.008617325. The legal current coefficient/control calibration counterpart loses both TUNE and HOLD.

## Provenance and diagnostics

[ALL_ARMS.json](ALL_ARMS.json) retains per-arm source commit, training/evaluation run, checkpoint and prediction hashes, TUNE selection, split-legality fields, coefficient correlations, alignment, both learned-query and fixed-family collapse statistics, query-only HOLD, and retrieval entropy/concentration/logit contributions. Source reports and receipts below retain complete arrays' cloud references. Missing diagnostics are labeled, never inferred.

The baseline stable rank 20.415960 and mean pair cosine 0.017576 are for fixed Family64 identity_z. The learned 128-D student query has stable rank 6.941823 and mean pair cosine 0.167390. Canonical query-only HOLD is 0.535505839; 0.534435317 is the three-seed mean.

| Panel | Actions run | ViperCloud revision | Verified cloud files |
|---|---|---|---|
| frozen | [36266603213](https://github.com/pvd232/rico-rebuild/actions/runs/36266603213) | f78458388b32adbad57a4d18ae78365dc04177f19f7499cc47912a75fd2b7a14 | 47 |
| learning | [36269764415](https://github.com/pvd232/rico-rebuild/actions/runs/36269764415) | 49a214e029b001fb4708cd5005ad12c2b9c1e9a3bda9110e1b44ad01e137e922 | 120 |
| extra | [36270247762](https://github.com/pvd232/rico-rebuild/actions/runs/36270247762) | 213639d398fc9277afd9885c54047f41d2b6e75ecf383eb7cb869c67b1d41a4e | 30 |
| readout | [36269044191](https://github.com/pvd232/rico-rebuild/actions/runs/36269044191) | f00e8f3aaf7c590c6aadf83d42443f9dc3e31a1210df6f66dd1ca2e3e34cce17 | 32 |
| control | [36269715678](https://github.com/pvd232/rico-rebuild/actions/runs/36269715678) | 9935fc0f240b62ddeba13ba8006febde1d1c8953898e5cf09499e4e2ae1cc5dc | 23 |
