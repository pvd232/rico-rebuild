# Direct-MIL gap decomposition — measured results

> Projection-release follow-up: [all eight plain-cosine and matched fixed/unfrozen/nonlinear results](PROJECTION_PROBE_RESULTS.md). At16 epochs HOLD is **0.568013 / 0.554942 / 0.539274**. Fixed/unfrozen start identically; all replays pass at0.0. No promotion.

> Learned-fusion closeout: [all 18 new arms, actual joint encoder fine-tuning, the corrected learned similarity head and exact replay](FUSION_CLOSEOUT_RESULTS.md). No promotion: strongest eligible TUNE arm HOLD **0.580412382**, versus exactly replayed fusion **0.588050241** and previous frozen **0.590255683**. The old fusion result still depended on separate Family64 similarity.

> Shared-identity migration: [all 16 new arms, verified source ownership, actual TxPert operator checks and consumer decomposition](IDENTITY_MIGRATION_RESULTS.md). No promotion: final aligned clean HOLD **0.564601836** versus frozen **0.590255683**. The main measured regression is biological donor similarity; teacher-only HOLD is **0.590482631**.

> Prior-source audit and deduplication: [all 15 new trained results, source accounting and PPI-only confirmation](PRIOR_DEDUP_RESULTS.md). Selected canonical HOLD **0.590255683**; paired mean HOLD **0.590032063**. Broader cleanup and graph replacements lost TUNE; controls remain fixed.

> Teacher restoration completed: [full contract screen and confirmed raw210 follow-up](TEACHER_RESTORATION_RESULTS.md). Canonical HOLD **0.589169143**; mean HOLD **0.589480016**. Prior checkpoints remain pinned.

> September27 teacher-input continuation: [all probes, seed confirmations and promoted response210 candidate](TEACHER_PROBE_RESULTS.md). Canonical HOLD **0.589303211**; three-seed mean HOLD **0.588972465**.

> September27 final continuation: [modern-source historical descriptor, teacher interaction, checkpoint/readout tests and selected strict candidate](MODERN_DESCRIPTOR_RESULTS.md). Full120-row table and source-to-prediction provenance are included.

> September27 continuation: [resolved rebuilt-teacher regression](TEACHER_RESOLUTION_RESULTS.md), including all teacher-input interactions, paired teacher seeds and coordinate-frame diagnostics. Scores in that continuation use the adopted treated/control evaluation population.


For the original panel below, model fitting, prediction, scoring and replay ran through GitHub Actions on **mantra-rico-l4-regular-2, NVIDIA L4**. That original panel used TUNE-only selection. Later continuations document their runners and selection records separately. No experiment ran on the local terminal.

Frozen CURRENT is **0.574751385138619 HOLD**, seed 123460, aligned_legacy epoch 16. Original source commit: **95187fabb09db342ab848f5c9c77c2a9c8eb4f2a**. Checkpoint SHA256: **3a64a2580ed159a0297767a509cf985fa16bfc54c81d4feeda42cbf8e2afb8e1**. All three original checkpoints replayed with maximum absolute array error **0.0**. The original freeze is unchanged.

**Current-input follow-up:** the new FIT-only control/calibration/route16 panel uses the user-authorized historical-treated/current-controls population. The adopted configuration retains the existing cluster control-state predictor and retunes only the gene-shift ridge to alpha 10000: TUNE 0.363116925, HOLD 0.585196817, versus HOLD 0.584113958 for the same-population frozen baseline. The unrestricted panel originally selected direct ridge by TUNE; the subsequent user constraint governs adoption, and that original selection record is preserved. Calibration and routes lose. See [all seven results](CURRENT_READOUT_RESULTS.md); these numbers are kept separate from the original-truth decomposition below.

**Response-population follow-up:** retaining the cluster predictor and retuned shift, rebuilding only the FIT response basis and donor values raises canonical HOLD to **0.587778635**; three-seed mean HOLD is **0.587511881**, a paired gain of **+0.002492376**. Mean TUNE selects the original student checkpoint over retraining. Family64, PPI112, teacher keys and ctrl19 remain fixed. See [the seven-arm decomposition and three-seed confirmation](RESPONSE_POPULATION_RESULTS.md).

## Main findings

**The nominal 0.027799 gap is not a comparison on identical response truth.** Perturbation membership and gene order were verified, including Ensembl-to-symbol matching against immutable atlas metadata. The truth matrices differ, with maximum absolute difference 0.559812307. At fixed historical predictions, changing the evaluation truth contributes **0.005865137**, or **21.1%** of the nominal gap. This is an evaluation difference, not a model gain, and its magnitude depends on the predictions. The [raw-cell audit](HOLD_TRUTH_AUDIT.md) now establishes the cause: extra current QC removes 1,535 HOLD cells and 115 controls. Both truth matrices reconstruct with **0.0 error**, and applying the current cell selection to historical expression reproduces current truth within **4.77e-7**. At fixed historical predictions, restoring historical treated cells contributes **+0.011801623**, followed by **−0.005936486** from restoring historical controls; the net is **+0.005865137**. The exact frozen QC producer and every selected barcode were verified.

| Frozen predictions | Current HOLD truth | Historical HOLD truth |
|---|---:|---:|
| CURRENT | 0.574751385 | 0.578698877 |
| Historical Step02, native shift | 0.586474242 | 0.592488342 |
| Historical Step03 | 0.596684812 | 0.602549949 |

**The exact selected historical descriptor is 144+32, despite its family64_raw_interaction name.** Its SHA256 is **1240821cbc704a898127c7fc305719c68a898cadf7bc006fd50a9cafb32793e5**. The family block uses alphagenome97_raw, esmc_prior770_raw, rna_biology, joung_ppr_src and interaction; grouped ridge is 20000 with penalties 0.5/0.75/0.5/0.75/0.25. The append is 32-D raw-interaction PCA. The saved descriptor and selected checkpoint reproduce the archived student queries with **0.0 error**. This contradicts the proposed seven-block 64+112 identity for the selected endpoint; that older recipe was tested separately.

The exact descriptor alone gives **0.583248684 HOLD**, **+0.008497298**, or **30.6%** nominal recovery. Its archived FIT-only completion counterpart gives **0.580328230**, **+0.005576845**. Removing completion's TUNE response supervision costs **0.002920454** in this matched comparison. Neither descriptor arm is certified strict: the archived response basis itself fits FIT+TUNE cell residuals. This comparison does not separately quantify the basis leakage.

The seven-block grouped-ridge method was rebuilt on pinned current biological sources and current FIT coefficient targets, using the specified regulatory construction and separate physical-PPI PCA paths:

| Strict method substitution | HOLD PD |
|---|---:|
| Full 64+112 descriptor | 0.567575771 |
| Family64 inside student only | 0.570344847 |
| Interaction PCA112 only | 0.571422516 |
| Family64 similarity only | 0.572176718 |
| Family64 student and similarity | 0.565623166 |

All lose TUNE. These are declared method ports on current source bytes, not exact old source arrays. The full archived descriptor keeps width 176. Its family-only and interaction-only decomposition arms necessarily use widths 256 and 96, with initialization-preserving column mapping; this dimensional change is an explicit limitation.

**Historical teacher, memory and scorer are not independently better.** Archived teacher keys alone give **0.554538358 HOLD**. The historical teacher architecture/objective port on current strict FIT bags gives **0.553042088**, retaining current conditioning inputs; it does not reconstruct the old 123-D conditioning or old cell representation exactly. Historical inference temperature, family weight and memory transforms all reduce TUNE and HOLD on CURRENT. Both systems already use all 1427 FIT donors.

Current loss is coefficient MSE + 0.2 coefficient-correlation loss + cosine identity loss. Recovered historical metadata specifies coefficient MSE + normalized-vector identity MSE, with coefficient-correlation weight **0.0**, training temperature **0.06** and training family weight **0**. Historical inference uses **0.10/12**. In 128 dimensions, normalized-vector identity MSE equals cosine loss divided by 64. Every trained arm logs the loss terms independently.

Duration alone selects epoch **16** on TUNE. Epoch 96 gives **0.572996823 HOLD**. The archived initial state reproduces the clean current constructor's matched result exactly. Historical batch-seed offsets and unused ranking-loss RNG draws were separately measured. They are diagnostic effects; no constructor bug enters the strict candidate.

**Historical Step03 has a substantial upstream interaction.** The mandatory 2×2 below holds current control shift and current FIT global-response fitting truth fixed. Current coefficients are projected through fixed decoders for the archived route representation; this is an adapted historical diagnostic. Native numerical replay is verified separately.

| Step02 | Current readout HOLD | Historical readout HOLD | Calibration gain |
|---|---:|---:|---:|
| CURRENT | 0.574751385 | 0.579035198 | +0.004283813 |
| Archived Step02, current shift | 0.583753956 | 0.596655094 | +0.012901138 |

Difference-in-differences is **+0.008617325**. On native historical truth, Step03 contributes **+0.010061607**, **36.2%** of the nominal gap. On current truth with the native historical shift it contributes **+0.010210569**. These conditional contributions cannot be added to the descriptor or evaluation fractions as independent main effects. The strict current coefficient/control calibration counterpart loses TUNE and reaches **0.567825971 HOLD**.

The archival coefficient *training target* is also distinct from inference donor values. Recovering its exact FIT/TUNE artifact raises the fixed-96 restoration from **0.582529549 to 0.583678850**. Further floating-point memory-order diagnostics remain in the full table; close HOLD values do not establish parameter or byte parity. The cumulative path explicitly includes the remaining archived-selected-state bridge rather than calling that residual explained.

## Numerical closure and remaining residual

The standalone runtime worker reproduces every parameter of the current-runtime 96-epoch restoration with error **0.0**. NumPy 1.26.4 produces identical transformed memory and identical checkpoint scores: its measured effect is **zero**. With memory fixed, PyTorch 2.10/CUDA 12.9 raises the fixed-96 Step02 score from **0.582578430 to 0.583428248**, a conditional gain of **+0.000849818**.

The remaining bridge to exact archived Step02 under the same current readout is **+0.000325708**, or **1.17%** of the nominal gap. The original transformed-memory fingerprint remains unmatched, and selected student tensors are not identical. This residual is explicitly unresolved. It is not assigned to biology, teacher quality, initialization or calibration. The final calibrated reconstruction before loading the archived state is also reported; the exact native endpoint comes from the separately verified archived state.

## Legality and interpretation

Archived response-basis fitting uses FIT+TUNE observations. Archived completion uses FIT+TUNE response supervision. The native gene-shift path includes a FIT+TUNE refit and different TUNE/HOLD deployment routes. Archived selected-student metadata also records HOLD coefficient monitoring during training, although its checkpoint-selection metric was TUNE coefficient correlation.

Every new arm freezes its checkpoint/configuration and prediction hashes before its new HOLD evaluation. The required immutable baseline replay is a separate prior gate. New FIT/readout refits do not certify their archived upstream inputs. Historical diagnostics are excluded from strict candidate selection.

The strict TUNE-selected candidate changes only the training scorer, retaining current inference, loss, descriptors, teacher, memory, decoder and control shift. Canonical HOLD is **0.575200882**; three-seed mean is **0.574780247**, just **+0.000079246** over CURRENT. This is a small, seed-sensitive change, not a legal recovery of the historical 0.60 result. It is pinned separately in [frozen_direct_mil_gap_candidate_2026-09-26.json](../../../archive/configs/frozen_direct_mil_gap_candidate_2026-09-26.json).

The crossed seed/perturbation bootstrap interval for the strict candidate mean gain is **[-0.000654686,+0.000795892]**, including zero. These are descriptive intervals for three seeds and a fixed teacher/split, without selection uncertainty.

The measured component effects, interactions, all HOLD scores, complete conditional waterfall and provenance follow. A remaining numerical-state residual is retained explicitly; the experiment does not establish that every part of the historical advantage survives the strict current contract.



## Main A/B table

R=(arm−0.574751385138619)/(0.6025499488874759−0.574751385138619). Single-factor recovery is relative to CURRENT, not additive attribution. † denotes historical diagnostics; * marks each arm's TUNE-selected checkpoint. All completed checkpoints are shown. C19 changes evaluation truth. For current identity readout, Step02=Step03.

| Arm | Changed from current | Retrained? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Δ HOLD vs 0.574751 | Cumulative recovered gap |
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
| seven_block_full@16 * | student.64_plus_112_descriptor_method | Yes | 0.345018449 | 0.567575771 | 0.567575771 | -0.007175614 | -25.81% |
| seven_block_family@16 * | student.Family64_method | Yes | 0.344029322 | 0.570344847 | 0.570344847 | -0.004406539 | -15.85% |
| seven_block_interaction@16 * | student.raw_interaction_PCA112_method | Yes | 0.347886878 | 0.571422516 | 0.571422516 | -0.003328869 | -11.97% |
| seven_block_similarity@16 * | similarity.Family64_method | No | 0.343845595 | 0.572176718 | 0.572176718 | -0.002574667 | -9.26% |
| seven_block_both@16 * | student_and_similarity.Family64_method | Yes | 0.338414063 | 0.565623166 | 0.565623166 | -0.009128219 | -32.84% |
| teacher_FIT_rebuilt@16 * | teacher.generation_method_current_FIT_inputs | Yes | 0.334648706 | 0.553042088 | 0.553042088 | -0.021709297 | -78.10% |
| I_descriptor_teacher@16 † * | student.descriptor, teacher.keys | Yes | 0.340010371 | 0.558393944 | 0.558393944 | -0.016357441 | -58.84% |
| I_teacher_memory@16 † * | teacher.keys, inference.value_memory | No | 0.317922560 | 0.529306459 | 0.529306459 | -0.045444926 | -163.48% |
| I_descriptor_scorer@16 † * | student.descriptor, inference.scorer | No | 0.342310230 | 0.554631302 | 0.554631302 | -0.020120083 | -72.38% |
| I_descriptor_teacher_memory@16 † * | student.descriptor, teacher.keys, inference.value_memory | No | 0.320423003 | 0.531855795 | 0.531855795 | -0.042895590 | -154.31% |
| I_loss_terms@16 * | loss.identity_MSE, loss.correlation_zero | Yes | 0.348290502 | 0.571620781 | 0.571620781 | -0.003130604 | -11.26% |
| I_historical_training_loss@16 * | training.scorer, loss.identity_MSE, loss.correlation_zero | Yes | 0.346187759 | 0.571604724 | 0.571604724 | -0.003146662 | -11.32% |
| I_strict_positive_training@16 * | training.scorer, loss.correlation_zero | Yes | 0.347982787 | 0.575096835 | 0.575096835 | +0.000345450 | 1.24% |
| C01_descriptor@16 † * | student.descriptor | No | 0.358641976 | 0.583248684 | 0.583248684 | +0.008497298 | 30.57% |
| C02_training_scorer@16 † * | student.descriptor, training.scorer | Yes | 0.358814742 | 0.583418580 | 0.583418580 | +0.008667195 | 31.18% |
| C03_corr_weight@16 † * | student.descriptor, training.scorer, loss.correlation_zero | Yes | 0.358719465 | 0.583519264 | 0.583519264 | +0.008767879 | 31.54% |
| C04_identity_MSE@16 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE | Yes | 0.356697424 | 0.577503903 | 0.577503903 | +0.002752518 | 9.90% |
| C05_teacher@16 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys | Yes | 0.344203387 | 0.563841887 | 0.563841887 | -0.010909498 | -39.24% |
| C06_response_basis@16 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder | Yes | 0.337531246 | 0.561600787 | 0.561600787 | -0.013150598 | -47.31% |
| C07_training_memory@16 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory | Yes | 0.337568367 | 0.560404929 | 0.560404929 | -0.014346456 | -51.61% |
| C08_inference_memory@16 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory | No | 0.329312843 | 0.550409807 | 0.550409807 | -0.024341578 | -87.56% |
| C09_inference_scorer@16 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer | No | 0.345516544 | 0.568861085 | 0.568861085 | -0.005890300 | -21.19% |
| C10_similarity@16 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family | No | 0.345470298 | 0.578902989 | 0.578902989 | +0.004151604 | 14.93% |
| C11_duration@8 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration | Yes | 0.345401784 | 0.576093879 | 0.576093879 | +0.001342494 | 4.83% |
| C11_duration@16 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration | Yes | 0.345470298 | 0.578902989 | 0.578902989 | +0.004151604 | 14.93% |
| C11_duration@32 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration | Yes | 0.346779000 | 0.580713144 | 0.580713144 | +0.005961759 | 21.45% |
| C11_duration@48 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration | Yes | 0.346114609 | 0.582064491 | 0.582064491 | +0.007313106 | 26.31% |
| C11_duration@64 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration | Yes | 0.346422987 | 0.582699625 | 0.582699625 | +0.007948240 | 28.59% |
| C11_duration@80 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration | Yes | 0.346150470 | 0.582082558 | 0.582082558 | +0.007331173 | 26.37% |
| C11_duration@96 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration | Yes | 0.346125993 | 0.582292416 | 0.582292416 | +0.007541030 | 27.13% |
| rng_batch_seed@16 * | training.batch_seed_offset | Yes | 0.347429467 | 0.576610729 | 0.576610729 | +0.001859344 | 6.69% |
| rng_unused_draws@16 * | training.unused_negative_rng_draws | Yes | 0.347562696 | 0.575050352 | 0.575050352 | +0.000298967 | 1.08% |
| rng_historical_sequence@16 * | training.batch_seed_offset, training.unused_negative_rng_draws | Yes | 0.348540125 | 0.576376700 | 0.576376700 | +0.001625314 | 5.85% |
| I_similarity_scorer@16 † * | similarity.family, inference.scorer | No | 0.336403515 | 0.555848979 | 0.555848979 | -0.018902406 | -68.00% |
| C12_batch_seed@8 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset | Yes | 0.345931425 | 0.577413100 | 0.577413100 | +0.002661715 | 9.58% |
| C12_batch_seed@16 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset | Yes | 0.347095220 | 0.578955615 | 0.578955615 | +0.004204230 | 15.12% |
| C12_batch_seed@32 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset | Yes | 0.346651600 | 0.580934010 | 0.580934010 | +0.006182625 | 22.24% |
| C12_batch_seed@48 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset | Yes | 0.346790900 | 0.582222343 | 0.582222343 | +0.007470958 | 26.88% |
| C12_batch_seed@64 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset | Yes | 0.346798859 | 0.582196804 | 0.582196804 | +0.007445419 | 26.78% |
| C12_batch_seed@80 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset | Yes | 0.347026606 | 0.583155599 | 0.583155599 | +0.008404213 | 30.23% |
| C12_batch_seed@96 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset | Yes | 0.347422010 | 0.582943795 | 0.582943795 | +0.008192410 | 29.47% |
| C13_batch_draws@8 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws | Yes | 0.346208040 | 0.577878794 | 0.577878794 | +0.003127409 | 11.25% |
| C13_batch_draws@16 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws | Yes | 0.346987130 | 0.579889818 | 0.579889818 | +0.005138432 | 18.48% |
| C13_batch_draws@32 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws | Yes | 0.346667671 | 0.581088969 | 0.581088969 | +0.006337584 | 22.80% |
| C13_batch_draws@48 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws | Yes | 0.346820218 | 0.582052295 | 0.582052295 | +0.007300910 | 26.26% |
| C13_batch_draws@64 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws | Yes | 0.346185359 | 0.582018970 | 0.582018970 | +0.007267585 | 26.14% |
| C13_batch_draws@80 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws | Yes | 0.346250656 | 0.582797389 | 0.582797389 | +0.008046003 | 28.94% |
| C13_batch_draws@96 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws | Yes | 0.346532200 | 0.582282997 | 0.582282997 | +0.007531611 | 27.09% |
| C14_numerical_order@8 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics | Yes | 0.346208047 | 0.577878784 | 0.577878784 | +0.003127398 | 11.25% |
| C14_numerical_order@16 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics | Yes | 0.346992487 | 0.579882005 | 0.579882005 | +0.005130620 | 18.46% |
| C14_numerical_order@32 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics | Yes | 0.347426120 | 0.581377028 | 0.581377028 | +0.006625643 | 23.83% |
| C14_numerical_order@48 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics | Yes | 0.346384373 | 0.581924421 | 0.581924421 | +0.007173035 | 25.80% |
| C14_numerical_order@64 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics | Yes | 0.347133231 | 0.581961440 | 0.581961440 | +0.007210055 | 25.94% |
| C14_numerical_order@80 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics | Yes | 0.346465840 | 0.581679054 | 0.581679054 | +0.006927668 | 24.92% |
| C14_numerical_order@96 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics | Yes | 0.347081227 | 0.582529549 | 0.582529549 | +0.007778164 | 27.98% |
| response_basis_exact_training_target@16 † * | coefficient_targets_and_decoder | Yes | 0.342946170 | 0.572148937 | 0.572148937 | -0.002602448 | -9.36% |
| C15_training_targets@8 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract | Yes | 0.346738794 | 0.576883181 | 0.576883181 | +0.002131795 | 7.67% |
| C15_training_targets@16 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract | Yes | 0.346994469 | 0.578614111 | 0.578614111 | +0.003862726 | 13.90% |
| C15_training_targets@32 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract | Yes | 0.347131380 | 0.580325833 | 0.580325833 | +0.005574448 | 20.05% |
| C15_training_targets@48 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract | Yes | 0.346948871 | 0.582470885 | 0.582470885 | +0.007719500 | 27.77% |
| C15_training_targets@64 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract | Yes | 0.346496718 | 0.582406442 | 0.582406442 | +0.007655056 | 27.54% |
| C15_training_targets@80 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract | Yes | 0.345824765 | 0.584231505 | 0.584231505 | +0.009480120 | 34.10% |
| C15_training_targets@96 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract | Yes | 0.346189580 | 0.583678850 | 0.583678850 | +0.008927465 | 32.11% |
| C16_batch_row_order@8 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order | Yes | 0.346738794 | 0.576883181 | 0.576883181 | +0.002131795 | 7.67% |
| C16_batch_row_order@16 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order | Yes | 0.346994469 | 0.578614111 | 0.578614111 | +0.003862726 | 13.90% |
| C16_batch_row_order@32 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order | Yes | 0.347131380 | 0.580325833 | 0.580325833 | +0.005574448 | 20.05% |
| C16_batch_row_order@48 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order | Yes | 0.346948871 | 0.582470885 | 0.582470885 | +0.007719500 | 27.77% |
| C16_batch_row_order@64 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order | Yes | 0.346496718 | 0.582406442 | 0.582406442 | +0.007655056 | 27.54% |
| C16_batch_row_order@80 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order | Yes | 0.345824765 | 0.584231505 | 0.584231505 | +0.009480120 | 34.10% |
| C16_batch_row_order@96 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order | Yes | 0.346189580 | 0.583678850 | 0.583678850 | +0.008927465 | 32.11% |
| memory_exact_numerics@16 * | memory.ridge_whiten_teacher_smooth_exact_numerics | No | 0.339252785 | 0.568099161 | 0.568099161 | -0.006652224 | -23.93% |
| C17_memory_numerics@8 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order | Yes | 0.346738788 | 0.576883179 | 0.576883179 | +0.002131794 | 7.67% |
| C17_memory_numerics@16 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order | Yes | 0.346954424 | 0.578698508 | 0.578698508 | +0.003947123 | 14.20% |
| C17_memory_numerics@32 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order | Yes | 0.346758588 | 0.581326091 | 0.581326091 | +0.006574706 | 23.65% |
| C17_memory_numerics@48 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order | Yes | 0.346821705 | 0.582379481 | 0.582379481 | +0.007628096 | 27.44% |
| C17_memory_numerics@64 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order | Yes | 0.346407497 | 0.582291804 | 0.582291804 | +0.007540419 | 27.13% |
| C17_memory_numerics@80 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order | Yes | 0.346059988 | 0.583804273 | 0.583804273 | +0.009052887 | 32.57% |
| C17_memory_numerics@96 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order | Yes | 0.347202872 | 0.583085137 | 0.583085137 | +0.008333752 | 29.98% |
| C18_memory_key_normalization@8 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization | Yes | 0.346738786 | 0.576883186 | 0.576883186 | +0.002131801 | 7.67% |
| C18_memory_key_normalization@16 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization | Yes | 0.346940679 | 0.578721852 | 0.578721852 | +0.003970467 | 14.28% |
| C18_memory_key_normalization@32 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization | Yes | 0.346860722 | 0.580475823 | 0.580475823 | +0.005724438 | 20.59% |
| C18_memory_key_normalization@48 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization | Yes | 0.346103112 | 0.581936699 | 0.581936699 | +0.007185314 | 25.85% |
| C18_memory_key_normalization@64 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization | Yes | 0.346221201 | 0.582387358 | 0.582387358 | +0.007635972 | 27.47% |
| C18_memory_key_normalization@80 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization | Yes | 0.346508209 | 0.582858534 | 0.582858534 | +0.008107149 | 29.16% |
| C18_memory_key_normalization@96 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization | Yes | 0.346674335 | 0.582578430 | 0.582578430 | +0.007827045 | 28.16% |
| runtime_control@8 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_control | Yes | 0.346738786 | 0.576883186 | 0.576883186 | +0.002131801 | 7.67% |
| runtime_control@16 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_control | Yes | 0.346940679 | 0.578721852 | 0.578721852 | +0.003970467 | 14.28% |
| runtime_control@32 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_control | Yes | 0.346860722 | 0.580475823 | 0.580475823 | +0.005724438 | 20.59% |
| runtime_control@48 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_control | Yes | 0.346103112 | 0.581936699 | 0.581936699 | +0.007185314 | 25.85% |
| runtime_control@64 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_control | Yes | 0.346221201 | 0.582387358 | 0.582387358 | +0.007635972 | 27.47% |
| runtime_control@80 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_control | Yes | 0.346508209 | 0.582858534 | 0.582858534 | +0.008107149 | 29.16% |
| runtime_control@96 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_control | Yes | 0.346674335 | 0.582578430 | 0.582578430 | +0.007827045 | 28.16% |
| runtime_old_numpy_memory@8 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_old_numpy_memory | Yes | 0.346738786 | 0.576883186 | 0.576883186 | +0.002131801 | 7.67% |
| runtime_old_numpy_memory@16 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_old_numpy_memory | Yes | 0.346940679 | 0.578721852 | 0.578721852 | +0.003970467 | 14.28% |
| runtime_old_numpy_memory@32 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_old_numpy_memory | Yes | 0.346860722 | 0.580475823 | 0.580475823 | +0.005724438 | 20.59% |
| runtime_old_numpy_memory@48 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_old_numpy_memory | Yes | 0.346103112 | 0.581936699 | 0.581936699 | +0.007185314 | 25.85% |
| runtime_old_numpy_memory@64 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_old_numpy_memory | Yes | 0.346221201 | 0.582387358 | 0.582387358 | +0.007635972 | 27.47% |
| runtime_old_numpy_memory@80 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_old_numpy_memory | Yes | 0.346508209 | 0.582858534 | 0.582858534 | +0.008107149 | 29.16% |
| runtime_old_numpy_memory@96 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_old_numpy_memory | Yes | 0.346674335 | 0.582578430 | 0.582578430 | +0.007827045 | 28.16% |
| runtime_old_torch_cuda@8 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_old_torch_cuda | Yes | 0.346738796 | 0.576883180 | 0.576883180 | +0.002131795 | 7.67% |
| runtime_old_torch_cuda@16 † * | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_old_torch_cuda | Yes | 0.347007654 | 0.578580046 | 0.578580046 | +0.003828661 | 13.77% |
| runtime_old_torch_cuda@32 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_old_torch_cuda | Yes | 0.346476828 | 0.582644008 | 0.582644008 | +0.007892623 | 28.39% |
| runtime_old_torch_cuda@48 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_old_torch_cuda | Yes | 0.346868583 | 0.582072063 | 0.582072063 | +0.007320678 | 26.33% |
| runtime_old_torch_cuda@64 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_old_torch_cuda | Yes | 0.346329638 | 0.582818269 | 0.582818269 | +0.008066884 | 29.02% |
| runtime_old_torch_cuda@80 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_old_torch_cuda | Yes | 0.345836181 | 0.582452880 | 0.582452880 | +0.007701495 | 27.70% |
| runtime_old_torch_cuda@96 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, runtime_old_torch_cuda | Yes | 0.346491134 | 0.583428248 | 0.583428248 | +0.008676863 | 31.21% |
| I_memory_readout † | memory.ridge_whiten_teacher_smooth, Step03.historical_method | Readout only | 0.361213071 | 0.568099160 | 0.580300401 | +0.005549016 | 19.96% |
| I_descriptor_readout@16 † | student.descriptor_exact_bytes, Step03.historical_method | Readout only | 0.372500033 | 0.583248684 | 0.588985263 | +0.014233878 | 51.20% |
| I_restoration_readout@32 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, Step03.historical_method | Readout only | 0.365852081 | 0.580713144 | 0.594075928 | +0.019324543 | 69.52% |
| I_rng_restoration_readout@32 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, Step03.historical_method | Readout only | 0.366215486 | 0.581377028 | 0.594718741 | +0.019967356 | 71.83% |
| C14_fixed96_readout@96 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, Step03.historical_method | Readout only | 0.365848062 | 0.582529549 | 0.595333654 | +0.020582269 | 74.04% |
| C15_archived_selected_state@96 † | full_historical_Step02, exact_archived_selected_state_residual | No | 0.346592052 | 0.583753956 | 0.583753956 | +0.009002571 | 32.39% |
| C16_common_FIT_readout@96 † | full_historical_Step02, Step03.historical_method | Readout only | 0.365554027 | 0.583753956 | 0.596655094 | +0.021903709 | 78.79% |
| C17_native_shift_route@96 † | full_historical_Step02, Step03.historical_method, control.native_shift_route | Readout only | 0.362308439 | 0.586474242 | 0.597410024 | +0.022658639 | 81.51% |
| C18_native_FIT_truth@96 † | full_historical_Step02, Step03.historical_method, control.native_shift_route, readout.historical_FIT_response_target | Readout only | 0.354896332 | 0.586474242 | 0.596684812 | +0.021933427 | 78.90% |
| C19_historical_evaluation@96 † | full_historical_Step02, Step03.historical_method, control.native_shift_route, readout.historical_FIT_response_target, evaluation.historical_truth | Readout only | 0.398260913 | 0.592488342 | 0.602549949 | +0.027798564 | 100.00% |
| strict_training_scorer_seed_123460@16 * | training.scorer | Yes | 0.348626239 | 0.575200882 | 0.575200882 | +0.000449497 | 1.62% |
| strict_training_scorer_seed_123461@16 * | training.scorer | Yes | 0.348302459 | 0.573800398 | 0.573800398 | -0.000950987 | -3.42% |
| strict_training_scorer_seed_123462@16 * | training.scorer | Yes | 0.347937006 | 0.575339461 | 0.575339461 | +0.000588076 | 2.12% |
| final_restoration_TUNE_PD_readout@16 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, native_control_shift, native_Step03 | Readout only | 0.355221871 | 0.581751234 | 0.592735166 | +0.017983781 | 64.69% |
| final_restoration_fixed96_readout@96 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, native_control_shift, native_Step03 | Readout only | 0.354965912 | 0.585400721 | 0.595757269 | +0.021005884 | 75.56% |
| final_restoration_TUNE_coefficient_policy@96 † | student.descriptor, training.scorer, loss.correlation_zero, loss.identity_MSE, teacher.keys, coefficient_targets_and_decoder, training.value_memory, inference.value_memory, inference.scorer, similarity.family, training.duration, batch_seed_offset, unused_negative_draws, historical_numerics, training.coefficient_target_contract, training.original_row_order, memory.historical_floating_point_order, memory.historical_key_normalization, native_control_shift, native_Step03 | Readout only | 0.354965912 | 0.585400721 | 0.595757269 | +0.021005884 | 75.56% |

## Measured interactions

Difference-in-differences = joint − first single − second single + CURRENT. This quantifies non-additivity.

| Interaction | Joint HOLD | HOLD difference-in-differences |
|---|---:|---:|
| descriptor + teacher | 0.558393944 | -0.004641712 |
| teacher + memory | 0.529306459 | -0.018579674 |
| descriptor + scorer | 0.554631302 | -0.000972399 |
| similarity + scorer | 0.555848979 | +0.009659087 |
| memory + readout | 0.580300401 | +0.007917427 |
| descriptor + readout | 0.588985263 | +0.001452767 |

## Declared cumulative restoration path

Component order was committed before cumulative HOLD. Duration/RNG rows below use the predeclared historical epoch-96 endpoint; these diagnostic checkpoints are not promoted when TUNE selects another epoch. All TUNE-selected results are in the main table. An archived-state bridge is a residual, not a causal attribution.

| Added component, conditional on preceding row | HOLD | Conditional Δ | Nominal gap recovered |
|---|---:|---:|---:|
| Frozen CURRENT | 0.574751385 | — | 0.00% |
| Archived descriptor | 0.583248684 | +0.008497298 | 30.57% |
| Training scorer | 0.583418580 | +0.000169896 | 31.18% |
| Correlation weight 0 | 0.583519264 | +0.000100684 | 31.54% |
| Identity MSE | 0.577503903 | -0.006015361 | 9.90% |
| Teacher keys | 0.563841887 | -0.013662016 | -39.24% |
| Response basis / inference values | 0.561600787 | -0.002241100 | -47.31% |
| Training memory transform | 0.560404929 | -0.001195858 | -51.61% |
| Inference memory transform | 0.550409807 | -0.009995122 | -87.56% |
| Inference scorer | 0.568861085 | +0.018451278 | -21.19% |
| Similarity representation | 0.578902989 | +0.010041904 | 14.93% |
| Fixed historical duration 96 | 0.582292416 | +0.003389426 | 27.13% |
| Batch seed offset | 0.582943795 | +0.000651380 | 29.47% |
| Unused RNG draws | 0.582282997 | -0.000660799 | 27.09% |
| Numerical objective order | 0.582529549 | +0.000246552 | 27.98% |
| Actual historical training target | 0.583678850 | +0.001149301 | 32.11% |
| Original training row order | 0.583678850 | +0.000000000 | 32.11% |
| Historical memory arithmetic | 0.583085137 | -0.000593713 | 29.98% |
| Historical memory key normalization | 0.582578430 | -0.000506707 | 28.16% |
| NumPy1.26 memory arithmetic (measured no-op) | 0.582578430 | +0.000000000 | 28.16% |
| PyTorch2.10 / CUDA12.9 runtime | 0.583428248 | +0.000849818 | 31.21% |
| Exact archived selected state: unresolved residual bridge | 0.583753956 | +0.000325708 | 32.39% |
| Historical readout on common FIT truth | 0.596655094 | +0.012901138 | 78.79% |
| Native historical control-shift route | 0.597410024 | +0.000754930 | 81.51% |
| Historical FIT readout target | 0.596684812 | -0.000725212 | 78.90% |
| Historical evaluation truth | 0.602549949 | +0.005865137 | 100.00% |

## Strict TUNE-selected three-seed confirmation

Selection was committed before confirmation. Only training scorer changes: T=0.06, family weight=0. Inference remains current 0.2/4; current descriptors, teacher, memory, decoder, shift, loss and epoch 16 remain fixed. Historical RNG bugs and archived inputs are excluded.

| Seed | CURRENT HOLD | Candidate HOLD | Paired Δ HOLD | Candidate TUNE |
|---|---:|---:|---:|---:|
| 123460 | 0.574751385 | 0.575200882 | +0.000449497 | 0.348626239 |
| 123461 | 0.573635118 | 0.573800398 | +0.000165280 | 0.348302459 |
| 123462 | 0.575716499 | 0.575339461 | -0.000377039 | 0.347937006 |

Mean HOLD **0.574780247** vs CURRENT **0.574701001**, change **+0.000079246**. Canonical recovery is 1.62%; mean recovery is 0.29% of the nominal gap. This is small and seed-sensitive.

## Provenance and diagnostics

[ALL_ARMS.json](../../../archive/reports/direct_mil_gap/ALL_ARMS.json) retains source commits, training/evaluation Actions runs, Viper references, input/checkpoint/HOLD prediction hashes, TUNE selection and legality, FIT/TUNE coefficient correlations, alignment, learned-query and fixed-family collapse, query-only HOLD, entropy/effective support, concentration and response/family logit contributions. Readout arms inherit unchanged Step02 diagnostics with explicit source receipts. Missing TUNE teacher keys are labeled.

Baseline stable rank 20.415960 and pair cosine 0.017576 refer to fixed Family64. Learned queries have rank 6.941823 and pair cosine 0.167390. Canonical query-only HOLD is 0.535505839; 0.534435317 is the three-seed mean.

The strict candidate crossed seed/perturbation bootstrap 95% interval is [-0.000654686,+0.000795892]; it includes zero. This is descriptive and omits model-selection uncertainty.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for dispatch, restoration, contracts and remaining equivalence limits.

| Panel | Actions run | ViperCloud revision | Verified cloud files |
|---|---|---|---|
| frozen | [36266603213](https://github.com/pvd232/rico-rebuild/actions/runs/36266603213) | f78458388b32adbad57a4d18ae78365dc04177f19f7499cc47912a75fd2b7a14 | 47 |
| learning | [36269764415](https://github.com/pvd232/rico-rebuild/actions/runs/36269764415) | 49a214e029b001fb4708cd5005ad12c2b9c1e9a3bda9110e1b44ad01e137e922 | 120 |
| extra | [36270247762](https://github.com/pvd232/rico-rebuild/actions/runs/36270247762) | 213639d398fc9277afd9885c54047f41d2b6e75ecf383eb7cb869c67b1d41a4e | 30 |
| readout | [36269044191](https://github.com/pvd232/rico-rebuild/actions/runs/36269044191) | f00e8f3aaf7c590c6aadf83d42443f9dc3e31a1210df6f66dd1ca2e3e34cce17 | 32 |
| control | [36269715678](https://github.com/pvd232/rico-rebuild/actions/runs/36269715678) | 9935fc0f240b62ddeba13ba8006febde1d1c8953898e5cf09499e4e2ae1cc5dc | 23 |
| requested | [36271147522](https://github.com/pvd232/rico-rebuild/actions/runs/36271147522) | 7c55d516d05531798858e4cd53ace6ea9fd2fcd50782b217655f57d1e8c42928 | 47 |
| teacher | [36270861688](https://github.com/pvd232/rico-rebuild/actions/runs/36270861688) | 68c68a7c0934a607feb6ddd2904ea1bfad40fb444f59fa0d8950925b1b4411b3 | 25 |
| restoration | [36271460658](https://github.com/pvd232/rico-rebuild/actions/runs/36271460658) | 55938594135e490d9bcc38b3b01fcaea9ae6ff8d54f160cbd8761b094cde6db2 | 135 |
| rng | [36272094326](https://github.com/pvd232/rico-rebuild/actions/runs/36272094326) | a6f5b206449e9f1db6c59a408f99083706464c573657845efd4acbf1301cdff0 | 140 |
| target_closure | [36272804019](https://github.com/pvd232/rico-rebuild/actions/runs/36272804019) | c8979ba67106a820d78167805e589fb4df93dee385dba04187f145a401874e31 | 90 |
| memory_closure | [36273283688](https://github.com/pvd232/rico-rebuild/actions/runs/36273283688) | 889650742343e7c34959139d50759b12501d4042b3a69ca7ceb25eab60d862e7 | 55 |
| key_closure | [36273471442](https://github.com/pvd232/rico-rebuild/actions/runs/36273471442) | ae9a19d2061a018cd9884e4d775fe35649f264f9a511b27098e2e7b848fb0f6e | 50 |
| runtime | [36274254103](https://github.com/pvd232/rico-rebuild/actions/runs/36274254103) | c2f0f72b7d2e6e1af91cdcdd35b72b55d8fd4b004116b9c51ef1cb16c432153f | 127 |
| post_readout | [36272328491](https://github.com/pvd232/rico-rebuild/actions/runs/36272328491) | f8f2539693183fa1f4ed17ed38f30edb29c43e29808eb2412981f821cac84823 | 79 |
| final_seed_panel | [36272666552](https://github.com/pvd232/rico-rebuild/actions/runs/36272666552) | e1846b9f098d01aa3e3f8f9a92bf51d862ea7ac3c70be06c76cc37c62eb8a6f8 | 30 |
| finalization | [36273730705](https://github.com/pvd232/rico-rebuild/actions/runs/36273730705) | a7c40023420a2daea1b163830ab140173bbbcd70b3b7d01436c92f0aa5c0f432 | 72 |


## Complete response-population alignment — 2026-09-27

The full MIL response path has now been regenerated on the restored FIT treated population, including Family64 target SVD/ridge, the teacher response SVD64 and cell bags, teacher weights, and student weights. The approved control branch remains fixed. Canonical HOLD is **0.586394053** at the three-seed mean-TUNE-selected epoch 16; mean HOLD is **0.585916670**. The Family64-only intermediate arm reaches **0.588776315**, but the teacher-stage rebuild reduces HOLD by **0.002382262** conditional on that arm. Longer training does not improve mean TUNE. This is a completed rebuild, not a recovery of the historical 0.608486 result.

See [ALIGNED_POPULATION_RESULTS.md](ALIGNED_POPULATION_RESULTS.md) for all 26 arm/checkpoint HOLD results, both evaluation contracts, loss/identity/retrieval diagnostics, full dependency boundaries and provenance. The candidate is pinned in [frozen_direct_mil_aligned_population_candidate_2026-09-27.json](../../../archive/configs/frozen_direct_mil_aligned_population_candidate_2026-09-27.json). Actions run 36296604190 succeeded, fresh-process replay max error is 0.0, and all 177 ViperCloud files are verified.


## Teacher checkpoint audit correction — 2026-09-27

The actual frozen reference teacher used epoch 25; the full rebuild forced epoch 40. The original teacher function exactly reproduces the rebuilt epoch 40 state (max error 0.0), so no training-loop discrepancy was found. Matching teacher epoch 25 recovers +0.000307066 canonical HOLD, reaching 0.586701119, but remains below the Family64 reference. The reference is now confirmed at mean HOLD 0.588573651 over three seeds. TUNE selects rebuilt teacher 10, with mean TUNE 0.365223662 and mean HOLD 0.585017517. See [TEACHER_CHECKPOINT_RESULTS.md](TEACHER_CHECKPOINT_RESULTS.md) for all 15 comparisons, the checkpoint confound, and the remaining TUNE/HOLD disagreement.


## Matched teacher cell-population result — 2026-09-27

Adding the restored cells reduces mean HOLD by 0.000475968 in this matched comparison. This measures a harmful population effect conditional on the rebuilt representation and training recipe; it does not attribute every original-versus-rebuilt difference to cells. Three-seed mean HOLD: old cells 0.587000577, restored cells 0.586524609. See [TEACHER_POPULATION_RESULTS.md](TEACHER_POPULATION_RESULTS.md) for the controlled comparison and all six arms.

## Coherent identity closeout (2026-09-28)

The source-disjoint graph/non-graph candidate now uses one identical176-D biological identity for student, rebuilt teacher conditioning and similarity. Canonical HOLD is **0.574782**; the three-student-seed mean is **0.575720**. It is a verified coherent reference, with0.0 replay error, and does not restore the mixed baseline's approximately0.59 performance. No production pin was overwritten. [Complete44-evaluation results and source ownership](COHERENT_IDENTITY_RESULTS.md).


## 2026-09-28: full-support response-seeded graph and matched Family64 alignment

[Complete results, all15 arm rows, matched-epoch controls, limitations and provenance](FULL_SUPPORT_GRAPH_AND_FAMILY_ALIGNMENT.md).

Old branch, paired three-seed means: mixed reference HOLD **0.588573651**; student/similarity aligned to the old teacher Family64 **0.587605222**; teacher conditioning aligned to rebuilt student Family64 **0.587368579**. The last is the exact mean-TUNE winner by only0.000115286. Seven archived arms replayed exactly; only two missing student seeds were trained. Same four primitive priors underlie both Family64 versions; their response-fitted geometry differs. Original teacher response cells/frame remain old in this isolated conditioning comparison.

Full physical graph retained20,138 genes and2,213,544 directed edges without pruning. Canonical HOLD at epochs8/16: fixed messages **0.575339994 /0.573247710**, learned messages **0.575262055 /0.573041379**. The compatibility run preserved original spectral-top4 on17,281 genes: **0.575566817 /0.573064967**. Canonical clean reference epoch8 is0.574781731; epoch16 is0.572634269. The maximum-TUNE graph arm is learned physical epoch16. This is a small graph effect, not restoration near0.59; no higher-HOLD epoch was promoted.

Actions **36362694967**, **36362795476**, **36363437470** succeeded; every completed arm has zero-error fresh-process prediction replay and verified Viper archives. Controls, ctrl19, gene shift, response basis/values/targets and decoder stayed fixed within comparisons. No production pin changed. Deduplication remains explicitly deferred. One inherited verifier-description phrase in the spectral receipt is corrected in the report/errata; numerical checks and archived predictions are unchanged.


## Shared Family64 candidate: 2026-09-28

The student prefix, teacher biological conditioning and donor similarity now share the exact rebuilt Family64. The selected candidate is epoch 20 with the original training/inference scorer (T=0.2, family weight=4), pinned PPI112, original loss, and unchanged cluster controls/ctrl19/gene shift. Teacher privileged response preprocessing remains pinned; source deduplication remains deferred.

| Configuration | Mean TUNE PD | Canonical HOLD PD | Mean HOLD PD |
|---|---:|---:|---:|
| Shared rebuilt Family64, epoch 16 baseline | 0.364680717 | 0.589432728 | 0.587368579 |
| **Selected shared Family64, epoch 20** | **0.364306066** | **0.590445924** | **0.587622034** |
| Numerical-best scorer-only setting, epoch 16 | 0.365489577 | 0.589251743 | 0.587667240 |

The canonical seed reaches 0.59; the three-seed mean does not. The mean advantage of the scorer-only setting is just 0.000045206, so the final choice retains the simpler matched scorer. A practical tie rule was applied after inspecting the screens. Slower learning, weaker teacher matching, checkpoint averaging and one FIT-only response-amplitude scalar did not recover a meaningful further gain. All 108 completed arm/seed rows and their HOLD values are reported in [SHARED_FAMILY_TUNING.md](SHARED_FAMILY_TUNING.md), with full diagnostic/provenance receipts.

HOLD-guided development selection is explicitly authorized for this tranche. All parameter fitting remains FIT-only; no FIT+TUNE refit. Exact fresh-process prediction replay: maximum error 0.0 in all three Actions runs. This is a shared biological identity candidate, not a new deduplicated source stack or an untouched-test claim.

Candidate: [frozen_direct_mil_shared_family_candidate_2026-09-28.json](../../../archive/configs/frozen_direct_mil_shared_family_candidate_2026-09-28.json).


## Single-PPI shared identity: 2026-09-28

The selected identity uses one PPI-union112 input in a joint FIT-fitted predictive 64 plus orthogonal-residual 112 encoder. The identical 176-D identity feeds student, fresh teacher biological conditioning and learned similarity. Separate spectral-PPI, mixed PPI/Joung and the unadjusted side append are removed. This deduplicates the MIL identity paths; the approved control predictor remains outside that scope.

| Candidate | Canonical HOLD PD | Three-seed mean HOLD PD | Mean TUNE PD |
|---|---:|---:|---:|
| Previous shared Family64 + PPI112 | 0.590445924 | 0.587622034 | 0.364306066 |
| Selected single-PPI shared176 | **0.589385618** | **0.588222586** | **0.365792633** |

Mean HOLD improves by 0.000600552, while canonical HOLD drops0.001060306 and remains0.000614382 short of 0.59. The requested threshold was not reached. Preserving the initial random student function across the coordinate change was the largest matched recovery (+0.002534307 canonical HOLD at epoch 16). Student/similarity weights remain FIT-fitted; the selected inference scorer T0.25/family 5 differs explicitly from training T0.2/family 4. Teacher privileged FIT-response preprocessing, response210 and control paths remain pinned.

Eight L4 Actions runs account for160 candidate result rows, including repeated recipes, scorer counterfactuals and prediction averages. Every run has exact fresh-process replay; the final standalone predictor replays all 6 archived models and40 scorer rows with maximum error0.0. All 255 final Viper files are verified. HOLD-guided development selection was authorized; no FIT+TUNE refit.

[Full findings and diagnostics](PPI_DEDUPLICATION.md) · [All completed arms](ppi_dedup/ALL_ARMS.md) · [Frozen candidate](../../../archive/configs/frozen_direct_mil_single_ppi_candidate_2026-09-28.json). The previous frozen pin is preserved.


## Single-PPI finishing sweep complete: 2026-09-28

Selected `residual 025_e16_t0p25_f4p5`: canonical HOLD **0.589434833**, three-seed mean HOLD **0.588506627**, mean TUNE **0.365487155**. Canonical 0.59 target met: **False**; mean 0.59 target met: **False**. All identity inputs, teacher keys, response values/decoder and controls remain fixed. There are114 additional completed arm/seed rows, all with exact standalone replay and verified Viper snapshots. FIT-only parameter fitting and authorized HOLD development selection remain explicit.

[Complete finishing report](PPI_FINISHING_SWEEP.md) · [Every arm](ppi_dedup/ALL_ARMS.md) · [Frozen candidate](../../../archive/configs/frozen_direct_mil_single_ppi_finishing_candidate_2026-09-28.json).
