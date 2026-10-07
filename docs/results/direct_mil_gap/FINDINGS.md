# Direct-MIL gap decomposition — measured results

All model fitting, prediction, scoring and replay ran through GitHub Actions on **mantra-rico-l4-regular-2, NVIDIA L4**. New-arm selection is TUNE-only. No experiment ran on the local terminal.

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

