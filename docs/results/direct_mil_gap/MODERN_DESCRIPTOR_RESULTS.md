# Modern-source historical descriptor and final strict comparison

**The historical family recipe has been rebuilt from the modern RICO input stack, with every response-dependent fit restricted to FIT. The descriptor and all completed student/readout predictions replay exactly. This does not restore the historical 0.608486 HOLD endpoint.**

The final TUNE-selected configuration is **descriptor_student_teacher10:none**, student epoch16 and rebuilt teacher epoch10. Its three-seed mean is **TUNE 0.366201450, HOLD 0.587319453**; canonical seed123460 is **TUNE 0.367101382, HOLD 0.585620926**. The candidate is pinned separately; no production default is overwritten.

The preceding teacher regression is accounted for in [TEACHER_RESOLUTION_RESULTS.md](TEACHER_RESOLUTION_RESULTS.md): original teacher parameters and keys reconstruct exactly; matching duration explains22.9% of the observed mean regression, restoring original FIT cells17.9%, and the remaining59.2% is a coupled teacher-input effect. The full input factorial, paired teacher seeds and coordinate-frame controls are measured there. These percentages explain that specific rebuilt-teacher regression, not the entire original historical gap.

All primary scores below use the adopted **historical-treated/current-controls** truth. The unchanged original frozen predictions score0.584113958 under this truth; they scored0.574751385 under the original current truth. The historical final predictions score0.608486435 under the adopted truth. Evaluation-population changes are not model gains. [Every completed arm](MODERN_DESCRIPTOR_ALL_ARMS.md) also reports original-truth HOLD and the original-gap recovery fraction.

## What was rebuilt

The archived selected 176-D input is **144 family dimensions +32 physical-interaction dimensions**, despite its Family64 name. The original seven-block64+112 proposal was a different historical recipe, already tested earlier. This reconstruction follows the selected five-block architecture, rather than reusing its old fitted arrays.

| Historical block | Principled modern reconstruction | Width |
|---|---|---:|
| alphagenome97_raw | Newly FIT-trained GO/PPI/raw-AlphaGenome shared encoder; FIT PCA96 plus coverage | 97 |
| esmc_prior770_raw | Modern GO256, physical-PPI256, freshly recomputed ESM-C sequence256, plus coverage; exclude the accidental first GRN column | 769 |
| rna_biology | Modern HGNC/GO/Reactome RNA features; FIT PCA and FIT-only missing-row completion from the new shared encoder | 128 |
| joung_ppr_src | Current repaired PPI+Joung source diffusion; all perturbations covered | 256 |
| interaction | Row-normalized modern physical PPI; FIT PCA256 | 256 |

Grouped ridge uses the rebuilt FIT response210 coefficients, scale20000 and source penalties0.5/0.75/0.5/0.75/0.25. Its predicted coefficients are standardized, reduced by FIT PCA144, and standardized again. The separate append uses FIT PCA32 of row-normalized physical PPI. The shared encoder retains the historical256-D token/attention/fusion architecture and fixed180-epoch, seed51 contrastive response-neighbor recipe; it sees only FIT response labels.

Source coverage: GO **2036/2057**, sequence **2055/2057**, RNA annotations **1558/2057**; RNA completion learns from **1051 covered FIT rows**. No archived response-supervised embedding, archived family output or FIT+TUNE completion state is used. Grouped-ridge predicted-coefficient row correlation is **FIT 0.702819, TUNE 0.581746**.

**Source qualification:** physical PPI, Joung diffusion, HGNC and GO reuse hash-pinned current RICO raw/materialized inputs. UniProt sequences and Reactome mappings were downloaded afresh. ESM-C300M features were recomputed from those sequences using the pinned external pretrained model. AlphaGenome uses the raw prediction cache already registered/recovered into current RICO; the AlphaGenome API was not rerun. This is a modern-source reconstruction of the method, not a claim of identical historical source versions or descriptor bytes. Modern physical PPI replaces historical STRING-derived inputs; duplicate valid protein sequences remain valid, and the accidental GRN boundary column is corrected.

## Student input, family similarity and teacher interaction

Keep the response210 basis/targets/donor values, decoder, scorer, objective and closed control branch fixed. All rows below use three paired student seeds and epoch16. The original teacher is the original **modern baseline teacher**, not the old July historical teacher.

| Teacher | Student descriptor | Mean TUNE | Mean HOLD | Selection |
|---|---|---:|---:|---|
| Original modern25 | Current rebuilt64 + PPI112 | 0.364565431 | 0.588573651 |  |
| Original modern25 | Modern historical recipe144+32 | 0.364499011 | 0.588696291 |  |
| Rebuilt10 | Current rebuilt64 + PPI112 | 0.365223662 | 0.585017517 |  |
| Rebuilt10 | Modern historical recipe144+32 | 0.366201450 | 0.587319453 | TUNE winner |

With the original teacher, the new student descriptor changes mean HOLD by **+0.000122640** and mean TUNE by **-0.000066420**. With the rebuilt teacher, it changes mean HOLD by **+0.002301936** and mean TUNE by **+0.000977788**. The teacher×descriptor difference-in-differences is **+0.002179296 HOLD**, **+0.001044208 TUNE**. The descriptor therefore helps the rebuilt teacher considerably more. This interaction includes the TUNE-selected teacher10 condition; it is not a teacher-epoch-matched causal estimate.

The separate family similarity remains the current rebuilt64-D representation in the selected model. Feeding the new family to the student and using it as donor similarity are distinct interventions.

| Single-factor / rank-screen configuration | Mean TUNE | Mean HOLD |
|---|---:|---:|
| current | 0.364565431 | 0.588573651 |
| descriptor_both | 0.355729237 | 0.582326399 |
| descriptor_student | 0.364499011 | 0.588696291 |
| family64_both | 0.356907417 | 0.583285665 |
| family64_similarity | 0.359703967 | 0.587267790 |
| family64_student | 0.363437235 | 0.587708173 |
| family_both | 0.353849052 | 0.581774570 |
| family_similarity | 0.356460374 | 0.583788542 |
| family_student | 0.363360205 | 0.589389828 |
| interaction_student | 0.361678970 | 0.583936034 |

The144-only student substitution necessarily increases student input width to256 when retaining PPI112; the interaction-only substitution reduces width to96. Their input-layer weights use the previously declared initialization-preserving column mapping. Full144+32 retains input width176. The leading64 check uses the same fitted PCA144 representation, so it changes retained rank without introducing another response fit.

## Checkpoint and similarity-scale controls

The matched student curves test8/16/32/48/64/80/96 under the original teacher. Mean TUNE selects16 for both current and reconstructed student descriptors. Longer training does not recover the missing performance. This is separate from selecting teacher epoch10 in the earlier teacher-duration experiment.

| Epoch | Current mean TUNE | Current mean HOLD | New descriptor mean TUNE | New descriptor mean HOLD |
|---:|---:|---:|---:|---:|
| 8 | 0.364224230 | 0.585505481 | 0.364228284 | 0.585633879 |
| 16 | 0.364565431 | 0.588573651 | 0.364499011 | 0.588696291 |
| 32 | 0.363750194 | 0.587681931 | 0.363787977 | 0.587682564 |
| 48 | 0.362372795 | 0.586560307 | 0.363362073 | 0.588415905 |
| 64 | 0.361878660 | 0.585863586 | 0.362948082 | 0.587579919 |
| 80 | 0.361217114 | 0.585546114 | 0.362989170 | 0.587417840 |
| 96 | 0.361183881 | 0.585777020 | 0.362454352 | 0.587962605 |

New144-D family cosine has lower logit spread at weight4 (canonical HOLD std0.343 versus current0.678); new64 gives0.521. The bounded frozen-query follow-up tests new144 weights8/12 and new64 weight6. These are inference-only diagnostics; the student training objective is unchanged.

| Frozen-query scale arm | Mean TUNE | Mean HOLD |
|---|---:|---:|
| current | 0.364565431 | 0.588573651 |
| family144_weight12 | 0.349198145 | 0.576275557 |
| family144_weight8 | 0.357749984 | 0.588532769 |
| family64_weight6 | 0.361990306 | 0.590128452 |

Scale-panel TUNE selection: **current**. None exceeds the final assembled candidate's mean TUNE. We do not promote a HOLD-favored similarity configuration or imply that equalizing variance makes the representations equivalent.

## FIT-only Step03 and route16

For each TUNE-selected upstream, compare no calibration, historical-form calibration without routes, and the same calibration with16 reconstructed routes. Routes cluster the coactivation of signed rebuilt FIT coefficient programs, weighted by decoder norms; they are empirical response groups rather than named biological pathways. All clustering and regression use FIT only.

Calibration keeps ridge1400, shrink0.58, slope ridge10 and clipping[0.75,1.35] fixed. It uses retrieved210 coefficients and the existing predicted control-state vector. The current ctrl19 artifact actually contains20 columns; with16 routes and an intercept this gives247 features (231 without routes). The cluster control predictor, its deployment outputs and gene-shift alpha10000 are unchanged. FIT residual fitting uses leave-self-donor-out predictions from the supervised FIT student, not out-of-fold student predictions; no cross-fitting claim is made.

| Upstream / readout | Mean TUNE | Step02 mean HOLD | Step03 mean HOLD |
|---|---:|---:|---:|
| current:calibration_no_routes | 0.364179308 | 0.588573651 | 0.583950755 |
| current:calibration_routes16 | 0.363790285 | 0.588573651 | 0.583515370 |
| current:none | 0.364565431 | 0.588573651 | 0.588573651 |
| current_teacher10:calibration_no_routes | 0.364054280 | 0.585017517 | 0.579274614 |
| current_teacher10:calibration_routes16 | 0.363616160 | 0.585017517 | 0.578962005 |
| current_teacher10:none | 0.365223662 | 0.585017517 | 0.585017517 |
| descriptor_student:calibration_no_routes | 0.362738343 | 0.588696291 | 0.584134358 |
| descriptor_student:calibration_routes16 | 0.362440269 | 0.588696291 | 0.583870056 |
| descriptor_student:none | 0.364499011 | 0.588696291 | 0.588696291 |
| descriptor_student_teacher10:calibration_no_routes | 0.364236688 | 0.587319453 | 0.582580159 |
| descriptor_student_teacher10:calibration_routes16 | 0.364011383 | 0.587319453 | 0.582403592 |
| descriptor_student_teacher10:none | 0.366201450 | 0.587319453 | 0.587319453 |

Calibration lowers mean TUNE and HOLD for every upstream tested. The selected candidate therefore adds no Step03 layer. The old archived Step03 gain does not transfer to these FIT-only current reconstructions. This does not prove that all possible FIT-only calibrators would fail.

## Selected candidate and limits

| Seed | TUNE PD | Step02 HOLD | Step03 HOLD | Original-truth HOLD |
|---:|---:|---:|---:|---:|
| 123460 | 0.367101382 | 0.585620926 | 0.585620926 | 0.573235198 |
| 123461 | 0.365706533 | 0.588071575 | 0.588071575 | 0.575651460 |
| 123462 | 0.365796434 | 0.588265858 | 0.588265858 | 0.575971046 |

The selected recipe is fully response-aligned: rebuilt response210/SVD/decoder and FIT values/targets; rebuilt teacher response64, cell bags and teacher10; newly trained144+32 student at16; current rebuilt64 family similarity; T0.20, family weight4, all1427 donors; unchanged loss and frozen control branch; no added calibration. Its canonical remaining gap to the fixed historical reference is **0.022865509**. It scores below the original-teacher reference on HOLD despite winning TUNE. We preserve that distinction instead of overriding selection.

The original historical gap is not now declared fully recovered or uniquely explained. Earlier archive reconstruction still records a0.000325708 numerical-state bridge, and the exact archived descriptor/response basis retain FIT+TUNE-derived dependencies. Their strict-removal effects are only partially isolated. This investigation resolves the recent teacher-rebuild regression experimentally and supplies a reproducible modern-source descriptor; it does not certify a legal0.608 stack or attribute all remaining loss to leakage, source versions or any single component.

## Reproducibility and diagnostics

All numerical execution used GitHub Actions on self-hosted NVIDIA L4 regular-2. No model experiment ran locally. The complete source-to-descriptor replay and every student/readout replay have maximum absolute error0.0. The descriptor replay starts from pinned source arrays and saved external-model ESM embeddings, reapplies all primitive transforms, raw-AlphaGenome shared encoder, RNA completion, grouped ridge and final144+32 projection. ESM inference was performed once and its inputs/model/output hashes are pinned; no independent second ESM inference is claimed.

Every arm retains FIT/TUNE coefficient row correlation, separate FIT/TUNE loss terms, teacher alignment, family-identity and128-D-query stable ranks/cosines, query-only HOLD, donor entropy/effective support/top concentration and family/response logit statistics. TUNE teacher alignment is unavailable where the frozen archive has no privileged TUNE teacher embedding; no response-derived HOLD teacher was constructed. For calibration arms the retrieval diagnostics are inherited unchanged from their exact upstream.

Legality for every new fit: FIT used for fitting=yes; TUNE used for selection only=yes; FIT+TUNE refit=no; new-arm HOLD response truth accessed before prediction/configuration freeze=no. Existing benchmark axes and previously declared response-gene panel remain fixed. Repeated adaptive experimentation on this one TUNE/HOLD split limits any claim of independent final-test validation.

| Stage | Actions run | Executed source | Viper revision | Verified files / bytes |
|---|---|---|---|---:|
| sources | [36305325761](https://github.com/pvd232/rico-rebuild/actions/runs/36305325761) | `bcd4577040a4968ba45bfd74fb86b395beb96aaa` | `d140e59060ccf48b21023bd3315cf7e3d987b0ed9e131de4e2233782319c0018` | 52 / 1905693026 |
| builder | [36305782968](https://github.com/pvd232/rico-rebuild/actions/runs/36305782968) | `a3f0202a1f103ddbe57d69662a51ce4b0eb745d6` | `5e683c9f8e97ccb00b8ee265e63c97c9b26fd91c02553f7907e64f7ed6d700c2` | 34 / 492488125 |
| screen | [36306020429](https://github.com/pvd232/rico-rebuild/actions/runs/36306020429) | `a14e28e78dc07ac9ae95cb87e65efd440132d53a` | `13e1fc5a9225213eb40bb43fa18ab53e91fb9aafb08a886bd05fbe1e23b76892` | 128 / 845865113 |
| duration | [36306454400](https://github.com/pvd232/rico-rebuild/actions/runs/36306454400) | `287f7e66ead8390d411d8b4e3f304bb3eafb804c` | `342d4987372689acc0159719c5f250c6b7049ec9c2e49ffead3811c402fb80f5` | 387 / 2321577707 |
| calibration | [36307165170](https://github.com/pvd232/rico-rebuild/actions/runs/36307165170) | `6f327f1b17882e7047648712a2deb1afbdd02a9d` | `3b11ace74a04306272f6fa13ac90e5e24c0e690c1cb0f4a261be5330ff445597` | 147 / 924988288 |
| final | [36307344349](https://github.com/pvd232/rico-rebuild/actions/runs/36307344349) | `c024b25d2a92b511161f4e95361f19fe298a43d7` | `e7676f01836e4f1777d86a03ecfff50f723dea34beb5be55a8556ea5f5c8a862` | 153 / 930442383 |
| scale | [36307496129](https://github.com/pvd232/rico-rebuild/actions/runs/36307496129) | `920ed32a42bbf59bd965ef98775f44e4a4b03b12` | `2291689c938357a24f3f4b45e02d50e1210adee03e59555bc20dcef41ccc67c2` | 84 / 583699347 |

Descriptor SHA256: `e7bb5e6adc6b4122f078a9d35a514f6a30e0b73c5195d51089562e14f9236e70`. Source-block SHA256: `baaeeef391129e854d13146a5b0dc7481599829df026eb2fbd361dd5d6bbad9d`. Full per-input provenance is in the source receipts, builder transforms, per-arm records and [candidate config](../../../archive/configs/frozen_direct_mil_modern_family_candidate_2026-09-27.json).

Run36306928738 stopped during calibration when the runner disk filled, before the full prediction freeze/HOLD evaluation. Run36307165170 reran the same statistical protocol after replacing redundant FIT prediction files with exact replay hashes. Completed verified outputs were deduplicated by SHA256; selected/reference inputs stayed resident, and completed nonselected teacher-arm and checkpoint-curve cache files were evicted only after verified Viper publication, with restore manifests retained. This storage failure did not alter the hypotheses, models or selection rule.

[Full120-row completed-arm table](MODERN_DESCRIPTOR_ALL_ARMS.md) and [machine-readable accounting](../../../archive/reports/direct_mil_gap/modern_descriptor_accounting.json).
