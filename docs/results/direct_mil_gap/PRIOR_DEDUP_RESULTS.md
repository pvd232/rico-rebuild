# Biological prior audit and deduplication results

**A small simplification passed selection: remove Joung propagation edges from the student Family144 source view, retaining physical PPI and the fixed family restarts.** Canonical HOLD improves from **0.589169143 to 0.590255683**; paired mean HOLD improves from **0.589480016 to 0.590032063**. All three TUNE deltas are positive. The fully cleaned descriptors and new graph/fusion replacements did not pass TUNE.

Pinned candidate: [frozen_direct_mil_ppi_only_source_candidate_2026-09-27.json](../../../archive/configs/frozen_direct_mil_ppi_only_source_candidate_2026-09-27.json). Source registry: [direct_mil_prior_registry_2026-09-27.json](../../../archive/configs/direct_mil_prior_registry_2026-09-27.json). The old root remains immutable in [frozen_direct_mil_teacher_raw210_candidate_2026-09-27.json](../../../archive/configs/frozen_direct_mil_teacher_raw210_candidate_2026-09-27.json).

**Scope and legality.** All model fitting, scoring and replay ran through GitHub Actions on `mantra-rico-l4`, NVIDIA L4. No numerical experiment ran locally. FIT fits; TUNE selects; FIT+TUNE refit is NO. New HOLD responses were opened only after prediction hashes and each stage’s TUNE decision were frozen. HOLD is a repeatedly inspected development benchmark, not a fresh independent validation set. Teacher, response basis/targets/donors/decoder, control predictor, ctrl19, gene shift, scorer and student epoch16 were fixed. The frozen root replayed exactly at seeds 123460/123461/123462. Every completed new arm replayed with maximum absolute error 0.0 and was hash-verified in Viper Cloud.

**What the source audit establishes.** The current source block uses the repaired diffusion (`ppi_joung_src.npz`, SHA `6fc3527edf5d81f2d054a8d72c6be886e3c4244a207c4dcc8158a29eecae7421`), not the collapsed historical operator. The repair restores valid nonnegative row-normalized propagation over physical PPI and Joung response edges. But it retains the original catalog-dependent identifier mapping. The [source contract](../../../archive/reports/direct_mil_gap/prior_dedup/source_audit/grn_source_contract.json) explicitly says `global_identifier_repair_applied: false`; the [earlier endpoint audit](prior_dedup/source_audit/prior_root_cause_audit_results.md) documents concrete alias-resolution defects. Mathematical repair, identifier correctness and predictive value are three different questions.

The mixed feature contains physical PPI, absolute thresholded Joung response edges, and gene-family restart information. Source/sink/ripple are computed views of those inputs, not three independent regulatory experiments. The selected student consumed only the forward view. Joung comes from an external H1 TF-overexpression response experiment, not direct K562 regulatory binding.

**The selected PPI-only view is not fully Joung-free.** It removes Joung propagation edges, while retaining the identical original restart matrix. That restart matrix uses Joung source-coverage to choose between identity and gene-family homology restarts. The separate Family64 similarity and teacher-conditioning branch also retain their mixed source. Neither path was changed in this controlled substitution. The saved block key still says `PPI_Joung_source256`; the new frozen config records its corrected semantic name and source hash.

**GO/PPI/ESM can be separated without changing the model.** The 769-D block is three row-normalized 256-D arrays plus sequence availability. Splitting those columns into named blocks with identical penalty 0.75 leaves the design and penalty matrices exactly unchanged. [Equivalence receipt](../../../archive/reports/direct_mil_gap/prior_dedup/source_audit/split_composite_equivalence.json). That naming change alone does not remove repeated GO/PPI inputs inside shared fusion, or the dependency of RNA completion on shared fusion.

**AlphaGenome is partially traced, not newly regenerated.** The exact raw cache, archive member, v1565 generator, provider implementation and merge diagnostic are identified. The cache merges 2,003 previous rows with 54 newly fetched rows, covering 2,057 genes and 171,520 raw assay features. The documented request uses human 16 kb TSS windows, ontology EFO:0002067, and ATAC/CHIP_HISTONE/CHIP_TF/CAGE/RNA_SEQ. It contains raw model-predicted assay tracks; no historical response-supervised embedding was loaded. The original 2,003-row generation receipt and API model revision remain unpinned. The inspected current source commit is not claimed to be the original API execution commit. [Full provenance and exact code hashes](../../../archive/reports/direct_mil_gap/prior_dedup/source_audit/alphagenome_provenance.json).

**All completed arms.** These scores use `historical_treated_current_controls_v1`. Step02 and Step03 are equal because no additional calibration is enabled. Delta compares each arm to its paired root seed. Encoder checkpoint suffixes refer to graph training; the MIL student always trains 16 epochs.

| Arm / changed component | Seed | Retrained? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Δ HOLD vs paired root |
|---|---:|---|---:|---:|---:|---:|
| Frozen raw210 root | 123460 | No, exact replay | 0.367592852 | 0.589169143 | 0.589169143 | +0.000000000 |
| Remove entire mixed source block | 123460 | Yes | 0.364935067 | 0.588669215 | 0.588669215 | -0.000499928 |
| Flat clean descriptor, no AG | 123460 | Yes | 0.363116388 | 0.589078043 | 0.589078043 | -0.000091100 |
| Flat clean descriptor + AG | 123460 | Yes | 0.366518708 | 0.588285932 | 0.588285932 | -0.000883210 |
| Clean branch + self-only encoder@16 | 123460 | Yes | 0.361191549 | 0.583591814 | 0.583591814 | -0.005577329 |
| Clean branch + self-only encoder@48 | 123460 | Yes | 0.361403523 | 0.582214813 | 0.582214813 | -0.006954329 |
| Clean branch + typed PPI@16 | 123460 | Yes | 0.364230359 | 0.583700100 | 0.583700100 | -0.005469043 |
| Clean branch + typed PPI@48 | 123460 | Yes | 0.362886303 | 0.582283978 | 0.582283978 | -0.006885165 |
| Clean branch + typed PPI/Joung@16 | 123460 | Yes | 0.364186879 | 0.583787579 | 0.583787579 | -0.005381564 |
| Clean branch + typed PPI/Joung@48 | 123460 | Yes | 0.362714959 | 0.582765388 | 0.582765388 | -0.006403755 |
| Unique-source learned fusion, no AG | 123460 | Yes | 0.359344051 | 0.588050241 | 0.588050241 | -0.001118902 |
| Unique-source learned fusion + raw AG | 123460 | Yes | 0.330949038 | 0.543832007 | 0.543832007 | -0.045337136 |
| Remove Joung diffusion edges; retain PPI/restarts | 123460 | Yes | 0.367611519 | 0.590255683 | 0.590255683 | +0.001086540 |
| Replace mixed diffusion with restart-only | 123460 | Yes | 0.366756996 | 0.591035900 | 0.591035900 | +0.001866757 |
| Remove Joung diffusion edges; retain PPI/restarts | 123461 | Yes | 0.367197879 | 0.590079958 | 0.590079958 | -0.000344831 |
| Remove Joung diffusion edges; retain PPI/restarts | 123462 | Yes | 0.367538639 | 0.589760549 | 0.589760549 | +0.000914432 |

**Paired confirmation.**

| Seed | Root TUNE | PPI-only TUNE | Root HOLD | PPI-only HOLD | Δ HOLD |
|---|---:|---:|---:|---:|---:|
| 123460 | 0.367592852 | 0.367611519 | 0.589169143 | 0.590255683 | +0.001086540 |
| 123461 | 0.367062133 | 0.367197879 | 0.590424789 | 0.590079958 | -0.000344831 |
| 123462 | 0.365813111 | 0.367538639 | 0.588846117 | 0.589760549 | +0.000914432 |
| Mean | 0.366822699 | 0.367449345 | 0.589480016 | 0.590032063 | +0.000552047 |

The canonical TUNE gain is only +0.000018667, so it was eligible for confirmation without a minimum-effect gate. The paired mean TUNE gain is +0.000626647. HOLD improves on two of three seeds; this is a modest confirmed mean improvement, not a significance claim or an estimate over teacher seeds. Restart-only has higher canonical HOLD but lower TUNE and was not selected.

The selected canonical increment is **5.62%** of the remaining gap from this tranche’s root to the same-population historical endpoint 0.608486435. The remaining canonical gap is 0.018230752. This fraction is conditional on this root and must not be added to earlier conditional effects. Original-truth HOLD is recorded separately for every arm in the JSON; it is not mixed into this table.

**What the negative tests mean.** Flat clean sources keep HOLD close but reduce TUNE. AlphaGenome helps TUNE relative to the flat no-AG arm, but that alone does not restore the full root. Keeping response-neighbor learning in a unique-source fusion also loses; adding raw AlphaGenome to that narrow fusion is particularly poor. This is evidence against those recipes, not proof that the raw modalities are useless.

The graph experiment uses the pinned TxPert edge-attention formulation with documented adaptations: external node features, native torch aggregation, FIT-only normalization, no expander edges, no auxiliary local GAT, typed signed Joung channels, and a graph of 2,057 perturbation nodes. It is not a reproduction of the full released TxPert architecture. Operator checks establish query dependence, edge-type dependence, correct aggregation and FIT-only normalization. PPI improves TUNE over the matched self-only encoder. Joung adds no TUNE gain at either checkpoint. Neither graph recipe beats the fixed PPI32 append. [Operator checks](../../../archive/reports/direct_mil_gap/prior_dedup/graph-36347316885/operator_checks.json).

**Identity and coefficient diagnostics.** Student-query 128-D statistics are distinguished from the fixed Family64 similarity statistics.

| Arm | Seed | FIT coeff rowcorr | TUNE coeff rowcorr | FIT teacher cosine | Student stable rank | Student pair cosine | HOLD query-only PD |
|---|---:|---:|---:|---:|---:|---:|---:|
| drop_mixed_grn | 123460 | 0.708324 | 0.615482 | 0.820312 | 6.500 | 0.064619 | 0.547764 |
| dedup_no_ag | 123460 | 0.697478 | 0.613919 | 0.778445 | 6.066 | 0.077208 | 0.542214 |
| dedup_with_ag | 123460 | 0.699200 | 0.619378 | 0.785021 | 5.896 | 0.078880 | 0.539603 |
| self_only_g16 | 123460 | 0.699532 | 0.611824 | 0.782179 | 5.737 | 0.079526 | 0.529275 |
| self_only_g48 | 123460 | 0.699171 | 0.612706 | 0.784178 | 5.506 | 0.077800 | 0.527044 |
| ppi_g16 | 123460 | 0.699693 | 0.616121 | 0.784559 | 5.862 | 0.077380 | 0.529326 |
| ppi_g48 | 123460 | 0.701067 | 0.615534 | 0.794056 | 5.677 | 0.073863 | 0.527419 |
| ppi_joung_g16 | 123460 | 0.699660 | 0.616055 | 0.784419 | 5.822 | 0.077606 | 0.529229 |
| ppi_joung_g48 | 123460 | 0.701275 | 0.615082 | 0.794341 | 5.680 | 0.073736 | 0.527561 |
| fusion_no_ag | 123460 | 0.727389 | 0.609673 | 0.844854 | 7.293 | 0.055459 | 0.532303 |
| fusion_with_ag | 123460 | 0.724538 | 0.569194 | 0.813627 | 6.484 | 0.059956 | 0.413091 |
| source_ppi_only | 123460 | 0.706571 | 0.619263 | 0.821225 | 6.455 | 0.060744 | 0.548653 |
| source_restart_only | 123460 | 0.707458 | 0.617110 | 0.824096 | 6.586 | 0.062839 | 0.549460 |
| source_ppi_only | 123461 | 0.707326 | 0.619296 | 0.822304 | 6.541 | 0.059496 | 0.547407 |
| source_ppi_only | 123462 | 0.706970 | 0.619485 | 0.823649 | 6.545 | 0.061931 | 0.547633 |

**HOLD retrieval diagnostics.** Logit columns show standard deviations across query/donor pairs.

| Arm | Seed | Effective donors (entropy) | Entropy | Top1 mass | Top10 mass | Family logit SD | Response logit SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| drop_mixed_grn | 123460 | 227.991 | 4.799453 | 0.094767 | 0.420958 | 0.677611 | 0.982926 |
| dedup_no_ag | 123460 | 248.171 | 4.886836 | 0.093512 | 0.402837 | 0.677611 | 1.014400 |
| dedup_with_ag | 123460 | 262.661 | 4.943629 | 0.087459 | 0.392122 | 0.677611 | 0.995112 |
| self_only_g16 | 123460 | 287.392 | 5.072724 | 0.081824 | 0.366088 | 0.677611 | 1.010716 |
| self_only_g48 | 123460 | 287.213 | 5.066022 | 0.083736 | 0.366499 | 0.677611 | 1.013199 |
| ppi_g16 | 123460 | 286.513 | 5.066483 | 0.083073 | 0.367683 | 0.677611 | 0.990608 |
| ppi_g48 | 123460 | 284.963 | 5.066586 | 0.083441 | 0.366286 | 0.677611 | 1.009139 |
| ppi_joung_g16 | 123460 | 285.336 | 5.063251 | 0.083201 | 0.368006 | 0.677611 | 0.991642 |
| ppi_joung_g48 | 123460 | 284.722 | 5.067579 | 0.083161 | 0.366432 | 0.677611 | 1.005924 |
| fusion_no_ag | 123460 | 273.502 | 5.022448 | 0.085071 | 0.381334 | 0.677611 | 1.019550 |
| fusion_with_ag | 123460 | 436.685 | 5.824528 | 0.049683 | 0.240206 | 0.677611 | 1.016651 |
| source_ppi_only | 123460 | 229.285 | 4.779737 | 0.096036 | 0.425685 | 0.677611 | 0.991105 |
| source_restart_only | 123460 | 227.835 | 4.786214 | 0.095161 | 0.423401 | 0.677611 | 0.984581 |
| source_ppi_only | 123461 | 229.785 | 4.781874 | 0.094398 | 0.425036 | 0.677611 | 0.999382 |
| source_ppi_only | 123462 | 234.181 | 4.805800 | 0.093908 | 0.420032 | 0.677611 | 0.987110 |

All FIT/TUNE coefficient-MSE, coefficient-correlation loss, identity loss and per-epoch histories, all three splits’ retrieval diagnostics, Family64 statistics, checkpoint hashes, input hashes, prediction hashes, source commit and run references are in [all_arm_accounting.json](../../../archive/reports/direct_mil_gap/prior_dedup/all_arm_accounting.json). TUNE teacher alignment/identity loss is null because this fixed-teacher evaluation has no observed-response TUNE teacher keys; it is not silently estimated from HOLD or fitted with TUNE.

**Run and storage provenance.**

| Run | Executed source | Viper revision | Verified files |
|---|---|---|---:|
| [36346917511](https://github.com/pvd232/rico-rebuild/actions/runs/36346917511) | `63a052728cfcf52cb0368dabe15a8193b75ff531` | `1d985e91931a485a26d0f0d4e31454fb9df5102316ceab36d62bb0394e390df9` | 49 |
| [36347316885](https://github.com/pvd232/rico-rebuild/actions/runs/36347316885) | `1d237918c7344402dfb815aaa36210d1e0fa1b51` | `28c2f055f97832903efc7fbf4511def11f4161e9d7b09721f91c45239da15e5d` | 70 |
| [36347746162](https://github.com/pvd232/rico-rebuild/actions/runs/36347746162) | `7c73f4233396a2c5684f7690553221a6e868a78d` | `09fb7ea6cce762c44bd0038aa3e6ec48ec4d99aa39b46ce74bdbf74f5d572185` | 31 |
| [36347941028](https://github.com/pvd232/rico-rebuild/actions/runs/36347941028) | `c0c2d4d99056070054819927055e56369e2f4b62` | `f3f3251c7455a32b7de7610a22f65c414c7afbf9d55e90b0629371ff44399fa2` | 34 |
| [36348112280](https://github.com/pvd232/rico-rebuild/actions/runs/36348112280) | `491221fd70311bafecdc1ab49dabc4dbebcb1fc4` | `911890f59d29182c135b1b047a39fa748506fa1010fa097b7fa2d75eb3e6da6e` | 28 |

The initial 36346755938 attempt completed the root replay but failed while creating the restore provider because its destination directory did not exist. No new arm trained. The successful screen fixed that setup error. The confirmation prepare receipt’s generic seed field is clarified in [execution_annotation.json](../../../archive/reports/direct_mil_gap/prior_dedup/confirm-36348112280/execution_annotation.json); actual executed seeds and checkpoint records are 123461/123462.

**Coherent target design and what remains.** Maintain one source registry with explicit identifier/coverage contracts. Put GO, protein sequence, annotations and each AlphaGenome assay in named non-graph inputs. Keep physical interactions and external response/curated-regulatory evidence as distinct typed relations; derived diffusion views are transformations, not new evidence sources. A shared node-feature trunk may feed a graph residual without pretending that its inputs are independent additional priors. Exact duplicate columns change effective regularization; semantic overlap among different sources is a separate issue.

The selected change is the measured PPI-only propagation substitution. Full deduplication remains unresolved: current shared fusion still repeats GO/PPI, RNA completion still depends on it, the separate Family64 similarity/teacher-conditioning branch remains, and global identifier repair is outstanding. The new clean graph and fusion branches are stopped after their negative screens. Controls are unchanged. A future cleanup should address the source/identifier contract and preserve useful FIT-learned geometry rather than promote one of these losing recipes.
