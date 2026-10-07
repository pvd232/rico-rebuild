# Learned unique-source fusion: completed closeout

> Subsequent user-requested probe: [release or replace ridge and use direct cosine similarity](PROJECTION_PROBE_RESULTS.md). Eight new completed results; no promotion.

The requested shared-identity and learned-similarity trial is complete. **No promotion.** The exact fusion reference replays at **0.588050241 HOLD**. The strongest TUNE-ranked eligible new arm reaches **0.580412382 HOLD / 0.355360828 TUNE**, a **−0.007637859** HOLD change. Its encoder is frozen and its learned diagonal similarity uses the physical-PPI coordinates. Actual joint encoder/student/similarity fine-tuning was tested separately and reached **0.573482385 HOLD** at its best TUNE checkpoint (+2 epochs).

These are material regressions, not a decision based on tiny TUNE differences. The previous frozen PPI-source candidate remains **0.590255683 canonical HOLD / 0.590032063 three-student-seed mean**. No production configuration was changed. The simpler Family64+PPI112 fallback remains archived at **0.588776315 canonical / 0.588573651 three-seed mean**; it was not newly replayed or silently promoted in this tranche. Its known separate teacher-conditioning and duplicated-PPI paths remain qualifications.

All numerical work ran through GitHub Actions on **mantra-rico-l4, NVIDIA L4**. All 18 new arms and the initial reference have fresh-process prediction replay error **0.0**. All four run archives are cloud-verified. This is the end of this bounded branch; no extra seed or epoch sweep follows the negative result.

## What was implemented

1. **Preserve and replay the successful learned source representation.** Pin the exact no-AlphaGenome encoder, its four source tokens, FIT ridge/PCA student projection, and physical-interaction32. Do not replace its PPI support with a target-only/top20 graph or change the student width.
2. **Use one versioned biological identity for all three consumers.** The common identity is learned fusion256 + physical PPI32 = 288 coordinates. The student's explicit head remains the existing FIT ridge/PCA144 + PPI32 = 176 coordinates. The privileged raw210 teacher conditions on that same 176-D projection. Similarity gets the common 288 directly. The eligible arms contain no old biological Family64 in the MIL student, teacher conditioning or similarity path. The deliberately frozen control predictor is outside this migration.
3. **Train the similarity head on FIT and then test real joint fine-tuning.** First compare fixed cosine, a full learned 288×288 metric, and that metric plus response-neighbor loss at matched student epoch16. Then fine-tune the source encoder through the student and similarity losses, with a matched frozen-encoder continuation. Nonzero-gradient assertions verify that both learned paths are connected. Teacher weights remain frozen, but FIT teacher keys regenerate every epoch and checkpoint from the current identity.
4. **Close the remaining boundary and apply the fallback rule.** The fixed PPI-weight screen improved monotonically at its upper boundary, so extend it once to 2, 8 and PPI-only. Fit fixed and diagonal learned heads at the TUNE-selected boundary. Correct one discovered anchor mismatch in a separate recorded arm. Stop because no candidate preserves reference performance.

The broad architecture is implemented, but this result is not a successful clean replacement. It is also not a new heterogeneous-GNN experiment; the separate pinned TxPert/operator investigation is in [IDENTITY_MIGRATION_RESULTS.md](IDENTITY_MIGRATION_RESULTS.md).

## Sources and fixed contracts

| Component | This tranche's exact treatment |
|---|---|
| GO | One PCA256 token from the pinned raw GO source; enters fusion once |
| Protein sequence | One ESMC PCA256 token; enters fusion once |
| HGNC | Original RNA-focused 64 annotation columns, once |
| Reactome | Original RNA-focused 147 annotation columns, once |
| Physical PPI | Original raw-interaction-derived PCA32, once; preserve the 12,360-column raw interaction support |
| AlphaGenome / Joung / composite diffusion | No input in this common biological identity |
| Fusion | Exact masked four-token attention/residual encoder, pretrained on FIT response neighborhoods |
| Student head | Existing FIT ridge response210 → PCA144, plus physical PPI32; no change to student width176 |
| Teacher | Same raw210 FIT cell bags and ten-epoch recipe; rebuilt 176-input conditioning head |
| Response and controls | Response SVD, donor values, targets, decoder, cluster control predictor, ctrl19/control20 and gene-shift path fixed |
| Retrieval | Temperature0.2, biological weight4, all 1,427 FIT donors; FIT self-donors excluded |

The initial reference is pinned to run36347746162, Viper `09fb7ea6cce762c44bd0038aa3e6ec48ec4d99aa39b46ce74bdbf74f5d572185`. Its student checkpoint is `45074ecc25653cdb5cea3e55e23aea1fe15092a597ab088ac15bf0b2af6a0f7b`, fusion checkpoint `009a690c48fa80439b3d04005ff423abb7be070aa8dfba7d8e3f93bd7d2de9ec`, and descriptor `49391f3655a2ba32ea5d18a728e1a1fa95bf20c9e2e6c13407d6a4b965551b0c`.

**Source qualification:** these are the exact pinned source derivatives used by the 0.588050 reference, not a claim that every upstream mapping has already been corrected. The subsequent global-identifier audit removed 16 sequence assignments that only existed under restricted alias mapping (18 sequence-missing rows total); those corrections and the global PPI endpoint reconciliation were deliberately not mixed into this matched comparison. A production migration would need those isolated corrections. “Unique-source” describes input ownership here, not complete provenance remediation or biological independence between databases.

## All completed results

All rows below use seed123460 and the adopted **historical_treated_current_controls_v1** evaluation population. These must not be treated as same-truth increments from the original 0.574751 baseline. Current readout is the identity readout, so Step02 and Step03 coincide; this tranche did not add a calibration gain.

| Arm | Student retrained? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Δ HOLD vs fusion0.588050 | Δ HOLD vs frozen0.590256 |
|---|---|---:|---:|---:|---:|---:|
| Exact fusion reference replay; old Family64 similarity/teacher retained | No | 0.359344051 | 0.588050241 | 0.588050241 | +0.000000000 | -0.002205442 |
| Frozen student/old teacher: fusion similarity only | No | 0.335725207 | 0.556432165 | 0.556432165 | -0.031618076 | -0.033823518 |
| Frozen student/old teacher: fusion + PPI scale 0.5 | No | 0.340506200 | 0.564337178 | 0.564337178 | -0.023713063 | -0.025918505 |
| Frozen student/old teacher: fusion + PPI scale 1 | No | 0.347009936 | 0.574660688 | 0.574660688 | -0.013389553 | -0.015594995 |
| Common identity: fixed fusion/PPI similarity | Yes | 0.346677488 | 0.574233792 | 0.574233792 | -0.013816449 | -0.016021891 |
| Common identity: learned full similarity metric | Yes | 0.340723862 | 0.566780464 | 0.566780464 | -0.021269777 | -0.023475219 |
| Common identity: learned metric + neighbor loss | Yes | 0.336660140 | 0.560338383 | 0.560338383 | -0.027711858 | -0.029917300 |
| Student/head continuation, encoder frozen +2 epochs | Yes | 0.345811632 | 0.573487835 | 0.573487835 | -0.014562406 | -0.016767848 |
| Student/head continuation, encoder frozen +4 epochs | Yes | 0.344896387 | 0.572549318 | 0.572549318 | -0.015500923 | -0.017706365 |
| Student/head continuation, encoder frozen +8 epochs | Yes | 0.343620090 | 0.571041627 | 0.571041627 | -0.017008614 | -0.019214056 |
| Joint fusion/student/head fine-tune +2 epochs | Yes | 0.345745469 | 0.573482385 | 0.573482385 | -0.014567856 | -0.016773298 |
| Joint fusion/student/head fine-tune +4 epochs | Yes | 0.344778764 | 0.572688560 | 0.572688560 | -0.015361681 | -0.017567123 |
| Joint fusion/student/head fine-tune +8 epochs | Yes | 0.343407537 | 0.571236531 | 0.571236531 | -0.016813710 | -0.019019152 |
| Frozen common-identity student: PPI scale 2 | No | 0.352718264 | 0.579942379 | 0.579942379 | -0.008107862 | -0.010313304 |
| Frozen common-identity student: PPI scale 8 | No | 0.355179743 | 0.580121030 | 0.580121030 | -0.007929211 | -0.010134653 |
| Frozen common-identity student: PPI-only similarity | No | 0.355323254 | 0.580020763 | 0.580020763 | -0.008029478 | -0.010234920 |
| Aligned retrain: fixed PPI-only similarity | Yes | 0.355291248 | 0.580349466 | 0.580349466 | -0.007700775 | -0.009906217 |
| Aligned retrain: diagonal metric, unmasked anchor† | Yes | 0.355010882 | 0.580602521 | 0.580602521 | -0.007447720 | -0.009653162 |
| Aligned retrain: diagonal metric, corrected initial anchor | Yes | 0.355360828 | 0.580412382 | 0.580412382 | -0.007637859 | -0.009843301 |

† The first diagonal PPI-only learner regularized its output toward the unmasked fusion+PPI base. That is not drift from its actual masked PPI-only initialization. Its 0.580602521 HOLD result is preserved as executed, not erased. The isolated correction anchors to the frozen initial masked metric and changes only that regularizer target: TUNE **+0.000349947**, HOLD **−0.000190139**, resulting in **0.580412382 HOLD**. The initial corrected anchor is numerically zero (−3.70e−8). The correction does not rescue the branch.

The first three counterfactuals retain the archived teacher and frozen student; they are diagnostics, not eligible unified candidates. The scale2/8/PPI-only rows retain the common-identity student trained at scale1, so their training and inference similarity differ; their aligned retrains are shown separately. The best TUNE-eligible final arm is the corrected diagonal learner, not the slightly higher-HOLD unmasked-anchor arm. Both are well below the two references, so that small ranking difference does not drive the disposition.

## What the comparisons establish

At fixed reference student and teacher, replacing only the old Family64 donor-similarity term with the shared fusion/PPI metric changes HOLD from **0.588050241 to 0.574660688 (−0.013389553)**. Its query-only HOLD stays exactly **0.532303078**. That is a direct similarity-path effect for the tested metric, not a student-input degradation.

Rebuilding teacher conditioning and retraining the student under that common fixed metric changes **0.574660688 to 0.574233792 (−0.000426896)**. That second contrast combines teacher conditioning and student retraining; it does not isolate teacher quality. The larger loss was already present before that combination.

Making the full similarity metric learnable lowers HOLD to **0.566780464**, despite improving FIT coefficient row correlation from **0.730066 to 0.755136** and reducing the core FIT loss from **0.184864 to 0.178663**. TUNE coefficient row correlation worsens from **0.591149 to 0.579342**. Better FIT fit did not imply a better donor neighborhood for unseen perturbations. The neighbor-loss arm is worse again. This is consistent with a generalization problem in the tested metric objectives; it is not proof that learned similarity is inherently inferior.

The matched joint fine-tunes differ from their frozen-encoder controls by **−0.000005450 / +0.000139242 / +0.000194904 HOLD** at +2/+4/+8 epochs. Both curves deteriorate as training continues. Updating the fusion by gradient descent, rather than merely reusing a cached embedding, was actually tested and did not repair the loss at these settings.

Increasing the PPI contribution restores part of the loss, but the corrected aligned learner reaches only **0.580412382**. It retains fusion in the student and teacher while similarity favors the physical-PPI coordinates. It should not be presented as evidence that the full fused learned metric succeeded.

The donor pool was not pruned in this tranche. Entropy-effective donor count is a distribution statistic, not the number of available donors: the reference is approximately273.5 on HOLD, the common fixed metric354.9, and the fixed PPI-only aligned retrain267.4. Recovering a similar count does not recover the same donor assignments or predictive accuracy.

## Diagnostics and fitting legality

The linked machine-readable accounting includes every arm's FIT/TUNE coefficient row correlation, core loss terms and epoch histories, FIT student-to-teacher cosine, FIT student stable rank and mean pair cosine, query-only HOLD, donor entropy/effective counts/top1/top10 mass, and biological/response logit means and standard deviations. Field names containing `family_logit` and `identity_z` are inherited: for these new arms they refer to the explicit common-identity similarity head, not a hidden Family64.

TUNE teacher cosine/identity loss are null because the deployment path has no observed-response TUNE teacher target. They are not fabricated as zero. Student rank and pair cosine use the `student_query` diagnostics, distinct from the similarity-head coordinates.

| Arm | FIT coefficient corr | TUNE coefficient corr | FIT teacher cosine | FIT student stable rank | FIT student pair cosine | Query-only HOLD | HOLD effective donors (entropy) | HOLD top1 mass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact fusion reference | 0.727389 | 0.609673 | 0.844854 | 7.293 | 0.055459 | 0.532303 | 273.50 | 0.085071 |
| Frozen student/old teacher: fusion similarity only | 0.743020 | 0.573301 | 0.844854 | 7.293 | 0.055459 | 0.532303 | 338.23 | 0.046290 |
| Frozen student/old teacher: fusion + PPI scale 0.5 | 0.740436 | 0.580758 | 0.844854 | 7.293 | 0.055459 | 0.532303 | 348.12 | 0.054473 |
| Frozen student/old teacher: fusion + PPI scale 1 | 0.732482 | 0.591569 | 0.844854 | 7.293 | 0.055459 | 0.532303 | 335.46 | 0.070138 |
| Common identity: fixed fusion/PPI similarity | 0.730066 | 0.591149 | 0.885087 | 10.022 | 0.034396 | 0.527420 | 354.86 | 0.071956 |
| Common identity: learned full similarity metric | 0.755136 | 0.579342 | 0.885425 | 9.970 | 0.034456 | 0.527504 | 317.41 | 0.068649 |
| Common identity: learned metric + neighbor loss | 0.746603 | 0.573667 | 0.885302 | 9.938 | 0.035198 | 0.527468 | 341.13 | 0.050697 |
| Student/head continuation, encoder frozen +2 epochs | 0.735849 | 0.588645 | 0.888980 | 9.685 | 0.032364 | 0.527370 | 341.28 | 0.073220 |
| Student/head continuation, encoder frozen +4 epochs | 0.739341 | 0.586796 | 0.891044 | 9.731 | 0.032337 | 0.527211 | 335.60 | 0.072870 |
| Student/head continuation, encoder frozen +8 epochs | 0.743322 | 0.584453 | 0.894209 | 9.588 | 0.032234 | 0.526911 | 331.05 | 0.071689 |
| Joint fusion/student/head fine-tune +2 epochs | 0.736480 | 0.588529 | 0.890593 | 9.643 | 0.032487 | 0.527293 | 340.69 | 0.073511 |
| Joint fusion/student/head fine-tune +4 epochs | 0.740226 | 0.586532 | 0.893782 | 9.687 | 0.030828 | 0.527214 | 334.82 | 0.073334 |
| Joint fusion/student/head fine-tune +8 epochs | 0.744629 | 0.584211 | 0.898871 | 9.608 | 0.030486 | 0.526856 | 330.21 | 0.072382 |
| Frozen common-identity student: PPI scale 2 | 0.715339 | 0.601368 | 0.885087 | 10.022 | 0.034396 | 0.527420 | 308.39 | 0.087403 |
| Frozen common-identity student: PPI scale 8 | 0.701983 | 0.605809 | 0.885087 | 10.022 | 0.034396 | 0.527420 | 270.66 | 0.095274 |
| Frozen common-identity student: PPI-only similarity | 0.700715 | 0.606088 | 0.885087 | 10.022 | 0.034396 | 0.527420 | 267.41 | 0.095870 |
| Aligned retrain: fixed PPI-only similarity | 0.702956 | 0.605794 | 0.884502 | 10.088 | 0.033503 | 0.527304 | 267.38 | 0.096068 |
| Aligned retrain: diagonal metric, unmasked anchor† | 0.706511 | 0.605167 | 0.884528 | 10.081 | 0.033574 | 0.527270 | 275.84 | 0.094075 |
| Aligned retrain: diagonal metric, corrected initial anchor | 0.703127 | 0.605911 | 0.884504 | 10.087 | 0.033503 | 0.527298 | 267.17 | 0.096123 |

For every newly fitted arm: **FIT used for fitting YES; TUNE used for selection/diagnostics only YES; FIT+TUNE refit NO; new-arm HOLD response access before prediction freeze NO.** Each run saves a TUNE/configuration choice and HOLD prediction hashes before opening new-arm HOLD labels. The inherited frozen control path is unchanged. HOLD has been repeatedly inspected during the larger investigation; these diagnostic results are not an independent untouched validation cohort.

Full-head fitting uses the current coefficient MSE1 + correlation-loss0.2 + identity-cosine1, plus metric drift0.05; the neighbor arm adds FIT-neighbor KL0.05. Joint fine-tuning uses student/head learning rate1e−4, encoder1e−5, and fusion drift0.1. Teacher keys refresh each epoch and evaluated checkpoint; teacher weights remain frozen and no gradient is propagated through a privileged HOLD response. The differentiable student projection is algebraically equivalent but has **1.955e−5** maximum feature difference from the original staged float32 pipeline and **4.768e−7** maximum prediction difference. Those measured rounding differences are disclosed; final new checkpoints themselves replay exactly.

## Provenance and disposition

| Run | Executed source commit | Viper revision | Verified files | Fresh-process max prediction error |
|---|---|---|---:|---:|
| [36357540521](https://github.com/pvd232/rico-rebuild/actions/runs/36357540521) | `8cd44e2c7f09c7a5b45e5aec553875175c1a9efe` | `d05d22f2d6d64486b8bfcf0996d229236ac995fe29624188133120e0157f7ea8` | 58 | 0.0 |
| [36357807527](https://github.com/pvd232/rico-rebuild/actions/runs/36357807527) | `410a70e1ae821c1d8096efe52b1d6927e0ebcb73` | `878afba864c9b312b7f9f9ee2d82c873c54c1f124269e8323a2bc272227da9df` | 76 | 0.0 |
| [36358010046](https://github.com/pvd232/rico-rebuild/actions/runs/36358010046) | `b5a30f3ccd8e47adc0debcbf96b65d63f04dde59` | `853b4822fe2d25ea37ceb70bac81023f659c40e59ac0248d4d8dcd73f6ae3fda` | 52 | 0.0 |
| [36358271998](https://github.com/pvd232/rico-rebuild/actions/runs/36358271998) | `f841201dd0168055c3451fc1b2cfd5ae589177e7` | `e5bcbd1e74faef697ee6fdaef653b2d5c6742ebbc286a4aaeae537c4d2e0c78b` | 30 | 0.0 |

Every checkpoint, similarity head, source/projection input and HOLD prediction hash is in [all_arm_accounting.json](../../../archive/reports/direct_mil_gap/fusion_closeout/all_arm_accounting.json). Original run receipts, protocol/selection records, source hashes and verification files are under [fusion_closeout/](../../../archive/reports/direct_mil_gap/fusion_closeout). The diagnostic manifest is [direct_mil_fusion_closeout_investigation_2026-09-27.json](../../../archive/configs/direct_mil_fusion_closeout_investigation_2026-09-27.json).

The implementation and all results are retained for review. **No new production model is promoted.** The [previous frozen candidate](../../../archive/configs/frozen_direct_mil_ppi_only_source_candidate_2026-09-27.json) remains unchanged, with configuration SHA256 `2e82bcd35993688671e2a5d564000987ee8af0c51e78e9672b748b553fd9dcc9`. The separate [Family64+PPI112 fallback](TEACHER_CHECKPOINT_RESULTS.md) remains available with its existing qualifications. There is no claim that this tranche achieved a coherent new identity at0.59, completed the pending identifier repairs, or ruled out every possible learned-embedding approach.
