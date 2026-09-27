# Restored treated population: response-only tranche

Authorized by the user on 2026-09-26 America/New_York. All numerical execution is through GitHub Actions on `mantra-rico-l4-regular-2`, NVIDIA L4. No local experiment is permitted.

The immutable starting model is aligned_legacy seed123460 epoch16, plus the already selected gene-shift ridge alpha10000. Its original checkpoint hash is `3a64a2580ed159a0297767a509cf985fa16bfc54c81d4feeda42cbf8e2afb8e1`. Its primary HOLD is **0.5851968170946921**, TUNE **0.36311692475205953**, on historical treated cells/current controls. Historical final predictions score **0.6084864347447181** on this same population. The remaining gap is 0.023289617650026. The original frozen 0.574751 result is replayed as a separate prior gate, never overwritten.

## What stays fixed

Family64 and PPI112 arrays, separate Family64 similarity, teacher keys, all 1427 donor identities, student architecture, initialization/RNG, optimizer/loss, training and inference scorer, and fixed epoch16. Existing ctrl19/control20, cluster probabilities and decoder, matched-control means, gene-shift training targets, and the already fitted alpha10000 gene-shift regression remain fixed. No control predictor, control program, cell-state projection, transport matching, or descriptor is rebuilt. No calibration or route features are added.

## Response construction

The exact current producer metadata is copied from the existing `strict_fit_only_1500` source. Its decoder is FIT-only rank210 signed SVD, coefficient threshold0.15, decoder ridge0.001; the coordinate projection centers decoder columns over genes and uses ridge0.001. These settings are preserved. This is the existing signed-SVD/ridge construction, not a replacement with a new PCA or coefficient method.

The audited perturbation means provide the historical-minus-current treated expression difference. Add this difference to each current matched residual while retaining its matched-control mean. Thus controls cannot account for this intervention. Check the resulting residual plus the unchanged observed gene-shift target against the authorized global-control truth to atol2e-6.

Projection is linear, so projecting a perturbation mean is mathematically equivalent to averaging its cell projections. For current-basis arms, use archived coefficients plus the projected treated-mean difference. This makes a zero population change an exact coefficient no-op and avoids introducing cell-aggregation rounding into the baseline. Check direct projection of the old residual against the archived coefficient means with atol/rtol5e-5 and report its numerical difference.

Reproduce the current decoder with the same FIT-only builder before fitting the historical-population decoder. SVD sign/permutation differences are allowed only for the reproduction diagnostic, with aligned relative Frobenius error below0.001. No alignment is used to alter the new fitted decoder. Rebuilding uses restored FIT residuals only; TUNE is projected without fitting. The paired decoder must accompany its new coordinate values.

## Predeclared seven arms

| Arm | Basis | Inference and training donor values | Student training targets | Student |
|---|---|---|---|---|
| CURRENT | frozen | current | current | exact frozen checkpoint |
| donors_restored_frozen_student | frozen | restored | no retraining | exact frozen checkpoint |
| targets_restored | frozen | current | restored | same seed,16 epochs |
| donors_restored_retrained | frozen | restored | current | same seed,16 epochs |
| donors_targets_restored | frozen | restored | restored | same seed,16 epochs |
| rebuilt_basis_frozen_student | refit on restored FIT | restored in new basis | no retraining | exact frozen checkpoint |
| rebuilt_basis_retrained | refit on restored FIT | restored in new basis | restored in new basis | same seed,16 epochs |

The four trained states CURRENT/targets_restored/donors_restored_retrained/donors_targets_restored form a 2x2 intervention on donor population and supervised targets. A no-change training-loop verification must reproduce the frozen checkpoint parameters to1e-7 before retrained arms run; the verified immutable checkpoint remains the baseline. The frozen-student donor arm separately measures the inference-only value replacement. The two rebuilt-basis arms measure the necessary decoder/coordinate dependency after the population substitutions; these are explicitly combined components, not attributed to donor values alone. All combinations are declared before new HOLD evaluation.

## Selection, legality and reporting

One canonical seed and fixed epoch16; no hyperparameter or duration sweep. Rank configurations by primary TUNE PearsonDelta, with declaration order breaking ties. Freeze all model and prediction hashes and the complete TUNE ranking before opening HOLD truth. Report primary Step02/Step03 HOLD for every arm, plus identical predictions scored against original current truth for continuity. Step03 equals Step02 because no calibration is added. Do not subtract a current-truth baseline from a mixed-population score.

Report FIT/TUNE coefficient row correlation against both the arm's targets and restored-population targets, per-term FIT/TUNE losses each epoch, FIT teacher alignment, both Family64 and student-query stable rank/pair cosine, query-only HOLD, entropy/effective support, donor concentration and family/response logits. Frozen teacher data contain FIT keys only: TUNE identity loss and total loss are unavailable, never invented. Self-donor masking does not make supervised FIT queries out-of-fold.

FIT fitting only; TUNE selection only; no FIT+TUNE refit. A separate data-only preparation process copies already frozen labels and extracts FIT/TUNE treated-mean changes. Prior baseline HOLD replay is a declared gate exception; new-arm HOLD truth is inaccessible to the fitting logic until all arms are frozen. Record every input/checkpoint/prediction hash, source commit, Actions run, and verified ViperCloud revision. Fresh-process prediction replay must be byte-identical across FIT/TUNE/HOLD.

## Implementation review before execution

- Confirmed current source metadata binds the rank210 decoder to FIT1427 only; the coordinate metadata lists FIT/TUNE because both are projected, not because the decoder is fitted on both.
- Reused the existing response builder and canonical training loss, constructor, fused AdamW and batch RNG. Added no-change decoder and training-loop gates.
- Kept all control artifacts read-only; the change in treated means cannot refit transport or gene shift.
- Preserved original archived coefficients for baseline and population differences in the old basis. A newly fitted decoder always travels with newly encoded values.
- Declared the small interaction set before HOLD; no descriptor or teacher reconstruction is hidden inside these arms.
- Syntax validation is local only. All numerical parity checks and experiments execute on the authorized Actions runner.

## Three-seed confirmation, declared after the canonical screen

Canonical run36291627460 completed successfully with a TUNE improvement. Confirm the unchanged baseline, the rebuilt-basis frozen student, and the rebuilt-basis retrained student at seeds123461/123462, reusing seed123460 results. These two response recipes are the canonical TUNE leaders and differ only in whether the student is relearned. Keep all response arrays and hyperparameters fixed; do not rebuild the SVD for each student seed. Independently verify no-change training parity against each original frozen seed checkpoint. Select among this declared set by mean TUNE across all three seeds, freeze the ranking and prediction hashes, then evaluate additional-seed HOLD. No new parameter search and no descriptor or control fitting is permitted. This follow-up is a robustness comparison, not a new single-factor discovery sweep.
