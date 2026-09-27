# Remaining historical teacher contract: bounded restoration

The completed seven-arm cross-fitted calibration screen is documented in CROSSFIT_RESULTS.md. The first eight teacher mechanism probes and their seed confirmations are in TEACHER_PROBE_RESULTS.md. They did not complete the historical input/training reconstruction.

The immutable root for this continuation is the promoted response210 teacher, student epoch16: canonical TUNE0.3671113180542514, HOLD0.5893032106354843; three-seed mean TUNE0.36668284535305545, HOLD0.5889724652798266. Use its pinned checkpoint directly and require exact prediction replay before interventions.

## Historical evidence

The resolved `v1951_direct_mil_causal_reconstruction/specs/resolved/transformed_training_memory.yaml` specifies teacher48, additive four-head self-attention, hidden256/identity128, 192 cells per perturbation, batch128, learning rate0.001, AdamW weight decay0.0001, clip5, raw coefficient MSE plus gene MSE (both weight1), and coefficient-correlation weight0. The shared teacher state was reused downstream. The prior port's loss statement was correct, but its current response64/Family64 inputs did not reproduce the historical input contract.

Core83 originally concatenated control19 and64 centered control-coefficient SVD scores. Its FIT+TUNE preprocessing is replaced here by FIT-only fitting. The original response block is raw hard16 plus rotated semantic16 plus rotated spectral8. Inspection of the selected archived block contract shows that `semantic_default` is one-hot (exactly one nonzero per row), despite its soft-semantic name. Its selected graph recipe is usage correlation after varimax, with zero family-graph mixing. The modern source already contains that historical graph/rotation implementation.

## Legal reconstruction

- Keep all existing cluster-control predictions, cell control states, matched-control anchors, response decoder/targets, student descriptor, donor memory, scorer and gene shift frozen.
- Project the existing FIT matched-control means into the current210-D response coefficient basis; fit a centered, standardized64-D control-coefficient SVD on FIT alone. This is a privileged teacher input, not a replacement control predictor.
- Rebuild the usage/varimax response block on the current FIT-only decoder and FIT coefficient rows. Preserve the archived raw-hard16 versus rotated-semantic16/spectral8 application. Do not rotate the response basis used by the student, memory or decoder.
- The legal conditioning counterpart has124 columns: existing predicted control20 + FIT control-tail64 + FIT response40. The old19-D control state is not recreated or obtained by truncating current20-D predictions. No TUNE/HOLD teacher embedding is fitted from observed response cells.
- Recover raw cell coefficients from all210 orthogonal coordinates of the promoted bags, with measured orthogonality and complete round-trip checks. This is an invertible coordinate change with recorded floating-point error, not inversion of the lossy64-D projection. Preserve cell IDs/masks. Reuse the already pinned matching cell-control20 rows.
- Historical bag normalization uses all sampled FIT positions, including masked padding. The raw230-D bag concatenates response210 and the unchanged cell-control20.

## Six single-factor tests

All use the promoted current teacher/student recipe except the named intervention. Student16 and seed123460 stay fixed.

| Arm | Only intervention |
|---|---|
| control_tail64 | Append privileged FIT control-tail64 to the Family64 teacher query |
| response40 | Append reconstructed FIT response40 to the Family64 teacher query |
| cell_control20 | Append the frozen cell-control20 block to the current response210 bags |
| raw_coefficient_bag | Raw210 coefficient coordinates and historical sampled-FIT normalization |
| historical_objective10 | Raw coefficient MSE + gene MSE, teacher10 |
| current_objective48 | Current objective, extend teacher10 to48; require parameter parity with the pinned teacher at epoch10 |

Record the entire canonical TUNE ranking and HOLD prediction hashes before scoring every arm. No minimum-effect threshold: a positive TUNE gain is positive.

## Three declared coupled tests after the single-factor screen

These are contract-dependency tests, not a combinatorial hyperparameter sweep:

1. Historical objective at48 epochs on the promoted current inputs, separating objective×duration from either individual effect.
2. Historical raw230 bags plus reconstructed core84+response40 query under the current10-epoch objective, measuring the coupled input contract.
3. Those reconstructed inputs plus historical objective at48 epochs, completing the strict current-input historical teacher recipe.

Keep current deterministic constructor seeding and batch RNG across comparisons; do not reintroduce the old constructor bug or choose a lucky teacher seed. Historical privileged-TUNE teacher checkpoint selection is replaced by fixed endpoints evaluated through deployable-student TUNE. This is a strict reconstruction of the historical input/objective/duration recipe, not byte-identical historical training or historical-data reuse.

After these fixed arms, confirm only the best TUNE-positive candidate on student seeds123461/123462 with its exact teacher frozen. Do not widen a negative branch. Report all HOLD scores, including negative arms. Three seeds refer to student initialization only, not independent teacher fits.

Every numerical phase runs in GitHub Actions on mantra-rico-l4. FIT-only fitting=yes; FIT+TUNE refit=no; no HOLD responses enter fitting; freeze predictions before new-arm HOLD scoring. Keep source/Actions/Viper references, input and checkpoint hashes, per-term losses, identity/alignment and donor diagnostics. Preserve the old and adopted evaluation-truth scores separately.

## Final constructor diagnostic

After the nine fixed arms, the full coupled recipe was negative. Final implementation review identified a remaining deliberate difference: those comparisons shared the modern constructor and batch RNG. One additional diagnostic uses the historical cell-first constructor with all input columns randomly initialized under a clean seed123460, and the recorded historical batch seed123460. It uses the same reconstructed raw230/core124 inputs, historical loss and48 epochs. This closes the constructor/RNG explanation for the failed full-contract arm; it does not reproduce the student constructor-seeding bug. It was added after the original screen, not retroactively described as one of its nine predeclared arms. No further constructor grid is authorized by this protocol.
