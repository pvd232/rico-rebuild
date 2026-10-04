# Current-input calibration and control reconstruction

Authorized 2026-09-26: implement historical calibration/control ideas with current inputs and FIT-only learning. Use the user's chosen population: historical treated cells and current controls. The original CURRENT model remains hash-pinned and unchanged. No MIL retraining, teacher change, response-basis change or descriptor swap occurs.

## Population and process boundary

The data-only `labels` process splits the previously verified reconstructed means into independent FIT, TUNE and HOLD label files. It has no model access and computes no scores. The HOLD labels must exactly equal the audit's already recorded historical-treated/current-controls target. The primary frozen baseline is 0.5841139580122524 HOLD; the corresponding historical reference is 0.6084864347447181. Original-current-truth HOLD is also reported for each arm.

The fitting process opens FIT/TUNE label files only. The explicit initial baseline replay is a prior gate over already frozen results. New-arm HOLD evaluation follows a persisted TUNE ranking and prediction hashes. New fits use FIT only; TUNE selects penalties/arms; there is no FIT+TUNE refit. Existing current feature/memory generation stays frozen, so this is a readout adaptation to the new population, not full upstream retraining on restored treated cells.

## Seven arms

1. CURRENT: exact epoch-16 frozen checkpoint, current shift/readout.
2. Current-control shift retuned: current predicted control20, ridge penalty selected on new TUNE truth.
3. Direct-control ridge: FIT Family64-to-observed-control20 ridge, then FIT observed-control20-to-gene-shift ridge.
4. Current MIL plus calibration without routes.
5. Current MIL plus calibration with reconstructed route16.
6. Direct-control ridge plus calibration without routes.
7. Direct-control ridge plus calibration with reconstructed route16.

Control-predictor penalties are 0.1, 1, 10, 100, 1000, 10000, 100000, selected by observed TUNE control20 MSE. Shift penalties use the same grid, selected by TUNE gene-space Pearson delta. All control inputs used by the readout are predictions on FIT/TUNE/HOLD. Observed FIT controls appear only as regression training inputs/targets. Observed TUNE controls score candidate control predictors only. No observed HOLD control/response is used in prediction.

Calibration settings are fixed before results: ridge 1400; correction shrink 0.58; per-gene slope ridge toward 1 of 10; slope range [0.75, 1.35]. Input standardization uses FIT rows only. The historical algorithm's ridge includes the intercept in the penalty. Current control width is 20, so designs have 231 dimensions without routes and 247 with routes. All residual/slopes fits use the chosen population's FIT truth. The coefficient basis, memory and control-shift training targets remain current.

## Principled route16 reconstruction

The current 210-dimensional response basis remains unrotated. Split its FIT coefficient targets into positive and negative channels (420 total). Construct a centered channel-correlation graph using only the 1,427 FIT rows, map correlations to nonnegative affinities via (1+corr)/2, and use deterministic spectral clustering into 16 groups (seed 123460, 64 k-means starts). This follows the historical usage-graph mechanism but uses no archived learned arrays, no varimax, no family-blend sweep and no TUNE rows.

A route vector is the proportion of a prediction's signed program magnitude assigned to each group. Weight magnitudes by decoder-column norms so reciprocal coefficient/decoder rescaling does not change occupancy. A FIT-constant channel has no learned coactivation; assign it to the nearest group using signed current decoder loadings. Save active-channel counts, fallback counts and membership. These are empirical response-pattern groups, not named biological pathways. The same map is applied to all predicted splits and query-only predictions.

## Review and limits

The comparison with/without routes changes precisely those 16 features at fixed calibration settings. The current-control retuning arm separates ridge selection from the new direct control predictor. The direct-control pair makes the control/calibration interaction visible. FIT retrieval excludes self donors, but the frozen student's FIT identities are supervised, not out-of-fold; a good FIT calibration loss alone is insufficient. TUNE remains the selection criterion.

Verification gates: original three-seed replay; exact current coefficient/shift parity; exact audited new-population baseline; disjoint perturbation IDs; finite normalized route occupancies; fresh-process replay of saved control, shift, route and calibration states on every split; unchanged frozen checkpoint hash. All source/input/model/prediction hashes and per-arm diagnostics are saved. ViperCloud publication verifies every file.

No performance claims are made by this protocol. It is committed before the new panel executes.
