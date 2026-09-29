# Full MIL response-population alignment, frozen control branch

The response-only population panel retained old Family64 and teacher representations. Its frozen student is a diagnostic reference, not the requested rebuilt production candidate. This tranche retrains the response-dependent MIL path against historical FIT treated cells and retains the adopted current control population and predictions.

## Dependency closure

| Component | Action |
|---|---|
| 210-D response basis, decoder, FIT donor coefficients, FIT training targets | Reuse exact hash-pinned deterministic rebuild from run 36291627460, response_targets SHA256 5f4218035d4034dae0ee5b2971b2d911201ffe27fddbf5dffa5c0e0edb7d2cdd |
| Family64 centered, whitened response SVD64 | Refit on rebuilt FIT coefficients |
| Family64 grouped ridge | Refit same four current source blocks, preprocessing, penalties and scale; no historical descriptor recipe substitution |
| Appended PPI112 | Preserve exact external-only array |
| Family similarity | Use rebuilt Family64, independently from retained control predictor inputs |
| Teacher uncentered response SVD64 and column scaling | Refit on rebuilt FIT coefficients; retain existing uncentered decoder-ridge projection method |
| FIT teacher cell bags | Restore all 202,537 eligible FIT treated cells before deterministic maximum-192 bag sampling |
| Privileged teacher | Retrain current topology and objective for a predeclared 40 epochs; fixed endpoint, no FIT-score checkpoint selection |
| Student | Fresh deterministic initialization; current aligned training/inference scorer and loss; three seeds, epochs 8/16/32/48/64/80/96 |
| Control programs, cluster predictor, ctrl19/control20 predictions, their original Family64 input branch | Frozen by user instruction |
| Matched-control perturbation means and alpha10000 gene-shift regression | Frozen by user instruction |
| Additional Step03 calibration | None; previous current-input reconstruction did not improve TUNE |

The two response SVD64 constructions are distinct: Family64 uses centered whitened coefficient targets; the teacher uses uncentered coefficient SVD64. Neither is the frozen control program bank.

## Restored teacher cells under the frozen control contract

Apply the existing 20-component control program bank, using the original 1500-iteration NNLS projection, to the 5,386 restored-only FIT cells. Reuse archived state coefficients for shared cells and all current controls. No control programs or control predictor parameters are learned again.

Recompute original unbalanced Sinkhorn matching on the restored FIT cells with the same control bank and constants. For perturbation p, let b_i be the new cell control barycenter and m_p the frozen matched-control mean. Use b_i* = b_i + m_p - mean_i(b_i). Teacher residuals are x_i - b_i*. Consequently the residual mean equals restored treated mean minus the frozen matched-control mean, exactly the approved response-target definition up to floating-point error.

This is an explicit constrained reconstruction, not an assertion that newly computed unconstrained OT yields the same mean. Record the size of the anchoring correction. Check the old-population projected OT means against archived matched means for every FIT perturbation, and check restored residual means against rebuilt targets before teacher training. A fully refreshed control-matching/shift system is outside this tranche.

## Bounded comparisons and selection

Replay the original immutable baseline and response-only candidate first. At canonical seed, reproduce response-only retraining at epoch16; then evaluate rebuilt Family64 with old teacher at epoch16 and the complete rebuild. The complete rebuild runs all three original seeds with the seven predeclared checkpoints. Select its epoch by mean TUNE Pearson Delta across those seeds, never HOLD. The frozen baseline and partial rebuild are comparators, not eligible fully aligned deployment candidates. Report if the full rebuild loses to a comparator on TUNE.

Teacher training uses the original 40-epoch budget as a fixed endpoint. This avoids selecting a checkpoint on FIT loss or fitting a TUNE teacher. The original teacher's FIT-LOO selection policy is not repeated. Report FIT loss terms independently; TUNE teacher identity loss is unavailable because no privileged TUNE cell embedding is built.

Raw response expression read by the builder is FIT only. The historical H5AD download is opaque until FIT rows are selected. TUNE labels are used for diagnostics and checkpoint selection only; no FIT+TUNE refit. HOLD labels enter only a separate evaluation process after all predictions and TUNE rankings have been persisted. The already published immutable baseline replay is the sole pre-existing HOLD exception.

Record source commit, Actions run ID, input hashes, teacher/student hashes, selected epoch, prediction hashes and Viper receipt. Require fresh-process byte parity of teacher keys and all saved predictions. All numerical execution occurs in GitHub Actions on mantra-rico-l4-regular-2.


## Recovery from metadata serialization failure

Run 36295964634 completed baseline replay, exact Family64 parity, and the full FIT response64/cell-matching reconstruction. Old OT projected means differed by at most 5.7220458984375e-6 and restored target means by 3.680586814880371e-6. It stopped before teacher training because two pandas string axes were saved as NumPy object arrays and the strict loader rejected them.

The continuation pins the completed Family64 and bag artifact hashes, converts only those two known string axes to Unicode, verifies all numerical arrays are byte-identical, and reruns baseline replay. No numerical reconstruction is repeated or approximated. The continuation's provenance records both the builder commit/run and training commit/run. The original `prepare` and `build` entry points remain available for an entirely fresh reconstruction; future builds write the corrected Unicode axes directly.
