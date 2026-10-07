# FIT-only current-input readout results

**The adopted configuration preserves the existing cluster control-state predictor and retunes only the gene-shift ridge to alpha 10000.** It reaches **0.585196817 HOLD**, versus **0.584113958** for the unchanged current model on the user-selected population: historical treated cells and current controls. The canonical-seed gain is **+0.001082859**; TUNE improves from **0.362850787** to **0.363116925**. Historical-style calibration loses TUNE and HOLD with current inputs. Rebuilding all 16 route features does not rescue it.

The unrestricted seven-arm panel originally selected direct control ridge by TUNE (0.363372363). After reviewing the results, the user required preservation of the existing cluster predictor. The adopted arm is the TUNE-selected shift penalty within that pipeline, not the unrestricted panel winner. The original TUNE freeze and all measurements remain unchanged. This panel did not compare control-state accuracy of the cluster predictor against direct ridge; downstream gene PD does not establish their relative control-state accuracy.

Executed on the NVIDIA L4 through [Actions run 36280677658](https://github.com/pvd232/rico-rebuild/actions/runs/36280677658), commit `bffc447afa67d652189461c5a347297726039889`. No MIL retraining or local experiment occurred. The [protocol](CURRENT_READOUT_PROTOCOL.md) was committed before execution.

**Response-population follow-up:** retaining the cluster predictor and retuned shift, rebuilding only the FIT response basis and donor values raises canonical HOLD to **0.587778635**; three-seed mean HOLD is **0.587511881**, a paired gain of **+0.002492376**. Mean TUNE selects the original student checkpoint over retraining. Family64, PPI112, teacher keys and ctrl19 remain fixed. See [the seven-arm decomposition and three-seed confirmation](RESPONSE_POPULATION_RESULTS.md).

## All seven arms

Primary TUNE and HOLD use the same authorized population definition. The last column scores the identical predictions against the original current truth for continuity; selection uses primary TUNE only. Calibration fits the new population's FIT targets. Upstream coefficient targets, response basis, descriptors, teacher, memory and control-shift training targets remain frozen current inputs.

| Arm | TUNE PD | Step02 HOLD | Step03 HOLD | Delta vs baseline | Original-truth HOLD |
|---|---:|---:|---:|---:|---:|
| CURRENT | 0.362850787 | 0.584113958 | 0.584113958 | +0.000000000 | 0.574751385 |
| current_control_shift_retuned | 0.363116925 | 0.585196817 | 0.585196817 | +0.001082859 | 0.575580447 |
| direct_control_ridge | 0.363372363 | 0.584815913 | 0.584815913 | +0.000701955 | 0.575406102 |
| calibration_no_routes | 0.358896623 | 0.584113958 | 0.576720321 | -0.007393637 | 0.568122734 |
| calibration_routes16 | 0.358952557 | 0.584113958 | 0.576319816 | -0.007794142 | 0.567785265 |
| direct_control_calibration_no_routes | 0.362681737 | 0.584815913 | 0.581835314 | -0.002278644 | 0.572676535 |
| direct_control_calibration_routes16 | 0.362642948 | 0.584815913 | 0.581354601 | -0.002759357 | 0.572235598 |

## Interpretation

- **Direct control ridge:** Family64 predicts current control20 using ridge alpha 100, selected by TUNE control-state MSE. A second ridge maps control20 to the current gene-shift targets, with alpha 1000 selected by TUNE gene-space PD. Both regressions fit FIT only; TUNE and HOLD use identical predicted-control routes.
- **Retuning the existing shift:** alpha 1000 to 10000 raises TUNE to 0.363116925 and HOLD to 0.585196817 while retaining exactly the existing cluster-based predicted controls. This is the adopted configuration under the subsequent user constraint. The unrestricted TUNE winner remains direct ridge in the original experiment record.
- **Calibration:** fixed historical settings (alpha 1400, shrink 0.58, slope ridge 10, clipping [0.75,1.35]) do not transfer successfully. The uncalibrated baseline has FIT PD 0.460565417; route-enabled calibration raises FIT to 0.501371244 while reducing TUNE to 0.358952557 and HOLD to 0.576319816. This is consistent with an in-sample correction that fails to generalize; it does not identify the historical gain as leakage.
- **Route16:** group all 420 signed current response programs by their centered usage correlation across 1427 FIT perturbations. Deterministic spectral clustering creates 16 groups containing 19–46 channels. All channels are active; no fallback assignments occur. Inference computes normalized occupancy from predicted coefficients. The current unrotated basis is preserved. No archived learned representation, TUNE observations or HOLD observations enters grouping.
- Adding routes changes HOLD by −0.000400505 with current controls and −0.000480713 with the direct predictor, relative to the respective calibration without routes. There is no positive route signal in this panel.

These findings concern this declared route construction and historical calibration settings. They do not rule out other calibration settings or cross-fitted calibration. FIT retrieval excludes self donors, but the frozen FIT identities are supervised rather than out-of-fold. This is a canonical-seed readout experiment, not full upstream retraining on restored treated cells and not a three-seed robustness result.

## Verification and provenance

All three original checkpoints replay with maximum error 0.0. The newly chosen population's baseline reproduces the previously audited 0.5841139580122524 exactly. A separate process reloads every saved control predictor, gene-shift model, route map, standardized design and calibration model; all 21 arm/split checks have maximum error **0.0**.

Every new fit uses FIT only. TUNE selects control/shift penalties and the final arm; there is no FIT+TUNE refit. The data-only process materializes the immutable evaluation labels separately. The fitting worker freezes all prediction hashes and the complete TUNE ranking before reading new-arm HOLD truth. Historical model features are not used.

ViperCloud revision **0098625c8af7ea5e68ae8184c3e54b7af4e66a84d6daf957fdbc7bd36e2cde3a** contains **60 verified files, 1,218,486,624 bytes**. All per-arm diagnostics, predictions, model states, inputs and the executed source are retained.

- [Full results and diagnostics](../../../archive/reports/direct_mil_gap/current_readout/current-readout-36280677658-1/results.json)
- [TUNE freeze](../../../archive/reports/direct_mil_gap/current_readout/current-readout-36280677658-1/tune_freeze.json)
- [Route construction diagnostics](../../../archive/reports/direct_mil_gap/current_readout/current-readout-36280677658-1/route_diagnostics.json)
- [Control penalty selection](../../../archive/reports/direct_mil_gap/current_readout/current-readout-36280677658-1/control_selection.json)
- [Replay verification](../../../archive/reports/direct_mil_gap/current_readout/current-readout-36280677658-1/runner_verification.json)
- [ViperCloud receipt](../../../archive/reports/direct_mil_gap/current_readout/current-readout-36280677658-1/cloud_results.ref.json)
- [Separately pinned selected candidate](../../../archive/configs/frozen_direct_mil_current_readout_candidate_2026-09-26.json)

The original 0.574751 checkpoint/configuration is unchanged. The separately pinned adopted candidate preserves the cluster predictor and changes only the final gene-shift penalty from 1000 to 10000. Calibration and routes are excluded. This adoption decision does not change the original experiment selection record or establish a three-seed gain.
