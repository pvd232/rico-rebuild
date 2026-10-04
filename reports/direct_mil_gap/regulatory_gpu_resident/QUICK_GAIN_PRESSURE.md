# Bounded gain-pressure diagnostic

The user rejected the 11–13-minute-per-arm training duration. Workflow 36686729576 was cancelled after its successful preflight and before any training epoch. No matched retraining or trained shuffled control completed. The replacement checkpoint-only probe ran for 29.35 seconds under an OS-enforced 90-second timeout. All model parameters were restored exactly after the virtual update.

This probe used the original seed123460, epoch16 alignment-on regulatory checkpoint, its saved AdamW state, one predetermined FIT128 minibatch, training identity augmentation and donor withholding, and the full1703 FIT reconstruction loss. Only the first-layer region self-map and final cis value-map were allowed to move in the virtual update. Their Adam updates use the same full-gradient clipping factor they would receive in a full-model update. Other parameters retained their exact values. Saved checkpoint files were never changed.

Positive pressure below means ordinary gradient descent would locally increase the log of the largest singular gain of the product of the two maps. These are signed directional derivatives of the weighted objective terms. Adam momentum and preconditioning are assessed separately through the actual virtual update.

| Weighted training term | Pressure toward larger composed gain |
| --- | ---: |
| Coefficient MSE | +0.000000491 |
| Gene Pearson | -0.000016119 |
| Teacher alignment | +0.000025782 |
| Full FIT reconstruction | +0.000002384 |
| Metric regularization | 0 |
| Total | +0.000012539 |

Teacher alignment supplies the largest positive pressure in this minibatch, about 1.60 times the opposing gene-Pearson pressure. Reconstruction adds a smaller positive component. This directly measures a local objective conflict at the final checkpoint; it does not recover the optimization history or establish that the same balance held throughout training.

The virtual maps-only AdamW update increased the composed maximum gain from 8.832587 to 8.846625 (+0.159%). The full gradient norm was0.171607, so clipping was inactive.

| Readout | Original | After virtual update | Change |
| --- | ---: | ---: | ---: |
| FIT ordinary LOO, calibrated | 0.429102816 | 0.429104200 | +0.000001385 |
| TUNE | 0.662339774 | 0.662341006 | +0.000001232 |
| HOLD | 0.618187951 | 0.618185519 | -0.000002432 |

These small score changes are diagnostic, with no statistical significance claim. The update changes matrix direction as well as amplitude; its response-score effect cannot be attributed exclusively to gain.

Separate derivatives under the evaluated readout also favor increasing gain: +0.000022898 on FIT128 and +0.000095024 on TUNE82. These use ordinary donor exclusion, no identity augmentation or random withholding, and the calibrated gain2/temperature0.975/ridge100 readout. All those differences apply together, so the sign change versus the training gene-Pearson term cannot be assigned to calibration alone. TUNE derivatives were diagnostic only and were never used to update parameters. HOLD derivatives were not computed.

The results support a local conflict between teacher alignment and the training response objective. The evaluated FIT/TUNE derivatives show that eliminating alignment alone would leave another incentive for amplification. A single endpoint probe cannot decide between training-regime mismatch, distribution differences and inadequate regulatory representations. The earlier alignment-off result also remains negative.

Verification: `tests/test_regulatory_gain_control.py` checks the signed composed-gain derivative against finite differences, projection bounds, preservation of sub-bound singular values and RNG invariance. Together with resident execution tests, 10 tests passed. The cancelled workflow's real-checkpoint preflight also passed reference/resident gradient and query parity, source decomposition, evidence-shuffle reconstruction and restoration. Its receipt is saved as `gain_study_preflight.json`.

Raw results: `quick_gain_pressure.json`. Reproduction: `tools/probe_regulatory_gain_pressure.py --out <fresh-directory>` with the recorded L4 runtime and a90-second process timeout. Source and checkpoint hashes are recorded in the JSON. The longer training implementation remains available in the repository; no training is queued.
