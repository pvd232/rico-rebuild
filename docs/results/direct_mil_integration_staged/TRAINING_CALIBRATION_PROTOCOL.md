# Direct calibration of the two remaining training choices

The user explicitly requested calibration of biological-projection learning
rate and teacher duration, superseding the previous stopping decision for this
bounded experiment. No response-gain calibration is repeated.

Use one teacher seed123460 and student seed123460. Cross teacher epochs15/25
with H176->64 LR multipliers3,0.3,0.03: six configurations. Record fixed student
epochs16/32 for all. Choose the highest TUNE score over this predeclared grid,
freeze the selection, then score/report all HOLD outcomes. Also report the
best TUNE configuration at fixed32. This is a one-seed diagnostic, not a claim
of confirmation across seeds.

The existing15-epoch teacher is reused. Its checkpoint lacks optimizer state,
so reproduce its exact15-epoch trajectory, verify every state tensor and key,
then continue the same optimizer through25. Preserve the response anchor fade
through15 and hold its terminal0.1 weight through25; do not extrapolate the
linear schedule to negative weights or change its earlier trajectory.

Only teacher duration and H learning-rate multiplier vary. W stays0.03x,
temperature0.1x; all existing loss terms, regularization, donor withholding,
graph/GenePT, biological identity, cell normalization, data populations, response
frame, shift ridge10000, gain1 and student learning-rate decay remain fixed.
H remains trainable in every arm. Mini-batch and withholding streams match.

Reproduce the15-epoch/3x control training against the saved complete-transfer
checkpoints, requiring exact model, optimizer and prediction parity at16/32.
This tests the new training loop before interpreting the other rates. Reuse
cached, hash-verified upstream artifacts instead of rebuilding them. A fresh
process must replay all12 saved checkpoints and the25-epoch teacher keys.
Publish source, all outcomes, optimizer states and verification receipts.

Source numerical inputs: full-transfer run36539353635, verified/published by
36539661901, Viper revisiond142c7ffd42023d5df73ca3dc6c493c3a6aa74e6680983cc45e5604ed4aecd7f.
Fitting uses FIT only; TUNE chooses the configuration/checkpoint; HOLD is an
already-used development endpoint. No automatic serving pointer promotion or
adaptive extension of this grid follows.
