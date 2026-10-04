# Final tweak completed: calibration does not recover additive gains

No missing neural mechanism or new implementation defect was identified in the
audit. Two explicit integration choices remain untested: the biological H head
retains3x student LR while the shared W uses0.03x, and the merged teacher uses
B's15 epochs versus the aligned baseline's25. These are hypotheses for tuning,
not established causes. The user designated this as the final tweak, so neither
opens another training run.

The final tested lever was response/control-shift balance. Gains0.8,0.9,1.0,1.1,
1.2 were applied to saved predictions with fixed ridge10000 shifts, unchanged
decoder/populations/axes, and no retraining. The same grid calibrated the baseline
and both saved graph-package checkpoints. Gains and package epoch were selected
using TUNE only and frozen before scoring HOLD.

| Model and gain | TUNE PD | HOLD PD |
|---|---:|---:|
| Established baseline16, gain1.0 |0.366347762|0.589589618|
| TUNE-selected baseline16, gain0.9 |**0.366426016**|0.589542272|
| Graph package16, gain1.0 |0.365847861|0.589865710|
| TUNE-selected graph package16, gain0.8 |0.366069799|0.589732573|
| Graph package32, gain1.0 |0.365606191|0.589748678|
| TUNE-selected graph package32, gain0.8 |0.365809478|0.589602256|

For the16-epoch merged model, calibration improves TUNE by0.000221938 but lowers
HOLD by0.000133137. The equally calibrated baseline remains ahead on TUNE by
0.000356217. The merged candidate is ahead on HOLD by0.000190301, which does not
reverse the predeclared TUNE selection. The package's selected gain is at the
grid boundary; the grid is not extended after observing this result.

The final TUNE-selected configuration is the existing baseline architecture at
gain0.9, HOLD0.589542272. This is not evidence of a meaningful production gain;
the established production pointer remains unchanged. The best measured merged
checkpoint remains the uncalibrated16-epoch model at HOLD0.589865710, but it is a
single-seed development result and not the TUNE-selected winner. No claim of
additive recovery or new SOTA is supported.

## Receipts and stopping decision

Run [36540270816](https://github.com/pvd232/rico-rebuild/actions/runs/36540270816)
completed successfully on the L4, source98dfa75. All gain1 predictions reproduce
their saved source tensors exactly. A fresh process replays all15 gain scores
and selected predictions exactly, verifies immutable source hashes, and checks
the frozen TUNE selection. No model or response basis was fitted in this run.

Viper verified13 files,23583113 bytes, revision
342910c0f40e0162a91adfcc89e9f35e1f6b64ba258973f8959d38bd827e92c0.
Source neural checkpoints remain in revision
d142c7ffd42023d5df73ca3dc6c493c3a6aa74e6680983cc45e5604ed4aecd7f.
Raw results, selection and verification are under
[`runs/36540270816/`](../../../reports/direct_mil_integration_staged/runs/36540270816).

Stop after this final bounded calibration. No additional experiment is queued.
Retain the established baseline; preserve the integrated model as a documented
experimental candidate. Multi-seed generalization has not been established.
