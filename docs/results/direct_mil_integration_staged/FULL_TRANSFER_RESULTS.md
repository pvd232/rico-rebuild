# Complete recipe transfer: small positive canonical HOLD signal

The graph contribution becomes positive within the complete transferred recipe.
The total package slightly exceeds the aligned baseline on canonical HOLD, but
TUNE declines. This is one matched teacher/student seed, not confirmation across
seeds, and the production baseline remains unchanged.

Training: [36539353635](https://github.com/pvd232/rico-rebuild/actions/runs/36539353635),
source6bc8d22c00fc359171fd349337d4c50752e2706c, on `mantra-rico-l4`.
See [predeclared protocol](FULL_TRANSFER_PROTOCOL.md). Teacher seed123460;
student seed123460 for both arms. Fresh teacher15, frozen during student training.
Fixed student32 is primary; student16 is diagnostic, not a post-hoc replacement.

| Configuration | Student epoch | TUNE PD | HOLD PD | HOLD vs aligned baseline |
|---|---:|---:|---:|---:|
| Aligned baseline, replayed |16|0.366347762|0.589589618|0.000000000|
| Full recipe, graph off |16|0.366085082|0.589152843|-0.000436775|
| Full recipe, graph+GenePT |16|0.365847861|0.589865710|+0.000276092|
| Full recipe, graph off |32|0.366239043|0.589115518|-0.000474100|
| Full recipe, graph+GenePT |32|0.365606191|0.589748678|+0.000159060|

Within the new recipe, graph+GenePT contributes +0.000712867 HOLD at16 and
**+0.000633160 HOLD at32**. At32 it reduces TUNE by0.000632853 versus graph off,
and by0.000741572 versus the aligned baseline. Student32 does not improve the
graph-on endpoint over16 in this seed. The original isolated graph+GenePT
addition scored0.588619834 HOLD under the previous teacher/scorer/training.

## What this establishes

The negative isolated graph result was conditional on its training context.
The complete transferred package recovers a small positive HOLD signal, far
short of the historical branch's full gain or additive target. The comparison
does not attribute the recovery separately to FiLM, Control64, anchoring,
withholding, VarPro, scorer geometry or learning-rate schedule. TUNE decline and
single-seed scope prevent a claim of established overall improvement.

All source mechanisms are present: full-identity+C64 FiLM before attention;
FIT response-SVD128 fading anchor; original spectral graph and unknown-node
GenePT; shared learned scorer with0.03x matrix and0.1x temperature rates;
coherent20% donor withholding;32 epochs with decay; exact ridge0.01 affine
reconstruction auxiliary. The existing aligned data/normalization/response
frame and readout are retained. Integration adaptations are explicit in the
protocol: full176 instead of Family64 alone, and A's trainable H176->64 in the
shared scorer with its existing regularization and relative learning rate.

## Verification and recovery

Preflight passed exact graph-on/off initial prediction parity, zero-FiLM teacher
parity, original unmasked graph parity, hidden-donor graph/retrieval mutation
invariance, and exact VarPro envelope-gradient agreement. The286 hidden donors
include every current minibatch query. Gradients reach Control64, interaction112,
FiLM gamma, message passing, GenePT, graph input, H, shared W and temperature.

All four saved student checkpoints and the trained teacher keys replayed exactly.
The initial job then stopped at the final source inventory because
`normalization_contract.json` had not been copied into its output directory.
The original source metadata was restored, all source hashes rechecked, and the
existing outputs verified/published without retraining or changing predictions.
The original executed training source is retained alongside the recovery verifier.
Recovery verification: [36539661901](https://github.com/pvd232/rico-rebuild/actions/runs/36539661901),
source208d725 (only metadata copying and recovery workflow changed).

Raw metrics and verification receipts are under
[`runs/36539353635/`](../../../reports/direct_mil_integration_staged/runs/36539353635). The Viper reference there identifies the
complete numerical artifacts. Fitting uses FIT only; HOLD is a development
endpoint. No serving pointer or frozen candidate was promoted.
