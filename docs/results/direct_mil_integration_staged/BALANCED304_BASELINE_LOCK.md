# Frozen full176 learned-balance baseline

The user approved the verified fresh C student as the go-forward merged Direct-MIL
baseline on September29,2026. This is a checkpoint adoption, without additional
training or changing model weights, inputs, calibration or predictions.

* HOLD PearsonDelta: **0.590142128**.
* TUNE PearsonDelta: **0.366626606**.
* Teacher25, student16, seed123460; all176 biological coordinates retained.
* One FIT-learned Family/interaction amplitude ratio: **8.0714674**;
  apply scaling before biological L2 normalization, then the shared W304 scorer.
* Numerical source: e15640a8c629bb81609fbbe194c0b76f21c80b8f.
* Results source:895dacb3b1def704b1a29eb9357d892512785660.
* L4 run:36550500694; all five experimental checkpoints replayed exactly.

## Training boundary

This is end-to-end student/scorer training from fixed biological features.
The student FFN, graph message/input/mix layers, unknown-node GenePT projection,
shared metric, biological scale ratio and temperature train together from FIT.

The **grouped ridge that produces Family64 remains**. Gene-family, CORUM and GO
features feed a FIT-fitted upstream grouped ridge; its cached output is part of
the fixed176D input. Student gradients do not update that ridge. Interaction112,
teacher25, donor keys/values, control-state prediction, control-to-gene shift,
response basis and decoder also remain fixed during student training.

The removed object was the **separate H176-to64 learned scorer projection** and
its Family-preferring anchor. It was not the upstream grouped ridge.

The training-only VarPro affine reconstruction ridge0.01 also remains. Its exact
optimum is recomputed, and the auxiliary supplies gradients to student queries
using the envelope formulation. It is distinct from the upstream grouped ridge
and is not an inference value head. Teacher and student are not jointly updated.

## Authoritative receipts

* [Go-forward pointer](../../../archive/configs/direct_mil_merged_go_forward.json).
* [Frozen baseline receipt](../../../archive/configs/frozen_direct_mil_balanced304_baseline_2026-09-29.json).
* Frozen receipt SHA256: 0531d3e38bd9997887b02070475fdf567dabceb1210f5a58480b9da688583b87.
* Model SHA256: 2843bd9fcab150b1c21c2daba8142a8a323e3fc5ac1b15640007d4efbe921197.
* [Lock verification](../../../archive/reports/direct_mil_integration_staged/balanced304_baseline_lock.json).
* [Measured results, gradient plots and error profiles](BALANCE_PROBES_RESULTS.md).
* Viper model snapshot:
  dc20f11face6e9e7651dbe0602e401e495cc6bd5e7b99089ae206fe370dc4eeb.

The prior projected baseline and the measured candidate receipt are preserved.
The pointer identifies the research baseline; no running service is deployed by
this lock. HOLD is a development endpoint and this adoption is HOLD-informed.
