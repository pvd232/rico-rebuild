# Final baseline: full240 FiLM with learned C304 scorer

The user explicitly restored and froze the full240 FiLM architecture on
2026-09-29, selecting the formulation associated with the three-student-seed
HOLD mean0.591080484. This supersedes the restricted-FiLM promotion.
The modeling phase is closed; no further training was launched.

| Measure | TUNE PD | HOLD PD |
|---|---:|---:|
| Three student seeds, one fixed teacher |0.366356981|0.591080484|
| Canonical checkpoint, student123460 |0.366626606|0.590142128|

The mean describes separate runs, not an ensemble or a single checkpoint.
The canonical checkpoint stays seed123460; no best-seed selection occurred.
Teacher25 and student16, full240 additive and multiplicative teacher inputs,
learned C304 scoring on all176 biological inputs, graph/GenePT, donor
withholding, VarPro and fixed gain1/shift ridge10000 are preserved.

The canonical standalone catalog bundle is already exported and replay-verified
with maximum error0. Select the frozen_baseline bundle, not the separately
archived TUNE-selected calibration. All prior frozen receipts remain immutable.
The restricted-FiLM checkpoint remains an archived experiment.

[Final freeze decision](../../../archive/configs/direct_mil_full240_final_freeze_2026-09-29.json),
[go-forward pointer](../../../archive/configs/direct_mil_merged_go_forward.json),
[seed validation](BALANCED_VALIDATION_RESULTS.md), and
[bundle receipt](../../../archive/configs/direct_mil_balanced304_inference_bundle_2026-09-29.json).

HOLD remains development evidence. The0.595 goal was not reached. The bundle
is for the pinned catalog; no service deployment is claimed. Branch merge
and deployment are separate release steps.
