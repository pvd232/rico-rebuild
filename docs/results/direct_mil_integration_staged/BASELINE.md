# Frozen merged Direct-MIL baseline

The user approved freezing `teacher25_H0p3_student16` on 2026-09-29.
Canonical seed123460: **HOLD0.5907602484196287; TUNE0.36663203299193164**.
This is the baseline for subsequent merged-model comparisons.

Authoritative [frozen receipt](../../../archive/configs/frozen_direct_mil_merged_calibrated_baseline_2026-09-29.json)
and [go-forward pointer](../../../archive/configs/direct_mil_merged_go_forward.json) pin the
student, teacher, FIT key bank, predictions, upstream inputs and both verified
Viper snapshots. The receipt records the explicit user choice after viewing HOLD;
it does not relabel this model as the strict maximum-TUNE winner. It remains a
single-seed development baseline pending confirmation across seeds.

The recipe is fixed: aligned176D identity, predicted Control64, FiLM teacher25,
fading response anchor floored at0.1, original spectral-G+GenePT, shared learned
scorer, H0.3x/W0.03x/temperature0.1x rates, coherent20% withholding, exact affine
reconstruction auxiliary, student16, response gain1 and shift ridge10000.
All source hashes were rechecked at freeze; prior fresh-process prediction error
was0.0 for all12 calibration checkpoints. This freeze launches no new training.

## Next steps

1. Confirm the fixed recipe in two additional matched seed pairs against the
   aligned baseline; report mean, spread and paired TUNE/HOLD differences. Do
   not retune the recipe during this confirmation.
2. Package an inference-only bundle: student, FIT keys and values, biological
   identity/graph inputs, decoder and control-shift transform; verify parity,
   deterministic restoration, latency and memory in a clean environment.
3. Evaluate the frozen recipe on an untouched split or external dataset before
   making an independent generalization claim. Existing HOLD has informed
   development and selection.

No external serving endpoint or default-branch deployment is changed by this
branch-local freeze. The existing aligned receipt remains available as the
comparison reference.
