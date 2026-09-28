# Exploratory donor confirmation and FIT-only ridge calibration

Authorized 2026-09-28. The original +0.0002 mean-HOLD confirmation gate was not met. This is a disclosed exploratory extension motivated by positive donor withholding effects on HOLD and TUNE in all four original seed pairs; it does not retroactively pass that gate.

## Donor confirmation

Train a fresh full128 fading-anchor teacher with seed123462 and fresh matched baseline/20%-donor-withholding students with seeds123460 and123461. Report each pair, the third-teacher mean, and the aggregate across all three teachers. Teacher15/student32 fixed; student16 secondary. Same full student alignment, graph, masking, optimization and deployment behavior as the prior panel. No best epoch selection or combined arm. Means describe separate single models, never ensembles.

## FIT-only ridge calibration

In a separate process, read the four historical baseline student32 states from verified run36403626930 plus FIT inputs, solely to measure readout behavior. Check file hashes against the committed manifest. Do not read HOLD or TUNE arrays or metric results. Solve affine decoders in float64 using the exact previous covariance-normalized ridge convention. Sweep 1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,.1,.3,1,3,10 across two fixed fivefold FIT partitions. Compare against the intercept fitted on each training fold. Select the minimum mean decoder CV MSE across four states and both partitions (larger ridge breaks exact ties).

This is decoder-only calibration: embeddings and upstream preprocessing have seen all FIT. It is not whole-model cross-validation. Historical states are diagnostic instruments, never training initialization or supervision. Only the selected scalar ridge can cross into the fresh training process.

Run another fresh baseline/reconstruction 2-teacher by2-student panel only if the selected ridge is above1e-4, improves aggregate CV MSE by at least.001 over both original ridge and fold-intercept, and beats fold-intercept on at least3/4 baseline states. Otherwise stop reconstruction follow-up and report the sweep. Keep reconstruction weight.1; do not compensate for any diminished gradient by tuning another strength. The fixed32 endpoint tests usefulness; no required positive outcome.

## Fresh-training contract and receipts

All teacher/student/learned-metric parameters start fresh. Teacher full128 anchor weight1 through epoch5 fades linearly to.1 at15; teacher freezes for student32. Original frozen FIT preprocessing is retained. No old outputs, keys, weights or distributions supervise training. No ensemble, distillation, joint update, inference decoder, or frozen pointer change. Log raw/weighted alignment, reconstruction, teacher losses and student gradient diagnostics every epoch. Replay all saved checkpoints in a fresh process; verify cloud artifacts and archive source/inputs/protocol/results. HOLD remains adaptive development data, and TUNE is reported alongside it.
