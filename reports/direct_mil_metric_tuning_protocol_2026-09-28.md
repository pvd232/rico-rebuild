# Learned metric tuning on the current fresh recipe

User authorized all three proposed tests: metric geometry regularization, matrix learning rate, and fixed/slower learned temperature. Retain fixed cell bags: bootstrap improved half-bag consistency but reduced HOLD in all four pairs by a mean 0.000595. This screen does not combine bootstrap with metric changes.

All models use the current full128 fading-anchor teacher (weight1 through5, linearly to0.1 at15), frozen for student training. Two newly trained teachers (123460/123461) crossed with two freshly initialized students (123460/123461). Same selected FIT cells, original spectral-PPI graph, Family64/control descriptors, response basis, raw donor values, controls, readout and evaluation arrays. No previous predictor weights or targets. Fresh identity192 shared metric, initial temperature0.115. One model per prediction; no ensembles.

## Nine single-factor settings

| Setting | Gram penalty | Matrix LR/student LR | Temperature LR/student LR |
|---|---:|---:|---:|
| reference | 0.1 | 0.1 | 0.1 |
| penalty0 | 0 | 0.1 | 0.1 |
| penalty001 | 0.01 | 0.1 | 0.1 |
| penalty003 | 0.03 | 0.1 | 0.1 |
| penalty03 | 0.3 | 0.1 | 0.1 |
| matrix_lr003 | 0.1 | 0.03 | 0.1 |
| matrix_lr03 | 0.1 | 0.3 | 0.1 |
| temperature_fixed | 0.1 | 0.1 | 0 |
| temperature_slow | 0.1 | 0.1 | 0.01 |

The penalty is lambda times ||W^T W-I||_F^2/192, with normalized outputs on both sides of shared-matrix retrieval. Temperature learning is isolated from matrix learning. The fixed-temperature arm uses zero LR and zero weight decay while retaining its gradient in the existing global clipping norm. It never changes its value. AdamW states and all parameter values are saved.

Student:32 epochs, primary endpoint32, secondary16, saves0/8/16/24/32. Student LR1e-3 through8,3e-4 through16,1e-4 through32. Encoder weight decay1e-4, matrix/temperature decay0, clip5, batch128. All arms use identical query shuffles and withholding masks. Random20% donor withholding covers retrieval, observed graph clamps and all KNN proxies. Full ordinary-FIT affine reconstruction uses exact ridge0.01, weight0.1, standardized210 targets; training-only. Alignment remains weight1. No changes to the loss's operation order in the reference.

Every epoch: all raw/weighted losses, global gradient norm/clipping fraction, shared-student alignment/reconstruction/response gradients, and fixed masked-FIT128 metric probes. Log coefficient/correlation gradients on W, raw/weighted Gram gradients, norm ratio and cosine, log-temperature response gradient, all192 singular values, condition number, effective Gram rank, response/family block energies and cross-block norm. Log full-FIT leave-one-out and masked-probe entropy, effective donor counts, top1/top10 mass. Diagnostics never take optimizer steps or alter .grad. Evaluation checkpoint scores also include TUNE/HOLD donor effective counts.

Reference optimizer split must match the original one-step update bit-for-bit. Verify identical initial values for all settings; analytic Gram gradient; fixed temperature invariance; frozen teacher; query/hidden-donor exclusions and poison tests; input hash identity. Baseline curves must reproduce the pinned combined recipe on the new L4 before proceeding past the reference arms. All180 checkpoints must replay keys, predictions, actual losses and metric diagnostics in a fresh process. Publish and individually verify all artifacts.

HOLD is adaptive development data, not an untouched test. No per-arm best epoch or best seed selection. A setting qualifies for third-teacher confirmation only if mean HOLD improves at least0.0002, wins at least3/4 pairs, and worst HOLD does not decline more than0.0001. Do not infer combination gains by adding individual gains. Report every setting, even null/negative ones; no automatic recipe change from tiny differences.
