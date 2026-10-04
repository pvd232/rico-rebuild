# Four biological balance probes and one selected fresh student

Start from the TUNE-selected direct304_lr03 checkpoint in run36546296062,
sourcec689a48aab892e0f706596179bb7533c32bac284. Preserve every176 biological
coordinate, the teacher25 keys, donor values, graph, data and readout.

The screen freezes the student/GNN and caches query vectors for16 epochs of
identical coherent20% donor-withholding episodes. W and temperature start from
the saved checkpoint; all four Adam optimizers restart without old moments.

| Arm | Biological vector | Gram coefficient |
|---|---|---:|
| A | normalize(x) |0.1|
| B | D(a) normalize(x) |0.1|
| C | normalize(D(a)x) |0.1|
| D | normalize(x) |0.01|

D(a) has64 Family gains exp(a/2) and112 interaction gains exp(-a/2).
The sole log-ratio starts at0, so all four arms start with identical predictions.
Both gains remain positive. No64D bottleneck, Family anchor, additive score,
manually chosen biological weight or new data source is introduced.

B's linear map can already be represented by W; it tests reparameterization
and letting relative block scale sit outside the existing Gram penalty.
C/B differs only in whether biology is normalized after scaling. This is a
restricted one-ratio test, not a test of arbitrary learned176x176 transforms.

Use16 epochs, batch128, clip5. W LR0.0003; temperature0.0001; log-ratio0.03.
All rates multiply by0.3 after epoch8. The fixed scalar rate is larger because
192 updates at the matrix rate could barely move one log-ratio. Log its actual
updates; do not run a rate sweep. Only W receives the stated Gram penalty.
Screen objective: coefficient MSE +0.2 correlation +Gram. Raw alignment and
VarPro are constant with a frozen core and are omitted from the screen.

Select the highest fixed16 TUNE PD, with arm order breaking exact ties.
Freeze that selection, then train exactly one student/scorer from the same
fresh initialization and streams as direct304_lr03. Transfer its architecture,
not the fitted screen parameters. Joint training restores the unchanged raw
cosine1 and VarPro0.1 objectives and student LR0.001, decay0.3 after epoch8.
Read and report HOLD after this selected retrain. HOLD is a development metric;
earlier HOLD results informed the proposal. No production pointer is changed.

Diagnostics at epoch0 and every epoch use one fixed FIT128 and donor mask:
weighted per-loss gradients, gradient RMS and parameter-relative norms,
matrix-column and input-block gradients, signed log-ratio gradients, actual
optimizer changes, preclip norms, W and WD singular spectra/condition numbers,
biological/component norms and cross terms, temperature, donor entropy and
permutation sensitivity. WD is only a linear-factor diagnostic for C because
per-sample biological renormalization remains outside that linear factor.

Error profiles are computed after selection: per-perturbation PearsonDelta,
RMSE, observed/predicted delta RMS, relative RMSE, amplitude ratio and projection
onto the true response. Paired differences compare parent304, frozen192 and
screen A. Group by FIT-defined response-RMS quintiles, parent error quintiles,
eight FIT-only spherical Family64 neighborhoods and pinned HGNC gene groups.
These are overlapping, exploratory strata. Report counts and descriptive
paired normal95 intervals; flag n<10 and make no multiple-testing claims.
Keep per-perturbation CSVs and all subgroup summaries, including negative results.

Before fitting, verify parent prediction replay, identical arm predictions,
optimizer coverage, hidden-donor mutation invariance, finite-difference ratio
gradients, analytical Gram gradients, B's linear equivalence, C's unit biological
norm and fresh A initialization/optimizer equality. After fitting, replay all
five checkpoints and verify source hashes and frozen screen cores exactly.
