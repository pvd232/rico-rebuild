# Full biological identity in one learned metric

User goal: remove the inherited H176->64 bottleneck and its Family64-preferring
anchor. Architectural simplification is valuable at score parity; a positive
PD gain is not required. The frozen192D model is a comparator, not an automatic
veto of the requested architecture. This short experiment does not overwrite
its immutable receipt.

Concatenate normalized response128 with the jointly normalized full biological176
and apply one shared304x304 matrix W on query and donor sides, then normalize.
The176 input retains exactly the existing FIT-derived scaling. Family64 and
interaction112 are not separately renormalized or hand-weighted. W starts as
I304, temperature as0.115. Remove H, its initialization anchor, its parameter
group and its checkpoint entries. Keep teacher25, student/GNN initialization,
raw-cosine distillation,20% coherent donor withholding, VarPro, all populations,
control shifts, response210 frame and readout unchanged.

Three matched fresh students, seed123460, fixed16 epochs:

| Arm | Scorer | W LR / student LR |
|---|---|---:|
| baseline192 | Frozen architecture with H0.3x |0.03|
| direct304_lr003 | Full176 direct metric, primary |0.03|
| direct304_lr01 | Same direct metric, bounded rate calibration |0.1|

All retain the existing student LR schedule and temperature0.1x rate. W has
zero weight decay and0.1*||W.T W-I||^2/d regularization, where d is192 or304,
following the original per-column convention. H's parameter/anchor removal
is part of the requested architecture change, not an isolated rank-only test.

At initialization and every epoch, use a fixed FIT128 probe and fixed hidden
donor mask. Log each weighted loss's parameter-group gradient norm/RMS and
relative magnitude; response-versus-alignment/reconstruction/regularization
gradient cosines; W response/family/interaction column gradients; scorer-only
input gradients; W singular spectrum/condition/effective rank; representation
component norms and cross terms; donor concentration; and response/family/
interaction permutation sensitivity holding the student query fixed except
for the response permutation. These probes show use/sensitivity, not causal
generalization benefit. Training logs include global clipping frequency and
the actual first optimizer step's parameter and W-column updates each epoch.

Verify identical student/GNN initialization, expected identity-metric formula,
nonzero interaction retrieval gradients, coherent donor masks, absence of H,
complete/nonduplicated optimizer coverage, analytical Gram gradients, and
graph/GenePT gradient flow after its zero-initialized input starts learning.
The baseline must reproduce frozen model, optimizer and predictions exactly.
Diagnostics must not write .grad or consume the training RNG streams.

Select between the two direct304 arms using TUNE at fixed16 and hash the choice
before reading HOLD. Report baseline and both candidates, including all HOLD
scores and diagnostics. Fitting remains FIT-only; HOLD is a development endpoint.
Replay every saved checkpoint in a fresh process and publish provenance.
