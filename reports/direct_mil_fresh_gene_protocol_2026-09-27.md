# Fresh model with deployed gene-space supervision

Temperature refinement plateaued near HOLD0.579693 and a second initialization
was weaker. This panel changes supervision, not the data split or readout.
Every teacher, student/GNN and shared metric is freshly trained again. No
previous predictor checkpoints, queries, donor probabilities or hints are used.

The fixed scoring artifact contains observed global_delta_fit for1427 FIT
perturbations and5000 genes. For training queries, compute the actual deployed
form: gain1.1 times decoded retrieved coefficients plus the fixed control-shift
ridge applied to predicted FIT control probabilities. Compare that prediction
with observed FIT global deltas using mean row Pearson correlation. Verify the
differentiable implementation against the deployed NumPy metric. No TUNE/HOLD
responses enter this objective.

| Arm | Added student gene PearsonDelta loss weight | Joint teacher loss weight |
|---|---:|---:|
| balanced_control |0|0.1|
| balanced_gene02 |0.2|0.1|
| balanced_gene1 |1|0.1|
| gene1_teacher1 |1|1|

Keep raw coefficient MSE,0.2 coefficient correlation loss, cosine alignment to
the teacher freshly learned in the same run, and neutral metric regularization.
The gene loss is added during student training and joint training. Teacher direct
and retrieval losses retain their response reconstruction definitions; the joint
weight scales their summed contribution. It does not change teacher pretraining.

At the joint transition, measure the separate student and teacher gradients on
the shared metric and temperature, including their norms and cosine. This is a
FIT-only diagnostic of whether teacher retrieval dominates or conflicts with
the student objective. It supplies no external model targets.

Fresh teacher:40 epochs, FIT-only epoch selection. Student:16 epochs with LR0.001
for8 then0.0003 for8; scorer LR one tenth of student LR. Initial full metric is
identity geometry with equal response/family contribution; temperature0.12 is
learned. Joint stage:64 updates with teacher LR1e-5, student1e-4, scorer3e-5.
Save student0/4/8/12/16 and joint4/8/16/32/64,40 checkpoints total.

All live teacher-key gradients are propagated by exact recomputation. Preflight
checks every parameter gradient against direct backpropagation, plus gene-metric
parity. Replay every checkpoint in a fresh process and verify cloud artifacts.
No ensembles; fixed upstream biological representations/readout remain. HOLD is
adaptively used for development selection, and TUNE is reported.
