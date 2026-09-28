# Fresh response-supervised teacher, student and shared metric

This experiment answers the corrected requirement: all Direct-MIL teacher,
student/GNN and metric weights start fresh and learn from observed FIT responses.
The old predictor supplies no checkpoints, keys, queries, probabilities, hidden
activations or loss targets. The previous distillation results do not satisfy
this requirement and are not the go-forward candidate for this objective.

Fixed upstream inputs: biological descriptors (Family64, PPI112, GenePT and
predicted Control64), graph construction/seeds, response basis and matched-control
residuals, raw FIT donor coefficients, control readout and evaluation population.
The fixed descriptors include FIT-supervised preprocessing; this experiment does
not claim that those preprocessing models are retrained jointly.

Teacher: the existing F+C FiLM structure, response64 cells, up to192 FIT cells,
latent128, four-head self-attention, attention pooling and coefficient head. All
weights are freshly constructed; FiLM gamma starts at zero by design.

Student: the original GraphStudent topology, with every Linear and LayerNorm
reset, including graph input, message and GenePT projection. The query has128
dimensions. A learned shared192x192 matrix transforms query/key128 concatenated
with normalized Family64. Both outputs are normalized before cosine retrieval.
The initial matrix is random orthogonal and temperature0.1 is learned. There is
no separate fixed Family64 cosine logit and no legacy5/4 block initialization.

The teacher's direct loss is standardized coefficient MSE plus decoded gene MSE
against the matched FIT residual. Teacher retrieval uses the same live metric
as inference and has standardized coefficient MSE plus0.2 coefficient correlation
loss. Student retrieval has coefficient MSE, decoded gene MSE and0.2 coefficient
correlation loss. Every FIT query excludes itself from retrieval.

Three short arms, same initialization and budget:

| Arm | Student coefficient MSE | Within-run teacher/student cosine alignment |
|---|---|---:|
| raw_align | Raw210D coefficients | 1 |
| standard_align | FIT-standardized210D coefficients | 1 |
| standard_response | FIT-standardized210D coefficients | 0 |

The optional alignment target is the live teacher trained in this run, and both
sides receive gradients. It is not a target from any previous model. There is
no prior-model KL, feature hint, or previous-model synthetic supervision.

All FIT keys are recomputed at the current weights for every optimizer step.
To fit on the L4, first compute teacher outputs without activations, differentiate
the complete loss with respect to their leaf copies, then recompute each teacher
batch and apply the resulting vector-Jacobian products. Sum all gradients before
one optimizer step. With deterministic forwards and no dropout/batch statistics,
this is the chain rule for the full live bank, not a frozen or lagged teacher.

Preflight compares every parameter gradient with ordinary full backpropagation
on a small actual-data example for each arm. It separately verifies that student
response MSE alone reaches the teacher, student and metric, and checks exact
self-exclusion and teacher cell-order invariance. These gates must pass before
training. Training receives a FIT-only data object; evaluation arrays are outside
the objective and optimizer functions.

Budget:80 full-FIT optimizer steps per arm, checkpoints0/20/40/80. AdamW uses
LR0.001 through step60 then0.0003, weight decay1e-4 on teacher/student and0 on
metric/temperature, gradient clip5. This is a short optimization screen, not an
equal-update comparison with the old minibatch training schedule. Later runs
must be chosen from its actual curves rather than assumed convergence.

Single models only. No ensembles or checkpoint averages. Gain1.1 and control
ridge1e6 are unchanged. HOLD is the explicitly authorized development selection
metric; TUNE is always reported. The old0.580234147869 is a reported reference
on the same pinned inputs/population, not a previous-model training target.

Review before launch: input reading is restricted to a data-artifact whitelist;
no legacy setup routine that loads old teacher/student states is used. All
teacher/student/scorer gradients accumulate before stepping. Key and direct
output gradients are propagated separately to prevent a missing coefficient
head path. The metric transforms donor keys with live parameters, and the same
retrieval function serves training and deployment. Every checkpoint and teacher
key bank is replayed in a new process before ViperCloud publication.
