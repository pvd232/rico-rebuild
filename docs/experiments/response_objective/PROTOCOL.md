# Response coefficients and objective study — protocol v1

Status: registered before the first new coefficient-source fit. Parent commit:
`edd080b3fbf3e82d04cc799628e3f048c7bf70aa`. Research question: which donor-side
coefficient representation supports unseen-perturbation response prediction, and
which training objective produces gradients that generalize?

## Scientific objects and independent choices

For perturbation i, M_i is its transport-matched control mean, V_i its measured
treated-minus-matched-control gene delta, and C_i its observed effect coordinates
(`coefficient_targets_fit/tune`). U_i (`control_coefficients_fit`) instead encodes
M_i in the response decoder. U is a contextual feature, NOT an effect coefficient.
The scientific output is global delta Y_i; prediction is W_i V_FIT + predicted shift_i.
The middle donor-input block R, teacher distribution T, and donor values V are
independent contracts. No change to one silently changes the others.

For each nonzero source A, the key transform is uncentered FIT SVD64 followed by
FIT column centering and population standardization (floor 1e-6), multiplied by
0.2. Query inputs remain [0,0,F_i]; donor inputs are [0,R_j,F_j]. Historical U
uses the already-pinned projection/normalization, verified against its source.
Observed C receives its own FIT-only projection, which is saved, not recomputed
at inference. All arms train a NEW shared 192->384->384->128 Hopfield encoder from
the same seed-specific initialization. No incompatible frozen encoder is reused.

## Stage 1: isolated donor-feature experiment

Three arms: `matched_control_svd64`, `observed_effect_svd64`, `identity_only`.
Three paired seeds: 123457, 123458, 123459. Exactly 180 full FIT updates per arm;
step zero and every post-update state are recorded. Current clean Family64,
observed-effect teacher, donor values, predicted shifts, optimizer, dimensions,
numerical profile, and selection grid stay fixed. Only donor block R changes.
A zero block preserves parameter dimensions. The control arm is historical
context evidence, not eligible to be relabeled as observed-response modeling.

Training teacher: T_ij = softmax_j(corr_coordinates(C_i,C_j)/0.043), excluding self.
Training readout: P_ij = softmax_j(S_ij/0.041), excluding self before every softmax
and maximum-similarity operation. Scalar loss v0: mean_i KL(T_i || P_i).
AdamW: learning rate 0.0002, weight decay 0.001, gradient norm clip 5; full FP32
and deterministic algorithms. AdamW decay is a separate update, not an invented
L2 term in the scalar objective. Fixed-FIT features and decoder are not trained.

Five named terms are measured: donor KL; observed-coordinate MSE; matched-gene
MSE; global gene correlation loss with P; global gene correlation loss with the
calibrated readout. The last four have weight ZERO in v0. They are diagnostics,
not secretly active losses. All MSEs average over rows and coordinates.
The calibrated diagnostic policy is the original policy for that seed throughout
the trajectory. Checkpoint selection separately uses the existing TUNE grid at
updates 1,10,...,180. Step zero is recorded but excluded from scratch-model selection.

Every epoch records FIT/TUNE raw and weighted scalars, per-parameter and
per-activation gradient norms, disconnected versus zero gradients, pairwise
term-gradient cosines, FIT/TUNE gradient alignment, clipping and actual AdamW
parameter updates. Coordinate MSE is additive and is recorded for all 210 axes.
KL is coupled across coordinates; no fabricated additive coefficient attribution.
The complete executed autograd DAG is exported with every reachable operator and
named tensor boundary. Fixed preprocessing is traced through provenance, not
misrepresented as a trainable PyTorch path. Jacobian sensitivities are not causal
credits, and observed trajectories do not enumerate the global loss landscape.

TUNE gradients are diagnostic only: separate forward/autograd.grad calls, no
optimizer step, no .grad accumulation, no data-dependent training schedule.
An observer-on/off test must reproduce identical final parameters. All scalar
comparisons within an epoch refer to exactly the same parameter state.

## Selection, claims, and stopping

Rank by mean TUNE PD after per-seed checkpoint/policy selection. Freeze all arm
predictions before reading HOLD truth, then report canonical and mean HOLD PD.
This is a reused development HOLD, not an untouched final test. Report paired
per-perturbation uncertainty; three seeds alone do not justify universal claims.
A practical gain threshold of 0.001 mean TUNE PD is declared before execution;
a smaller gain is evidence to inspect, not automatic promotion.

Stage 2, only after Stage 1 review: compare coefficient geometry with gene-space
geometry, keeping the chosen key source fixed. For decoder B and gene centering
H, gene squared error is e^T B^T B e and centered error is e^T B^T H B e; coordinate
Euclidean MSE is equivalent only under the corresponding orthonormality condition.
Pearson across coefficient coordinates is basis-dependent. Test sign/orthogonal
basis changes and a decoded-gene teacher before choosing a surrogate geometry.

Stage 3: audit FIT in-sample versus unseen query features, then evaluate truly
out-of-fold supervised features where needed. Dropping self donors alone does
not make a response-supervised Family64 row out-of-sample. A readout or graph
change must not absorb this upstream information-regime change silently.

Stage 4: only then add or replace ONE loss term in a registered ablation, with
frozen coefficient source and graph. Co-adaptation of the Hopfield and graph is
its own factor. Use the existing nonzero-gradient initialization control or prove
an alternative; do not force late checkpoints just to claim the graph trained.

A failed stage stops its hypothesis within the declared data/architecture/budget.
A supported improvement requires seed confirmation, repeatable predictions,
source contracts and closed review findings. Neither outcome is a proof of a
universal negative or of the globally optimal loss. Later stages require a new
journal entry and immutable loss/version identifier before execution.

## Code and literature map

`objectives.py`: LossWeights, donor_reference, loss_terms, weighted_loss.
`tracing.py`: EncoderTrace, graph_record, derivative_ledger.
`study.py`: source preparation, paired training, selection, independent replay.
These modules live in `src/rico/research/response_objective/`.

PyTorch autograd supports DAG inspection and non-accumulating derivative queries:
https://docs.pytorch.org/docs/stable/notes/autograd.html
https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html
Gradient magnitude is a documented multi-loss balancing diagnostic (not a claim
that automatic balancing is necessarily the repair here): Chen et al., GradNorm,
ICML 2018, https://proceedings.mlr.press/v80/chen18a.html .
Loss-landscape visualizations are slices/local probes, not exhaustive landscapes:
Li et al., NeurIPS 2018, https://arxiv.org/abs/1712.09913 .
TxPert (arXiv:2505.14919v1, section 4.1) trains an expression decoder with MSE;
its section 2.1 separately motivates delta/retrieval evaluation. Our graph spec's
sections 44-46 describe MSE/correlation and end-to-end gradients, not the current
KL-only continuation. Those objectives motivate separate hypotheses, not a silent
change to Stage 1. The spec addendum places the Hopfield adapter AFTER shared
identity; it does not make the shared identity itself an observed query response.
