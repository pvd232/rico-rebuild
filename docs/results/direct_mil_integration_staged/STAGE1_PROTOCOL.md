# Stage 1: spectral-G and GenePT on the fully aligned base

Base: `frozen_direct_mil_aligned_retuned_candidate_2026-09-29.json` at
`af0a48a0018c5651ebb2675d03ee9a7ccda993b3`. Canonical HOLD0.589589617687;
three-student mean HOLD0.589048609811. Target aspiration remains canonical
HOLD approximately0.59565 across the full staged integration, not this sprint.

The first sprint isolates student graph additions. Teacher25, restored202537
FIT treated population, current10576 controls, valid sampled FIT normalization,
shared identity176, donor coefficients210, decoder, output shift and all1427
retrieval donors are frozen. No teacher retraining, new scorer, withholding,
auxiliary readout, calibration or longer student schedule enters this stage.

## Arms and measurements

1. Baseline: replay all three pinned checkpoints and freshly train canonical
   student123460 for16 epochs; require tensor-for-tensor checkpoint parity.
2. Graph: original spectral top4 two-hop response graph, learned64x64 message
   and mixing alpha initialized0.38, zero64->256 graph contribution to the
   first student affine layer. Keep the biological input176 and metric intact.
3. Graph+GenePT: identical to graph, with the learned bias-free GenePT64->64
   map initialized at zero and applied only to unknown graph positions.

Both added arms start from the exact original random student/metric tensors;
no trained source student initializes training. Canonical frozen-checkpoint
and fresh-model zero-addition predictions must match the base exactly. The
first-layer block split preserves the176-wide GEMM at zero addition and is
algebraically a concatenated240 input. Check graph-operator parity against the
existing original operator and nonzero gradients after the zero gate opens.

Graph topology, edge weights and FIT-preprocessed GenePT64 come from B's pinned
artifacts; its response seeds and Family64 are replaced by A's aligned FIT
coefficients and current Family64. Recompute uncentered FIT SVD64 response
seeds and standardize over FIT perturbations. Keep that normalization distinct
from valid-cell teacher normalization. Exclude each FIT query response from
all21 positions, observed-node clamps and all fallback KNN donors. Verify
eligible top16 and a direct query-value mutation check. Shared transformations
remain FIT-fitted, as in both parents; this is not full query-wise crossfitting.

The existing objective, scorerT0.2/family4, student16 epochs, batch128,
AdamW decay0.0001 and clip5 are retained. Constant student/graph LR0.001 and
biological-head LR0.003 are explicit; B's shared metric LR0.03x is not involved.
Use the same seed+29 minibatch generator for every arm.

If either addition has positive canonical HOLD change and TUNE no worse than
baseline minus0.0015, confirm BOTH additions on student seeds123461/123462.
Compare paired three-student means against saved baseline seeds. Require
positive mean HOLD and the same broad TUNE floor for candidate eligibility.
The teacher seed is fixed; do not describe this as teacher-seed robustness.
Report G minus baseline and GenePT minus G separately, including all negatives.
HOLD is a development endpoint; no parameter fits use TUNE or HOLD.

## Execution and review

Use GitHub Actions on idle `mantra-rico-l4`, pinned Viper artifacts cached
locally, and an isolated branch rooted at the latest aligned receipt. Numerical
training stays on CUDA. Fresh-process replay must exactly reproduce every new
prediction, and the entire baseline input hash set must remain unchanged.
Publish checkpoints, predictions, graph tensors, coordinate transforms,
diagnostics, code, receipt hashes and source lineage. Serving pins stay intact.

Static review checks: source axes and hashes; parent optimizer/loss replay;
query exclusion at duplicate graph positions; observed-node text exclusion;
no stale response frame; preserved interaction112 teacher/metric paths;
no change to scorer, output gain, control shift, masking or training duration.
