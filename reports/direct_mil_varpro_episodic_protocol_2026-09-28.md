# Optimized reconstruction and donor withholding

Keep the full 128D observed-response teacher anchor: weight 1 through epoch 5,
linear decay to 0.1 at epoch 15. The teacher, student/GNN and shared metric are
freshly initialized. Teacher budget 15; then frozen. Student budget 32, original
learning-rate schedule, alignment weight 1 throughout. Primary endpoint 32,
secondary 16; save 0/8/16/24/32. No epoch selection, ensembles, old-predictor
supervision, or changes to the authoritative frozen pointer.

First compare baseline, VarPro, and episodic retrieval independently across two
teacher seeds (123460/123461) and two student seeds (123460/123461). Twelve student
trajectories share two freshly trained teachers within this run. All losses and
shared-student gradient diagnostics are logged every epoch.

## VarPro

For all current FIT student queries Q and standardized measured coefficients T,
solve the regularized affine decoder:

    min_(W,b) mean((QW+b-T)^2) + 1e-4 * sum(W^2)/210.

Center Q/T, solve the 128x128 regularized normal equations in float64, recover the
unpenalized intercept. Add 0.1 times this optimized objective to the existing
student objective. Solve before every optimizer update, using current full-FIT
queries. Differentiate the loss with W/b detached: the stationary solution makes
this exactly the envelope gradient. Preflight compares it with differentiation
through the solve. The ridge coefficient is fixed before training, not derived
from current features. The auxiliary term uses a full-FIT gradient while the
original retrieval/alignment terms use the original 128-query minibatches.

At every saved checkpoint, log the optimal FIT reconstruction MSE, ridge penalty,
decoder norm, stationarity residual and deterministic fivefold readout MSE. The
folds hold out targets from the readout fit only; embeddings and fixed upstream
preprocessing were trained on all FIT. This is a diagnostic of linear decoding,
not an unbiased test of the entire model. Save the optimal readout separately;
it never participates in deployment. No prior checkpoint is loaded for training.

## Episodic donor withholding

Each original shuffled minibatch remains the query batch. Withhold 20% of FIT
perturbations, including every query in that minibatch. The remaining slots are
sampled with an independent deterministic generator. Withheld donors receive zero
retrieval weight. For every node in each query's two-hop PPI graph, recompute the
exact top-16 Family KNN proxy over allowed donors; do not merely zero observed
clamps. Withheld observed nodes become unobserved and receive proxy+GenePT inputs.
PPI edges, weights, fixed descriptors, and response basis are unchanged.

Frozen supervised Family64 and the shared FIT response projection remain fitted
on all FIT, as in the accepted baseline. This experiment isolates donor/graph-seed
regularization; it is not fully cross-fitted upstream preprocessing. No TUNE or
HOLD responses enter any optimizer/readout update. Deployment uses the original
full FIT memory and original graph without dropout.

## Decision and confirmation

Read the fixed epoch-32 mean HOLD, worst HOLD, all paired differences and TUNE.
A single change qualifies for third-teacher confirmation if mean HOLD improves
by at least 0.0002, at least 3 of 4 pairs improve, and worst HOLD decreases by no
more than 0.0001. Test the combination only if both single changes improve mean
HOLD by at least 0.0001; its auxiliary decoder uses the ordinary full-FIT graph
while its response/alignment minibatch uses withheld donors. A promising winner
is confirmed on teacher 123462 with both student seeds and matched baseline,
then summarized across all three teachers and both students. Existing seed-pair
runs are retained; they are not rerun until a favorable random result appears.
HOLD is adaptive development data. No confirmation threshold claims independent
held-out generalization.
