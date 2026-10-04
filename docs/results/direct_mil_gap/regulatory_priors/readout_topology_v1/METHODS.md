# Methods: connected-readout topology test

## Biological question and model separation

The existing predictor combines a retrieval/backbone expression prediction, AG context modulation, 13 terminal activity channels and one learned pooled-process expression field. The new branch asks whether optional directed transmissions expose useful structure beyond those pooled process coordinates. Its largest previously measured nonprocess contribution came from reaction-product-to-protein/activity connections. The biological hypothesis is therefore specific: access to those downstream states improves prediction of unseen perturbation identities, with real directed assignments more useful than a constrained topology null.

Both expanded models have the same architecture and parameter count. The original predictor's graph and readout paths stay intact. The rewired graph is used only to construct the new router's optional edge buffers and edge features. Retained propagation, required components, seed memberships, query masks, original terminal activities, original learned process programs, V, backbone and AG use the original graph. Those shared parameters are copied from the same parent and remain trainable in every arm. They can consequently diverge during the six joint updates; a final new-field-off intervention does not reconstruct a separately trained baseline.

## Topology control

Let an optional edge slot contain source s, target t, relation r and raw evidence weight w. In each of 64 rounds, randomly pair slots within strata (r, sign(w), source kind, target kind), and propose (s1,t1),(s2,t2) becoming (s2,t1),(s1,t2). Reject proposals that introduce a self-loop, an already present relation/source/target pair, or simultaneous duplicate proposed pairs. Pairing is disjoint within a round. Generator seed: 904733. The algorithm uses vectorized CUDA operations; no uniform-graph sampling claim is made.

This exactly preserves directed source and target degree per relation, source/target state kinds, each slot's relation and sign, each destination's weight multiset, and the destination/relation routing pools. It also preserves degree/type/membership node features supplied to the scorer. Original edge multiplicities, if present, are protected against additional duplicates. All retained graph arrays and membership/output annotations are unchanged. Weighted source degrees, multi-step paths, coverage and state geometry need not be preserved. Those differences are part of the measured intervention and limit any claim of a perfectly geometry-matched null.

The added router still reads bounded learned source gains at its own source indices. Required-component minima and stress masks are evaluated using the original base activity module. Because target weight slots and edge order are fixed, retained normalization, relation indices and the correspondence to original unknown-sign flags remain valid.

## Optional activity and readout

For membership seed z(q), both states start at tanh(z). At each step,

h_next = mask(q) * tanh[z + rho * (K_keep h + K_optional(q) h + 0.5 C(h))],

where rho = 0.8 sigmoid(theta), C(h) is the existing required-component impairment minimum including zero, and the mask enforces the existing stress feasibility rule. The null recurrence sets K_optional to zero. The readout uses the activity contrast Delta(q) = h_routed(q) - h_null(q). This subtracts activity states; it does not construct a baseline prediction-error target. Every branch runs 12 steps. Initial and final FIT checks compare depth 12 against 16 for contrasts, predictions, full-objective gradients and router gradients.

Optional gates use the existing seed-conditional width-16 scorer and an explicit null in each destination/relation pool. Both expanded models use 1.5-entmax and inverse temperature 999.5. Scorer parameters start identically (seed 819271). For each topology, a fixed per-pool reference is the mean maximum raw score across the same 128 FIT monitor identities (seed 142161). Edge logits are beta times (raw score minus that reference); the null logit is relation null bias minus 0.5. The reference depends on topology but uses no expression labels. Gate and null parameters train jointly; beta and references stay fixed.

The existing bounded relation/source coefficients are multiplied by gate probabilities and by the residual optional budget. At each destination, retained absolute incoming mass plus allocated optional budget is at most 0.5; the required-component term contributes at most 0.5. Together with rho < 0.8 and 1-Lipschitz tanh, this supplies the established contraction bound. Null probability suppresses actual transmitted mass, which is never renormalized back to a fixed nonzero total.

The extra expression field is

raw(q) = [Delta(q) / S] W V^T,

field(q) = raw(q) / max(RMS(raw(q)), F),

where S and F are fixed FIT scales, W has shape 38,178 by 128, and V is the parent's shared gene program matrix. W is initialized independently for the real and rewired state matrices. After scaling X = Delta / S, solve

W_ridge = X^T [X X^T + 0.01 n I]^-1 (Y_FIT V), n = 1,703.

Y_FIT is the direct historical expression response. FIT-unsupported state rows receive their supported state-kind mean, or zero when a kind has no support. Normalize W to operator norm 1 initially; training constrains it to at most 1.5. S is the median nonzero FIT contrast row norm. F is the median nonzero raw FIT field RMS after W initialization. Every query field has RMS at most 1 and enters the same shared nonlinear decoder.

The new decoder field has a separate maximum prediction-influence budget of 25% of the fixed FIT reference. Together with the original terminal and process budgets, the expanded bound is 75%, versus the parent's 50%. This capacity/budget expansion is shared by real and rewired arms. Before training, each expanded arm measures monitor influence at new gain 1. The common target is min(5%, 0.999 times the smaller attainable influence); binary search sets each gain to that target. No held-out outcome calibrates this amplitude.

## Training, numerical gates and outcomes

All arms restore the original parent model, backbone/program/AG optimizer groups and Adam moments. The expanded decoder preserves original parameters and zero-pads old moments for its new column. Only newly introduced W/scorer parameters receive new optimizer state. Audits verify all intended trainable parameters occur exactly once. Zero added gain must reproduce the parent outputs within documented float32 tolerances.

Each arm receives six updates of 128 FIT identities drawn from one common permutation (seed 123507), with common hiding seed 130918 and CUDA training seed 343451. Full inherited joint loss and teacher alignment 1 remain active. Program/router learning rate is .001; other groups use .0003 times inherited multipliers. One gain update at .015 follows the six updates using the batch-size-weighted mean of gain gradients. Global gradient norm is clipped at 5 if required; all clipping is reported. Existing parameter constraints are reapplied after each optimizer update. SHA256 of the exact identity/hiding stream verifies matching across arms.

All-FIT geometry audits report contrast RMS, sparse and dense coverage sets, active-source support, zero-gate counts, pruned potential absolute message mass, null mass, actual prediction influence, simplex error and contraction bound. Dense geometry uses softmax at beta 1 as a diagnostic reference and has no separately trained W. State-matrix stable rank and participation rank summarize initial centered FIT geometry. Nonzero deployed gene-loss gradients must reach W, scorer, U, V, AG and backbone. Depth convergence is checked before and after training. These numerical checks precede new held-out scoring.

At the frozen initialized and final endpoints, the established deployed evaluation policy computes PD for the same 128 FIT monitor, 82 TUNE and 272 HOLD identities. The temperature multiplier and shift policy are inherited. The initialized baseline replays previously recorded parent scores. Expanded endpoints are also evaluated with only the new field disabled, using cached coefficients. Final checkpoints are independently restored and scored again with per-identity replay tolerances. Full per-identity PD vectors and new-field prediction-influence vectors are saved in artifacts.

## Prespecified targeted analysis and limits

Before new outcomes, graph-supported identities are defined on the original real topology from nonzero membership annotations. The primary group has a potential directed path of at most 12 edges crossing the reaction-product-to-protein/activity relation. Required components count only as potential reachability; this grouping does not assert feasible biological activation. Stress masks apply during propagation of reachability. Secondary descriptive counts record any optional path reaching gene/activity states and any membership seed.

For TUNE and HOLD separately, report paired real-baseline, rewired-baseline and real-rewired differences at both endpoints. Report supported/unsupported group means and supported-minus-unsupported enrichment. Ten thousand identity bootstrap resamples (seed 780331) provide conditional 95% intervals. Training changes are paired within each arm. One training seed and one topology realization cannot quantify seed/graph variance. Dependence among identities can make ordinary identity-bootstrap intervals too narrow. HOLD has already been repeatedly inspected in development and is not an untouched confirmatory test.

A positive real-versus-baseline result establishes that the tested expanded predictor helps under this continuation budget. A real-versus-rewired advantage supports specific connectivity beyond matched parameter count and initialization recipe, subject to measured geometry differences. Enrichment in the graph-supported group strengthens the targeted interpretation. Equal improvements favor a capacity/common-membership explanation; neither arm improving does not justify deploying the expansion. Fixed-readout removal interventions quantify model sensitivity and are distinct from independently trained control arms.

## Additional FIT geometry diagnostic

Before inspecting any new held-out result, source 575268d1730401827a70f1504800b6c12497496e adds a separate outcome-free comparison of the already saved FIT state contrasts. For each topology, divide contrasts by their median active row norm. Center the identity Gram matrices and report centered kernel alignment, their normalized Frobenius difference, same-coordinate per-identity cosine similarity, activation-set overlap and ridge effective degrees of freedom, sum eigenvalue/(eigenvalue + .01 n). Kernel alignment is measured both over all FIT identities and the intersection with nonzero contrast in both arms. This diagnoses whether the graph intervention substantially changes the information geometry accessible to an independently fitted readout. It does not select a model, rewire, gate setting or endpoint.
