# Selective process routing: fixed continuation protocol

Frozen before new TUNE/HOLD evaluation, 2026-10-01 UTC. Base revision:
`32820f52e7d904682690d35547b4016ae8ff7135`.

The screen tests whether intervention-dependent selection of supported optional
transmissions improves the shared process program. Parent `program_real.pt`:
`e459d8550b5bdd8cc486e0a07d3b236e56c74264a66820fce3847626be7c2b00`.
The AG context route, original 13 terminal channels, U/V, backbone and shared
nonlinear decoder remain jointly trainable. Teacher alignment remains 1. The
deployed gene loss and inherited full objective are unchanged. Existing
FIT-derived upstream assets and canonical identities are reused.

## Arms and endpoint

1. Direct program (program depth 0).
2. Legacy propagated program (depth 12), a matched continuation reference.
3. Learned dense router (softmax).
4. Learned sparse router (1.5-entmax).
5. Randomized sparse assignments (same scorer; fixed non-null gate permutation).

Each arm starts from the same parent and takes six updates of 128 FIT identities.
Order seed 123507, hiding seed 130918, training CUDA seed 343451. Restore the
parent optimizer groups and moments before adding router parameters. Existing
parameters continue at .0003 times their inherited multiplier; U/V and new
router parameters use .001. Gain Adam takes one example-weighted mean-gradient
update after six batches at .015. Gradient norm cap 5. U/V and decoder spectral
caps remain 1.5. No moments are intentionally reset; new router moments start
empty. No new response-derived prior or supervision is introduced.

## Graph semantics and scorer

Only the explicit `OPTIONAL_RELATIONS` constant is routed: OmniPath positive
and negative signaling, product-to-activator/inhibitor, product-state-to-activity,
GO-CAM signed/unknown upstream and direct relations, GO-CAM activity translation,
and candidate mitochondrial/collision engagement. Retain product-to-input,
product-to-catalyst, GO-CAM enabled-by and curated stress-chain operators. Keep
required-component minima, alternative membership seeds and stress feasibility
masks unchanged. Edges from initially inactive sources remain candidates.

Pools are destination/relation pairs. The shared scorer width is 16. State
features comprise log1p incoming/outgoing relation counts, log1p absolute FIT
membership mass in each of seven roles, and five state-kind indicators
(gene/other, process, GO-CAM, complex, stress). Count columns are divided by
max(1, graph-wide column maximum); no response labels enter these features.
The query is a linear projection with tanh of signed seed-weighted mean state
features (denominator max(1, seed L1)). Keys project source features, destination
features, relation one-hot, and raw-weight evidence to the same width with tanh.
Scores are their dot product / sqrt(16), plus relation bias, a learned evidence
coefficient, and a learned coefficient multiplying tanh(abs(source seed)).
All trainable maps are shared across interventions and edges.

Evidence is log1p(abs(raw weight)) / max(1, relation maximum log1p(abs(raw
weight))). This is a bounded covariate; source weights are not calibrated
confidence probabilities. Initial evidence coefficient .25, source seed
coefficient 1, relation/null biases 0, private construction seed 819271. Dense
and sparse arms share every initial scorer parameter, candidate and budget.
Each pool contains a null option. Gates are computed once per forward rollout
and are reused for its recurrent updates, with gradients retained.

## Transmission and calibration

For ordinary retained edge e use the inherited coefficient a_e. Define
A_v = sum(abs(a_e)) over retained incoming edges. A routed edge has
b_e = raw_e/(1+abs(raw_e)) * 2 gamma_relation * source_gain_e, with abs(b_e)<=1.
Known signs/directions and learned unknown signs are preserved.

If destination v has n_v routing pools, each receives budget
B_pool = lambda * (.5-A_v)/n_v. Lambda is a fixed FIT-calibration scalar in
[0,1]. The pool contributes B_pool sum_e(p_qe b_e h_qu), and its null contributes
zero. There is no division by gated coefficient mass. Thus total ordinary
absolute gain is at most .5, and with required minima the contraction bound is
rho * max_v(A_v + sum_pool B_pool(1-p_q,pool,0) + .5 I_required) < .8.
Record the actual bound and verify it after updates.

On the fixed FIT monitor (128 identities, seed 142161), measure each routed
arm's first-step optional-message RMS at lambda=1. Set the common target to the
smallest positive RMS across dense/sparse/randomized, and lambda_arm=target/RMS.
Freeze these scalars. This matches initial first-step transmitted RMS; later
state and prediction RMS, effective coverage and sparsity are separately
measured. The calibration cannot undo a null gate's suppression during
training. Abort on zero initial message RMS or absent scorer prediction gradient.

## Assignment control

Seed 730019 creates a fixed cyclic derangement within each destination/relation/
source-kind stratum of size >1. Permute non-null probabilities at application
time; keep null weights, probability multiset, topology and coefficient signs.
Count singleton strata and movable edges. The control retains shared-program
memberships. Different activities and coefficients can produce different
late message RMS and coverage; report those differences. It measures optional
assignment specificity conditional on retained process biology.

## Numerical and execution gates

Unit checks cover simplex values/gradients against a dense sorting reference,
double-precision gradcheck, the null limit, weak single-edge coefficients,
vectorized/explicit-loop rollout values and gradients, required components,
stress masks, known and unknown signs, checkpoint compatibility and the gain
bound after updates. Packed entmax uses bisection (26 float32 iterations) with
the analytic backward; solver history is absent from autograd.

Replay the unchanged parent first at its recorded depth 12. FIT-only integration
compares depths 2/4/8/12 for routed state, deployed predictions and full-objective
parameter gradients on the same fixed 32-query FIT batch. Select the smallest
common depth passing relative state error <=1e-4, prediction RMS error in FIT
reference units <=1e-5, and whole-gradient relative error <=1e-3 versus depth
12; also require router-gradient relative error <=1e-3. If none passes, use 12.
Report timing and sensitivity at every depth. This selects numerical accuracy,
with no accuracy-score selection.

Keep CUDA data, features, indices and parameters resident after loading. Reuse
resident episodes, evidence and contracted decoder; use packed gather/scatter
operations. Every diagnostic/training invocation is capped at 90 seconds.
Run stages through Actions on `[self-hosted, linux, x64, rico-l4]` with existing
concurrency and `cancel-in-progress: false`. Save completed arms independently.
Check actual full-objective CUDA forward/backward timings, peak allocation,
AG/backbone/U/V/router gradients and updates, null mass, active edges, effective
coverage, state change and prediction influence.

## Reporting and decision

Report initial/final, program-disabled and program-propagation-disabled
TUNE/HOLD for every arm. Save per-identity scores, replayed checkpoints, hashes,
paired differences and conditional identity-bootstrap intervals. The intervals
describe one seed/parent, not training variability. HOLD is development evidence.

Advance only if the router has bounded measurable influence and useful
gradients, remains stable, and improves over dense/direct and assignment
controls. A weak or negative result preserves the shared/direct-program
architecture. This screen establishes neither final generalization nor a
complete retraining from inputs. Learned gates provide predictive attribution.
