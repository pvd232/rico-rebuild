# Stage 1 implementation review

Base: edd080b3fbf3e82d04cc799628e3f048c7bf70aa.
Candidate: task-only response_objective package, its test file, and the added
coefficient_stage1 branch of the existing registered workflow.
Reviewer: implementing assistant; this is not an independent second-person review.

## Contract checked

Observed-effect and matched-control sources are different named arms. Teacher
and values stay fixed. Every encoder is initialized from the same per-seed RNG.
No old encoder is reused with a new key basis. FIT references exclude self;
TUNE donor references use FIT donors only. Calibrated temperature is computed
AFTER self masking. LossWeights defines every optimized scalar and explicitly
assigns zero weights to monitoring terms. autograd.grad observations must leave
parameter buffers/RNG/optimizer updates unchanged. Parameter gradients are checked
against the actual backward pass before clipping. HOLD response labels are not
loaded until all checkpoint decisions and prediction files exist.

## Counterexamples and repairs before execution

P1, blocking, self similarity: including a FIT diagonal in the adaptive maximum
could change weights even after excluding self from softmax. loss_terms masks
before both operations; the large-diagonal counterexample is in the test suite.

P1, blocking, diagnostic contamination: TUNE backward could write optimizer .grad.
derivative_ledger uses autograd.grad; run_one rejects any populated buffer before
FIT backward. Eight paired observer-on/off updates and RNG checks are tested.

P1, blocking, source semantics: a tensor named response could still derive from
controls. Each arm saves its precise NPZ field, array hash, transformation and key
hash. The observed arm explicitly reads coefficient_targets_fit. The historical
arm additionally reconstructs the frozen donor block exactly before fitting.

P2, repaired, repeated tensor aliases: TUNE masked_similarity initially aliased
similarity, which conflicted with canonical derivative-boundary naming. A clone
preserves forward values while providing an explicit distinct graph operation.

P2, repaired, misleading updates: diagonal-zero weights produce zero gradients,
not necessarily detached parameters. Records distinguish zero from disconnected;
any disconnected trainable parameter during actual optimization now fails.

P2, repaired, metric timing: observation occurs at epoch 0 and after each completed
update. Loss/PD/TUNE diagnostics refer to the same state; the following optimizer
change is stored separately as next_update.

P2, remaining scope: pure coefficient Pearson is basis-dependent, and supervised
Family64 may differ in FIT/out-of-sample information. These are explicitly
registered later stages, not corrected under the cover of a key-only comparison.

## Validation status at submission

Scoped Ruff checks and formatting pass. Scoped Pyright: zero errors/warnings.
Local pytest collection is blocked by missing h5py in the separate Mac environment;
no dependency installation or local numerical result is claimed. The original
runner environment was checked: h5py, pytest, Ruff and Pyright are present.
The workflow requires all focused tests before training. Verdict: execution gate
pending, not yet accepted. A subsequent journal entry must record the actual
CUDA/test/replay results before this stage is called verified.

The complete in-scope definitions were inspected after formatting. External
preprocessing and the old graph's mathematical correctness are not reapproved
by this review; their immutable hashes define this stage's comparison boundary.

## Stage 1 gate closure / Stage 2 review

Stage 1 at cee4576e8a877a94db5f163b41fefadb9116fc6a passed all eight new tests,
Ruff, Pyright, 18 exact prediction replays, and cloud verification (81 files).
Approve the instrumented coefficient-source experiment within its declared scope.

Stage 2 adds teacher_geometry.py and geometry.py, extends run_one with explicit
teacher references/condition identity, and extends the existing dispatch workflow.
Each teacher remains detached. FIT alone determines the entropy-matched temperature;
TUNE only receives that frozen transform. The new test changes every TUNE effect
and requires unchanged FIT temperature/targets. A second test requires exact teacher
parity for the coefficient reference. Fresh-model initializations and optimization
are unchanged; actual Stage 1 selected-checkpoint parity is an execution gate.
Stage 2 out directories fail if already present; publication follows full prediction
replay. Historical Stage 1 outputs remain immutable. The geometry audit is a separate
read-only CPU analysis, not a GPU training trial or independent statistical test.

All changed definitions have docstrings. Teacher selection and coefficient-key source
are separate recorded fields, avoiding another source/target semantic substitution.
Review covered the complete new modules and changed study/workflow/test paths. The
implementing assistant performed the review; no independent second reviewer is claimed.
Stage 2 verdict: execution tests and replay pending. Its scientific result is unknown.

## Stage 2 gate closure

Execution d217973 / Actions 36198897440 passed ten focused tests, scoped Ruff,
formatting, and Pyright. All three unchanged-teacher controls matched Stage 1
selected weights and policies exactly; all 18 prediction matrices replayed.
Approve this bounded teacher-geometry experiment. The ordinary all-parameter
observer-on/off parity test ran on CPU; CUDA evidence consists of actual per-step
backward-gradient checks, independent inference replays, and the exact Stage 1
control replication. These are not claimed as a complete independent CUDA
trajectory parity test with every diagnostic disabled.

Residual risks: reused TUNE/HOLD selection, only three fixed seeds, fixed in-sample
supervised Family64, fixed key compression, and one entropy-matching convention.
This review does not approve a new production model or certify unseen biological
mechanisms. The next feature-regime audit is an explicit open gate.

## Stage 3 conditional query cross-fit review

Base c5b2420. Scope: crossfit.py, feature_regime.py, query-only routing in study.py,
two focused tests, workflow mode and J006. Implementing-assistant review.
Read all new source and changed consumers after formatting. Existing loss/teacher
implementations are not changed. Every new definition has a boundary docstring.

P1 addressed: replacing family_fit would also replace donor features. The new
query_family_fit override is separate, and a test compares both actual encoder
input paths and TUNE inputs. Verification restores the same arm-specific query.
P1 addressed: PRESS must refit the unpenalized intercept; the centered row-space
solve includes its 1/n leverage contribution. Check explicit n-1 fits at minimum
and maximum leverage; a target-mutation test verifies exclusion for both methods.
P1 scope guard: all-FIT target SVD and normalization make this conditional ridge
cross-fitting only. Every receipt and J006 say so; do not call it full upstream
OOF. Five-fold and LOO separate training-size effects. Donor paths remain fixed.
P2 numerical boundary: float64 ridge reconstruction is checked against pinned
Family64 at max absolute error 0.002, not claimed bitwise. Actual baseline
training must reproduce Stage 2 selected parameters/policies bitwise; the two
fold-derived features retain the frozen all-FIT scale, not a fitted fold rescaling.

Ruff scoped checks and formatting pass; Pyright reports zero errors/warnings.
Twelve focused tests, CUDA baseline parity, prediction replay and cloud publication
remain execution gates before acceptance. Existing research_drafts is untouched.
Reference: scikit-learn TargetEncoder documents cross-fitting train-time supervised
features; common-pitfalls documentation separately warns that preprocessing needs
its own split boundary. Our conditional test deliberately does not conflate them.

## Stage 4 single-loss extension review

Base 2fa36ff. New prediction_loss.py, parameterized objective weights in study.py,
a composite-backward observer test and a separate workflow phase. Each weight is
frozen from canonical INITIAL FIT gradients; no TUNE value is consumed by that
calculation. Parent feature selection is explicitly the recorded mean-TUNE winner.
No feature, teacher or donor replacement occurs inside this comparison.

P1 repaired before execution: the former actual-backward check compared to KL
alone. It now compares to the weighted sum of all active parameter gradients.
The ledger preserves separate FIT/TUNE KL alignment and total-gradient alignment,
so a composite objective cannot be mislabeled as a KL gradient. The new observer
test checks a nonzero MSE weight against real model backward, not merely logits.
Every trained checkpoint and complete receipt stores its exact scalar weights.

P2: inherited spec initially carried the parent's single weight vector. Stage 4
replaces it with explicit weights_by_arm before any fitting, preserving its own
loss identity. New output directories reject reuse. The KL-only model must match
the selected Stage 3 baseline byte-for-byte at the parameter and policy level.
All changed code and tests were read after formatting. Static checks pass;
13 objective tests, baseline parity and fresh-process replay remain runtime gates.
This review is by the implementing assistant and is not independent peer review.

## Gradient-accounting rework after Stage 4 preflight

Rejected execution: c513acb / 36203731993, before any fit. Reviewed the replacement
of the summed-term FP32 reference with autograd of the actual composite scalar.
The per-step actual backward check retains rtol=1e-5/atol=1e-7. A separate normwise
additivity check and recorded residual preserve the term-contribution assertion.
Float64 tests verify algebra at 1e-10 and a deliberately missing active MSE gradient
must fail. This is not permission to loosen prediction replay or ignore a term.
The exact new source/test diff was inspected. Fourteen focused tests and the
three-seed baseline replay remain gates; static checks are rerun before dispatch.

## Fold-consistent donor-feature review

Base c333a5f. Scope: fold_bank.py, fold-bank outputs in crossfit.py, score routing
in study.py, two new tests and an extended target-mutation counterexample.
Training queries retain the exact Stage 3 five-fold features. Only donor Family64
is conditioned on the query's fold. The same encoder processes all folds; TUNE
and HOLD still use the all-FIT donor bank. No fold predictor is averaged at inference.

The explicit-row test checks reordered folded scores and their derivatives in
float64. Target mutation must leave the entire held-fold-generated donor bank
unchanged. Another test checks that folded keys exist only on the FIT path and
that switching back to a control arm removes the folded override. Self masking
still happens before both training and calibrated softmax/temperature calculations.

P1 documentation repaired before submission: the previous query-only docstring
and copied contract said donor features never change. Both now name the declared
fold-bank intervention. Frozen response SVD and normalization remain explicit.
All newly changed code and test definitions were inspected. Static checks pass;
16 objective tests, exact three-seed parent replication, and 12 independent
prediction replays remain the execution gate. No closed nested-pipeline claim.

## Stage 3 and Stage 4 execution gates closed

Stage 3 / 36203231819: twelve objective tests and scoped static checks passed;
all three in-sample controls reproduce Stage 2 weights/policies exactly; eighteen
predictions replayed in a new process. Its summary hash and Viper publication
receipt were checked again when collecting stage3/receipt.json.

Stage 4 / 36203989308: fourteen objective tests and scoped static checks passed;
all three KL-only controls reproduce Stage 3 weights/policies exactly; eighteen
predictions replayed independently. Its collected summary hash matches verified.json
and its cloud publication reports all files verified. The preceding failed test
run is preserved in J009, not counted as a completed experimental comparison.

Approve these bounded executions and evidence records. Neither outcome approves
a performance-improving replacement or closes the full upstream cross-fit question.
The fold-bank experiment is a separate gate with no result asserted here yet.

## Fold-bank execution gate closed

Replacement 36205165940 at 57f2d44 completed successfully. Sixteen objective tests,
Ruff checks/formatting and Pyright passed. Three query-only controls reproduced
Stage 3 selected weights and policies exactly. All twelve selected predictions
replayed bitwise and the collected summary hash matches the verification receipt.
Viper publication reports all files verified at 49baa00b9f05796279c4a6daa1e6c145e629dfa939d0706d8bd553c5345a9683.

Approve the bounded fold-bank test and its negative result. Exclusions remain:
response decoder/SVD and normalization are not refitted within folds; observed
response keys and donor values still come from the common FIT bank. No claim of
fully nested OOF evaluation, independent final-test confirmation, or new biological
mechanism follows from this gate. The interrupted attempt is preserved separately.

## Ranking-reversal diagnostic review

Base e7a3521; scope: ranking_reversal.py, its three focused tests and the dedicated
response-ranking-diagnosis workflow. Implementing-assistant review, not a second
independent reviewer. The changed functions and imported scoring/encoder paths
were inspected. No train() or optimizer is invoked by this diagnostic.

Blocking invariant: a predicted HOLD shift cannot be relabeled observed matched
truth. The analysis reports global targets consistently, explicitly marks the
missing observed matched HOLD target, and limits exact matched-error decomposition
to TUNE. A common additive shift can reverse Pearson ranking; the synthetic
counterexample verifies this instead of assuming it cancels from correlation.
The MSE identity includes its cross term and is tested rowwise. Perturbation
contributions use macro averaging, not cell counts. Bootstrap intervals condition
on selected models; deletion sensitivities are not proposed model selection.

The crossed replay holds checkpoints fixed and applies both previously selected
policies without any HOLD selection. Its own-policy replay must reproduce every
saved matrix exactly. Source and gene/perturbation axis checks precede all scores.
Static Ruff/Pyright checks pass. Execution tests and exact CUDA replays are pending;
acceptance is conditional on those checks. This review does not approve any new
production model or a causal interpretation of retrospective associations.

## Within-FIT strength confirmation review

Base 7d0d3f1; scope strength_confirmation.py, its tests, and the new explicit
workflow dispatch branch. Reviewed by the implementing assistant. The existing
signed-SVD/ridge response-bank fit and linear centered-decoder coordinate projection
were traced; projecting a perturbation mean commutes with this fixed linear
projection, so cellwise refitting is not required to form the mean coefficient.
Original controls and OT remain fixed assay definitions, not response-supervised
features shared across the new test boundary.

Each confirmation perturbation is excluded from response-decoder fitting, both
SVDs, all source/output moment fits, grouped ridge, donor support, optimization,
and checkpoint selection for its own prediction. Inner validation remains separate.
The mutation test replaces confirmation responses by arbitrary large values and
requires every fitted feature/decoder/key array to remain identical. Partition
coverage and disjointness have a separate test. The data passed to run_one do not
contain confirmation coefficients or truth. Only after six frozen selections does
the scoring block inspect those outcomes.

The deliberately omitted shift is recorded rather than presenting this as a full
production replication. Every selected matrix must replay exactly in a separate
process; paired initial weights and all 181 trajectory states are enforced. Primary
strength contrast and thresholds were registered before execution. Static checks
pass; execution tests/replays remain pending. No outcome yet supports the hypothesis.

## Ranking and fresh-confirmation execution closure

Diagnostic 36265063814 / 7d0d3f1 passed its three focused arithmetic tests,
static checks and eighteen own-policy exact CUDA replays. Confirmation
36265835043 / b5046cd passed eighteen split/source-isolation/objective tests,
Ruff and Pyright, and twelve exact fresh-process selected prediction replays.
Both Actions runs are completed/success. Publication receipts report 46 and 66
verified cloud files respectively. Local result copies are checked against their
published SHA256 values rather than inferred from file names.

Approve these bounded diagnostic and confirmation executions. This is implementing-
assistant review, not an independent reviewer or a production-model approval.
All six confirmation fits log 181 states and use paired initial weights; prediction
and trajectory hashes remain bound to the original immutable outputs.

Residual interpretation risks: post-selection retrospective HOLD associations,
only one neural initialization in the three new partitions, overlapping training
sets, fixed assay/control/OT target definitions, and a deliberately zero-shift
confirmation. Bootstrap intervals condition on trained models and do not account
for adaptive research history. No claim that uniform amplitude shrinkage alone
explains a Pearson-score change is supported. No broader GNN causal diagnosis is
approved by this comparison. New journal/equation prose and copies of verified
receipts do not alter the code or inputs that passed either execution gate.

## Radial intervention review — base f0e15b0, J017 working-tree candidate

Scope: radial_geometry.py, radial_study.py, test_radial_intervention.py, the new
registered workflow case, the pinned validation manifest, and J017/theory entries.
This is implementing-assistant review, not a second independent reviewer.

Invariants reviewed: observed-effect keys and fixed donor values remain distinct;
MSE derivatives include both mean reductions; mean/radial/angular sum to the full
cotangent; removing radial cannot remove KL or the mean/angular MSE contribution;
TUNE never supplies a routed optimizer gradient; forks isolate AdamW moments and
step counts; the original validation grid is unchanged; reference selected weights
and policies must reproduce the parent exactly; HOLD labels follow frozen choices.

P1 scientific boundary: native validation82 overlaps current HOLD in 22 names.
Closed for this implementation by a persisted blocked status without reallocating
any IDs. The proposed native-82 training arms remain blocked pending a new split
contract; collecting metadata is not permission to repurpose HOLD responses.
P1 derivative interpretation: differentiating a radial-error scalar would not
remove the radial cotangent of full MSE. Fixed by the stopped local linear term;
forward-value and explicit derivative tests cover the distinction.
P2 optimizer confound: equal raw gradient norms do not imply equal AdamW updates.
Addressed by retaining the MSE-gradient-norm control AND a separately named actual
update-norm control. Deep copies and fresh-process fork replays test state isolation.
P2 zero-radius singularity: retain the centered gradient with zero radial projection.
The constant-prediction counterexample is included in focused tests.

Local Ruff formatting/lint and syntax checks pass. Runtime tests, Pyright, exact
parent replication and numerical replays are mandatory Actions gates before any
result is accepted. No approval of an empirical mechanism follows from those checks.

### Executed verification of the repaired candidate 052fd6c

Run 36272152398 passed Ruff formatting/lint, Pyright (zero errors), and all
22 focused objective/routing tests. All six reference selected checkpoints and
predictions matched the parent exactly. Twelve TUNE/HOLD prediction matrices and
72 isolated optimizer forks replayed exactly. The cloud receipt verifies all 391
published files. Local compact summary bytes match the verified source digest.

Verdict: approve this bounded diagnostic implementation and its replay record.
Scientific outcome: the preregistered radial-specific mechanism gate failed,
because the MSE-gradient-norm control matched or exceeded radial blocking.
This is not approval of a new model, a universal negative result, or a new split.
The amplitude architecture and native-82 resplitting remain outside executed scope.

## Paper-membership replay review — base e2888de, task-scoped candidate

Scope: paper_split_inputs.py, paper_split_audit.py, paper_split_replay.py,
test_paper_split_replay.py and the registered workflow phase. Inspected existing
control-state, transport, nested feature, control-imputation, shift and KL trainers.
The candidate retains only the external/control-only priors across partitions.
It rebuilds response decoder, Family64, keys, control cluster predictor and shifts.
Old HOLD is explicitly reassigned only for the new benchmark. New TEST responses
are absent from the trainable dataset; their separate archive is scored after all
checkpoint selections. Validation targets never become donor values or ridge fits.
Shared controls are removed from the perturbation donor vocabulary, not discarded
from assay baselines. Condition normalization rejects split duplicates and doubles.
Missing genes fail, rather than silently shrinking the authors' test set.

Counterexamples covered: ctrl as a validation perturbation; A+ctrl versus ctrl+A
cross-split alias; double-target condition; changed pinned manifest; held responses
altering nested feature fitting (existing fitted_features isolation test reused).
Reviewed mean projection versus cellwise projection: linear equivalence only;
float32 reduction differences are declared, not bitwise-equivalence claims.
Scoped Ruff and Pyright passed locally after explicit DataFrame narrowing and
sequence-valued membership checks. Runtime tests and prediction replay remain
execution gates on the original L4. This is implementing-assistant review.
AdaPert's matching counts are not promoted to proof of identical author memberships.
Paper target proportions and later onboarding defaults are not used to fabricate
an alleged original split. Native CP4000 and RICO CP10K scores remain distinct.

### Paper replay completion repair and common-test report

Observed defect: the aggregate reference reader used arm while Stage 4 persists
loss_arm. The full data build and all three fits completed before this reporting
exception. The repair reads the exact persisted schema and now validates it before
future training; a focused regression test reproduces the formerly failing shape.
Completion-only execution reads selections_frozen.json, rebuilds scores from the
saved matrices, verifies six prediction matrices and publishes without optimizer
updates. Original weights, policies and dataset hashes remain the authorities.

Inspected paper_split_report.py and callers: both dataset hashes and every consumed
prediction hash are checked, shared IDs are joined uniquely, and all 79 common
cases are included without performance-based filtering. The training-mean baseline
uses training global deltas only. Actual published pickle hash is checked before
loading and all three lists must equal the JSON manifest including ordering.
The common-cohort change is still a joint training/validation/preprocessing-protocol
comparison, not a causal attribution to validation size alone. Neither test surface
selects a model. Tests cover nonunique and empty joins plus reordered identities.
Scoped Ruff/Pyright passed on the repaired candidate; runtime gates remain required.

## Expanded released TRAIN review (J022)

Scope: reviewer is the implementing assistant, not an independent reviewer.
Changes parameterize only membership in the existing paper replay and add a paired
reporter. The default released-only path remains the default. Encoder, losses,
optimizer, policy search, response fitting and control/shift fitting are untouched.
The complement is computed from identifiers, never effect size. Native TRAIN order
is a prefix; all 970 extra genes follow in existing source order. VAL/TEST are exact
ordered copies. Unique source IDs, native-subset coverage, disjointness and complete
coverage are validated. Adding targets does not silently include any current VAL/TEST.

All supervised transforms are refitted by the same input builder with the larger
TRAIN. External priors and controls-only programs are reused as declared sources.
Before training the comparator's saved hashes and the exact global validation/test
truth and gene axes are checked. Test response arrays remain outside data.pt.
Post-selection comparison joins already ordered identical arrays and reports paired
per-gene effects, not an unpaired difference between two test populations.
Conditional bootstrap averages scores across seeds, not model predictions, and does
not count seeds times perturbations as independent data. Its uncertainty is scoped.

Local Ruff and Pyright pass. The unit panel covers source-complement order,
idempotence, invalid/missing/duplicate universes, unchanged evaluation and rejection
of evaluation-donor overlap, truth drift and test-response inclusion. GPU preflight
runs these plus the existing objective and paper-split tests before any fitting.
Previous 733-TRAIN predictions are retained and reused as the comparison control.

Expanded-TRAIN completion review: run 36277943726 passed all 33 focused tests and
four graph-invariant tests. The six selected matrices replayed exactly. Downloaded
summary, comparison, parity, verification, protocol and per-target score files were
checked against their Viper Cloud manifest SHA256 entries. Summary also matches
the independent verified.json hash. Report values are taken from those receipts.
The overall delta equals the mean paired per-target delta to the 1e-12 check.
The positive effect occurs in all three seeds, but the larger canonical-seed effect
is reported rather than hidden. Means in the results are means of per-seed scores.
The exclusion explanation records direct source filters and the 1,092 count, while
not attributing every omitted gene to a failed criterion without the source table.

### Released-733 loss panel review (J024)

Code review checks: reused prepared input hash and parent summary verification;
disjoint axes and no held-out response tensor in training dictionary; source
teacher-contract equality; initial-weights helper reused without changes; exact
KL trained-weight/policy/prediction parity; identical seed initialization for all
arms; same-state inherited gradient accounting; arm ranking frozen before test
scoring; raw per-seed predictions scored before any across-seed averaging.
Tests reject duplicate axes, test-response-bearing dictionaries, incorrect cohort
size, altered control weights/policy, and nonzero paired differences for a noop.
Local scoped Ruff/Pyright and 23 split/objective tests passed. Independent replay
and original-L4 checks remain in the Actions gate. Review is by implementing
assistant, not a claim of independent human/second-agent approval.

### Completed released-loss and GEARS membership review

Run 36280650981 passed the scoped checks, restored the prior KL control exactly,
and replayed all 18 prediction matrices in a fresh process. All loss variants use
the same immutable 733-row donor library and observed-response-derived keys.
Validation ranking is retained even though TEST favors added MSE. The result is
not selected or described as the expanded 1703-donor model.

The GEARS comparison executes the inspected authored splitter rather than a
handwritten surrogate and cross-checks both pinned implementations on 10 cases.
Native condition labels require suffix normalization before comparing gene names;
the initial audit assertion caught this boundary and was corrected without
relaxing membership assertions. Published split proportions, later reproduction
code, actual TxPert manifests and original figure caches are explicitly distinct.
No recovered-paper-cache claim is made from a seed or equal cardinalities alone.


## Expanded validation search — implementation review

Separate immutable Candidate/TrainingSettings declare loss ratios, teacher/key
scales and optimization. Existing defaults retain arithmetic; core loss accounting
and complete same-state FIT/TUNE histories stay enabled. Explicit temperature
policies are a research wrapper: production calibrated_weights is unchanged.
Tests cover legacy readout bit equality, explicit softmax and gradients, immutable
input binding, loss warmup and bounded named trials. The real-data control gate
compares all trained tensors, retrieval policy and both saved prediction matrices.
No training-set rebuild or test-informed parameterization occurs. Test outputs
remain a post-ranking report. Review is by implementing assistant, not a second
independent reviewer. Complete replay/checks are required before a result is accepted.


## Query weighting review

Weights are computed exclusively from FIT global targets, clipped to [.25,4]
relative to the FIT median, and normalized to average one. No donor is deleted
or given a selection bonus. Optional query weights affect active training losses,
not reported macro metrics. The default branch remains byte-level replay-gated.
Tests verify manual row-weighted KL, finite gradients, unweighted metric reporting,
FIT-only construction and immutable donor tensors. The reference comparison and
all final outputs are revalidated in a fresh process.

### Soft-teacher/key refinement review

Reviewed the existing uncommitted key_geometry/study/validation_search changes
before registration. No matched-control coefficient is consumed. The decoded
metric factor is constructed with eigenvalue square roots and satisfies L L.T=G;
projecting C L therefore preserves full decoded centered-gene inner products
before SVD truncation. Zero-variance dimensions have the declared epsilon floor.
The default branch still reads the original frozen key bytes without recomputing
SVD; a unit test separately verifies coefficient_white reproduces legacy keys.

Donor identity overrides are consumed in both forward_trace and predict. A new
forward-versus-prediction test checks numerical equality and separately inspects
query/key slices, preventing the prior failure of modifying only one consumer.
All added key transforms are fitted on FIT rows only and saved in provenance.
Reference parity must reproduce teacher_soft from run 36283211653 in all seeds.
The observer's same-state loss/gradient ledger and fresh-process replay remain
mandatory. No default settings or production artifacts are modified by a trial.
This is implementing-assistant code review, not independent external review.

### Interrupted-run recovery and readout calibration review

The recovery helper only accepts a complete control matching dataset bytes,
full candidate configuration, objective weights, seed and each artifact digest.
Epochs must span zero through the declared budget without gaps. After copying,
the existing reference parity checks still execute; no failed check is bypassed.
The interrupted incomplete trial remains untouched and is repeated in a new run.

Readout calibration reconstructs the parent's validation-selected candidate,
including key transforms and donor-only scaling, and first checks beta=1 against
saved predictions exactly. A single scalar is selected across seeds using only
validation scores. Test truth is read after a persisted selection marker. The
separate replay reconstructs the entire selection curve and six predictions.
The calibration can improve the final prediction without improving donor learning;
those outcomes must be reported separately. This is implementing-assistant review.

## Original-split final replay — preflight review

Implementing-assistant review: isolate a driver rather than mutate expanded
input constants. Confirm disjoint original axes, exactly1427 donor values,
absence of HOLD truth in training tensors and equality of removed query aliases.
Discard inactive control-derived key bank from the derived dataset; only observed
effect keys are consumed. Donor identity override uses the same shared bind,
forward and prediction functions already covered by donor-key tests. Same-state
FIT/TUNE five-term derivative ledger remains active for every epoch.
Historical KL and low-MSE arms require exact weights, policy and predictions.
New low-MSE weights use original FIT-only calibration after the representation
change; do not reuse expanded numerical lambda. Readout beta=.75 is an explicitly
fixed transferred secondary statistic, not an original-split optimization result.
Test scoring follows persisted validation selection; verification replays all36
matrices in a fresh process before immutable cloud publication. Preflight found a
NumPy keyword-expansion stub conflict; the archival arbitrary-key call is typed
explicitly without changing numerical computation. User draft files are untouched.

## Original-split final replay — completed review

Exact KL and lower-MSE control parity passed on the L4, not only CPU mocks.
All36 selected predictions replayed, and all160 snapshot files verified. Readout
beta=.75 is reported as fixed transfer, not a fitted original-split winner. The
result reverses the portability assumption for donor Family64 removal; report
that negative transfer rather than overwrite the old model or change selection.
The comparison audit confirms both test strength histograms, identical shared
truth arrays and model-specific scores on the79 common unseen perturbations.
A separate fixed456-common-TRAIN mean is explicitly descriptive, not a competing
optimized model. Cross-protocol exposure of22 original-HOLD genes during prior
released validation selection is disclosed. The diagnostic report/source/records
are verified in snapshot b41f9a8f096b2e9c551e6568ab3984ba7dbcdf30acb9d7b69349a38304642eef.
Report publication uses an archived copy of the existing publication helper after
an active-checkout package import was unavailable; no model fitting was repeated.

## Paired finishing pass review — pre-execution

Reviewed new paired_finishing_pass.py as an isolated orchestration layer. No
changes to the encoder, loss equations, optimizer update, donor values or existing
input producers. Reuses Candidate/bind/calibrate/run_one and their tested gradient
accounting. Both training and inference remove only donor Family64 and use the
same reconstructed FIT-only decoded-white key map. Serialized maps are checked
again during independent inference replay.
Source data, source summary verification, isolated test targets and parent cloud
receipts are authenticated before fitting. Original baseline has a parameter,
policy and prediction bitwise-parity gate against the accepted checkpoint. All
candidate initializations are paired. Exact two-stage selection barrier prevents
new test truth from informing either panel ranking. This does not erase prior
cross-protocol development exposure.
Tests cover exactly30 fits, fixed architecture, one changed lever per alternative,
identity with the user-accepted original configuration, finite validation scores
and incumbent retention on ties/regression. Both panels retain scalar shift1.0;
no readout retuning or expanded candidate generation follows the results.
This is implementing-assistant review, not independent external review.

## Paired finishing pass review — completed

Scoped Ruff/Pyright and36 focused tests passed before dispatch. The existing
four graph-invariant tests also passed in Actions. Thirty fits completed with
180 updates each; all60 selected matrices and stored key transforms replayed
exactly in a fresh process. Both final selected presets were independently
rescored with direct NumPy float64 Pearson calculations and matched exactly.
The local compact receipts match their251-file verified model cloud manifest.
Original validation chooses ratio .20; expanded validation chooses ratio .10.
Both preserve the accepted response-only architecture and use shift scale1.0.
The test-favorable warmer-softmax recipe is recorded, not selected after looking
at test. The original mean-HOLD threshold is explicitly unmet, despite the
canonical seed crossing .570. No statistical equivalence or global optimum claim.
A new branch-only workflow could not be dispatched (404 before execution), so
the registered existing workflow was used without changing the protocol. Its
training/replay/cloud step succeeded; a later duplicate artifact upload failed
on GitHub storage quota. No training was repeated to change the job status and
no historical GitHub artifacts were deleted. Verified Viper is the primary
archive; only the redundant finishing-phase GitHub upload is now skipped.
Review scope remains implementing-assistant review, not an independent review.

## Frozen warmer-stack source retest review (J045)

Scope: new frozen_source_retest module/tests and existing workflow dispatch phase.
No changes to the shared forward pass, training loop, objective or frozen config.
Reviewed donor-source aliases so checkpoint key_source records the actual arm,
not the old internal observed-key transport label. Observed/control comparisons
must not replace coefficient_fit, teacher references, measured values or shifts.
Original control coefficients authenticate the original response bundle; expanded
controls use actual saved OT control_means and the centered-decoder ridge1e-3 map.
Both are axis-checked against unchanged FIT values/decoder and independently
compressed on FIT. No observed validation controls become inputs or fit statistics.
Identity-only explicitly restores donor Family64, rather than silently labeling
all-zero keys identity-only. Zero-information readout uses a uniform full bank,
not arbitrary top-k tie breaking. Numeric MSE weights are frozen across sources;
initial-gradient ratios will reveal any source-dependent optimization scaling.
Tests cover source separation, exact observed bind, control projection, independent
transform replay, identity-only routing, unknown-source rejection and recipe lock.
Both cohort checkpoint choices are frozen before test scoring. No automatic
promotion from small validation differences. This is implementing-assistant
review, not a claim of independent external review.
