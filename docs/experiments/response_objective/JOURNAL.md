# Response-objective research journal

## J000 — registration, before new training

The user requested a theoretical and empirical coefficient-source determination,
a complete executable loss definition, real-time FIT/TUNE term diagnostics,
reviewed code, and cumulative evidence-driven refinement. The prior control-key
model is retained only as a named comparator. Its previously reported graph
failure cannot be assigned to the intended observed-effect-key model.

Owned boundary: response_objective package, its focused tests, registered Actions
entry point, and this journal. Existing research_drafts/ is unrelated and preserved.
No previous measurement is rewritten. Protocol: [PROTOCOL.md](PROTOCOL.md).

Evidence already established: control_coefficients_fit encodes matched-control
means; coefficient_targets_fit encodes observed effects. The earlier controlled
initialization test removed the first-step graph gradient delay without recovery.
FIT and TUNE errors diverged under the old key path. Relevant preserved reports:
[feature derivation](../../../provenance/alphagenome_context_pair/fit_response_derivation.json)
and [learning audit](../ag_learning_audit.md).

Decision: compare key source before changing the teacher, readout, architecture,
or losses. Train fresh encoders so the old coordinate system cannot contaminate
the comparison. Measure all prospective losses but optimize donor KL only in v0.
Status: implementation and validation in progress; no new empirical claim yet.

## J001 — coefficient-source screen completed

Actions 36197607319, code cee4576e8a877a94db5f163b41fefadb9116fc6a:
9 fits, 180 updates each, 181 logged states per fit, both FIT/TUNE at every state.
The existing four graph tests and all eight new objective tests passed; Ruff and
Pyright passed. All 18 selected prediction matrices replayed bitwise. Viper
snapshot 3cfb242d32ed18b9f0df7ea39ffc5800bc408026d7f16d00b38f7112872f69a1,
81 cloud-verified files. The Stage 1 execution gate is now accepted for this scope.

| Donor input | Mean TUNE PD | Canonical HOLD PD | Mean HOLD PD |
|---|---:|---:|---:|
| Observed-effect SVD64 | 0.338295957 | 0.570389517 | 0.569780011 |
| No middle block | 0.337903468 | 0.571323209 | 0.570442739 |
| Matched-control SVD64 | 0.336879030 | 0.571173942 | 0.570609196 |

Observed-effect keys improve TUNE in all three seeds; mean gain 0.001416927.
They lower HOLD in all three seeds; mean difference -0.000829185. Conditional
paired perturbation-bootstrap 95% interval for HOLD difference is
[-0.002654159, 0.000761745]. This conditions on the selected, trained seeds and
is not an independent-test or model-selection-adjusted interval. Result:
semantic correction is supported as the proper effect feature; a performance
improvement is NOT established. No universal source superiority is concluded.

## J002 — geometry audit, no model refitting

The centered decoder Gram matrix is not identity: diagonal range 1.09436–8.24189,
off-diagonal Frobenius norm / total Frobenius norm 0.583259. Flipping alternating
coordinate signs together with decoder columns leaves decoded profiles exactly
unchanged but changes the legacy coefficient-Pearson teacher by mean row total
variation 0.0203985. Coordinate Pearson is therefore not a basis-invariant proxy
for decoded gene similarity in this actual artifact, not merely in a toy example.

Observed-coordinate reconstruction itself gives matched-gene PD 0.670471 on FIT
and 0.590729 on TUNE. The perfect coefficient-teacher readout gives global TUNE
PD 0.455463. This is a privileged reference, not an achievable upper bound. The
coefficient representation is lossy; raw donor values are not replaced by its
reconstruction in any preceding fit.

Evidence: [geometry and conditional intervals](../../../provenance/response_objective/stage1/geometry.json).

Decision before Stage 2: retain observed-effect keys (the intended effect semantics
and Stage 1 TUNE winner), and change ONLY the teacher's similarity geometry.
Compare coefficient Pearson, reconstructed-gene Pearson, and measured matched-gene
Pearson. Match average teacher entropy on FIT by a FIT-only scalar temperature;
freeze that temperature for TUNE. This controls concentration without consulting
validation labels. Train the same fresh encoder for 180 updates and the same three
seeds. The coefficient-teacher reference must reproduce Stage 1's observed-key
checkpoints and policies exactly. Loss weights remain KL-only; no reconstruction
term is added yet. This is the preregistered geometry stage, not a new architecture.

## J003 — teacher-geometry comparison completed

Actions 36198897440 at d217973. Nine additional fits, 180 full updates and 181
observations per fit. Ten focused tests passed (including FIT-only temperature
and baseline-teacher parity); Ruff and Pyright passed. The three coefficient-
Pearson baseline checkpoints reproduce Stage 1 selected weights and policies
exactly. All 18 selected prediction matrices replayed bitwise. Viper snapshot
1108eeff362ee5656c29467e32f8c36ef382a08ffe8c6949888b3c37fdfcd172 contains 84
cloud-verified files. All candidates below use OBSERVED EFFECT donor keys.

| Teacher similarity | Mean TUNE PD | Canonical HOLD PD | Mean HOLD PD |
|---|---:|---:|---:|
| Reconstructed-gene Pearson | 0.341997786 | 0.570767845 | 0.570064394 |
| Coordinate Pearson | 0.338295957 | 0.570389517 | 0.569780011 |
| Measured matched-gene Pearson | 0.336752572 | 0.567233048 | 0.567676934 |

The reconstructed-gene teacher uses tau=0.0456579001; the measured-gene teacher
uses tau=0.0271708225. Both match the coordinate teacher's mean FIT entropy
3.71053624 within 1e-5, using no TUNE-fitted calibration. The reconstructed-gene
teacher improves mean TUNE by 0.003701829 and mean HOLD by 0.000284383 versus the
observed-key coordinate-teacher baseline. TUNE improves for every seed; HOLD
improves for two seeds and worsens for the third. Its mean HOLD remains below
that of the historical control-key reference. This is a supported TUNE-selected
geometry change, NOT an established overall HOLD-performance improvement.

Current research loss: response-loss-v1/decoded_effect_pearson. It remains
KL-only; its target neighborhood is now measured using the reconstructed gene
profiles C B^T, rather than Pearson across arbitrary coefficient axes. Direct
measured-effect teacher similarity loses in this bounded matched-entropy test.
No conclusion against direct gene-space prediction losses follows: changing a
teacher distribution is not the same intervention as adding a decoded loss.

## J004 — trace interpretation and next gate

Stage 1 observed-effect keys still overfit after their early selected checkpoints.
At epochs 30 -> 180, mean FIT KL is 1.707028 -> 0.628411; fixed-policy FIT PD is
0.410275 -> 0.436300. TUNE KL is 2.829117 -> 3.190257 and TUNE PD is
0.337797 -> 0.327142. Mean FIT/TUNE KL gradient cosine at epoch 60 is -0.102768.
This is a local gradient disagreement, not proof of the cause or a counterfactual
AdamW update. The trace now makes this distinction measurable rather than inferred.

Next gate: audit supervised Family64 and all query-side preprocessing for FIT
in-sample versus unseen feature construction, then compare out-of-fold features
without simultaneously changing teacher geometry or loss weights. Only after
that gate should a separately registered multi-term prediction loss or graph
co-adaptation be tested. Those later experiments have NOT been executed here.

The first two stages are complete; the larger objective-optimization program is
ongoing, not declared globally solved. The empirical question has narrowed to
transfer and objective/feature interaction. Every subsequent trial must append
its hypothesis, source contract, weights, budget and decision rule before running.

## J005 — resumed source review and artifact verification

Reviewed the six response_objective source modules and focused tests at
7b68e31bc4ed8e6d9de3d10e9dc7cfb92882ce29 against the recorded equations and
protocol. Both registered Actions runs report completed/success. A read-only
check on the original runner rehashed both summary files and all 18 epoch logs;
every log contains precisely epochs 0 through 180. The saved verification
receipts report 18 exact selected-prediction replays per stage, and publication
receipts report 81 and 84 cloud-verified files respectively.

Coverage clarification: these stages trace the standalone shared Hopfield
encoder, not a newly trained biological GNN. The inspected FIT operator graph
contains 90 reachable autograd nodes, six loss roots including total_loss, and
33 named tensor boundaries. Derivative ledgers cover every encoder parameter
and named activation in both query and key passes at every epoch. Internal
operator connectivity is exported; dense Jacobians and every internal tensor's
individual derivative array are not stored. Fixed preprocessing is provenance,
not a differentiable operation in these runs.

This resumption did not repeat fits, alter loss weights, substitute artifacts,
or produce a new score. The Stage 3 feature-regime gate remains open. The valid
claim is a verified coefficient-source and teacher-geometry comparison with a
measurable generalization gap, not a completed optimization of all architectures.

## J006 — query-feature cross-fitting registration

Stage 3 first isolates the supervised ridge in Family64. The production builder
fits the grouped ridge on all FIT responses and returns fitted values for FIT;
TUNE/HOLD receive predictions. We will compare the pinned in-sample query
features with leave-one-out PRESS and deterministic five-fold query predictions.
Only the FIT QUERY identity changes. FIT DONOR identities, observed-effect keys,
decoder-aware teacher, predicted shifts, three seeds and 180 updates stay fixed.
A fresh matched baseline must reproduce Stage 2 selected parameters and policies.

This is CONDITIONAL cross-fitting of the supervised ridge, not full upstream
nested cross-validation: the response decoder, response target SVD/whitening,
source-feature scaling, output scaling and donor feature bank remain frozen.
Five-fold prediction removes every response target in the query's fold from the
ridge fit. PRESS removes the query's own target. Their mapping stays in one
coordinate system; independently refitting and concatenating rotated SVD outputs
would be an invalid feature comparison. This scope will remain in every receipt.

Before scoring, test deletion against explicit refits, target-perturbation
invariance, separate query/donor routing, and unchanged baseline replay. Record
leverage, feature variance, prediction quality, all FIT/TUNE loss trajectories,
and HOLD only after selecting all checkpoints. No new loss weight is introduced.
The decision threshold remains +0.001 mean TUNE PD; report all paired HOLD scores.
A negative result closes this ridge-only hypothesis, not every upstream feature
path. Prepare a separate direct-loss protocol while execution runs; do not silently
mix feature changes with objective changes.

## J007 — next single-term ablation registered while Stage 3 executes

Stage 4 may run only after Stage 3 passes replay. It will inherit the query-feature
arm selected by mean TUNE, not by HOLD. Keep observed-effect keys, decoded-effect
teacher, donor values, architecture, optimizer and 180-update budget unchanged.
Compare KL alone against KL + lambda * matched-gene MSE at two strengths.
Define lambda from the canonical seed's INITIAL FIT parameter-gradient norms:
0.1 or 1.0 times ||grad KL|| / ||grad MSE||. Freeze those two scalar weights before
training any arm; reuse them for all three seeds. This is an initialization-based
scale convention, not adaptive GradNorm or a guarantee of balanced later updates.

This direct decoded term avoids the predicted-shift subsystem in its training
target. The input audit confirms that all splits use predicted control and shift
for evaluation, but the FIT prediction heads themselves are not cross-fitted.
KL and matched-gene MSE do not differentiate through or train that fixed shift.
Those remaining all-FIT producers are not silently described as OOF.

Extend the ledger to compare the actual weighted total gradient against backward,
while keeping KL-gradient alignment separately named. Test composite-loss tracing
and observer noninterference. The KL-only arm must reproduce the selected Stage 3
checkpoint/policy exactly. Preserve the original fixed-policy diagnostic grid;
select checkpoints and loss weight by TUNE; report all HOLD outcomes afterward.
A failed baseline gate stops the stage. The scientific conclusion is conditional
on this feature regime and fixed budget, not an optimized universal objective.

## J008 — Stage 3 completed; ridge-only cross-fitting does not improve prediction

Actions 36203231819 at 2fa36ff completed nine fits and all 18 exact prediction
replays. The three in-sample controls reproduce Stage 2 selected parameters and
policies exactly. Twelve focused objective tests and static checks passed.
The Viper snapshot is fffd9f481e936ad128d33acbf6a6d41885ec32042c2ce2ab196e074f5283b014.
Full source contracts, scored results and cloud receipts: stage3/receipt.json.

| FIT query construction | Mean TUNE | Canonical HOLD | Mean HOLD |
|---|---:|---:|---:|
| Original in-sample | 0.341997786 | 0.570767845 | 0.570064394 |
| Five-fold ridge prediction | 0.341978891 | 0.568503707 | 0.565997994 |
| Leave-one-out ridge prediction | 0.340185947 | 0.569133977 | 0.567579845 |

The fixed ridge has effective degrees of freedom 99.874 and median self leverage
0.051985 (maximum 0.455055). Explicit deletion checks differ by <5e-17.
Reconstruction of the original features differs by at most 4.20e-5. Mean feature
axis standard deviation is 1.400 in-sample, 0.780 leave-one-out, and 0.700 five-fold.
This establishes appreciable self-target dependence and a feature-distribution
change. It does not establish that removing that dependence improves transfer.
The five-fold TUNE difference is only -0.0000189; its mean HOLD loses 0.0040664.

Keep in_sample for the separately registered Stage 4 loss comparison, by TUNE.
Do not close the broader upstream feature audit: SVD, normalization, donor-side
supervision and control prediction remain outside this conditional deletion test.
Accept this execution gate, not a universal negative result for cross-fitting.

## J009 — Stage 4 preflight failure and gradient-accounting repair

Run 36203731993 stopped at the new test before training. Summing separately
backpropagated FP32 term gradients differed from differentiating the weighted
scalar by 2.94e-6 in two of 3,528 fixture entries. The old entrywise comparison
was an inappropriate reference near cancellation; the failed receipt is retained.
The repaired observer separately differentiates the actual weighted scalar for
the existing per-step backward check. It ALSO logs and checks the discrepancy
against the sum of term gradients, scaled by the sum of component norms.
The algebraic fixture is now float64 and uses a tighter 1e-10 tolerance.
No prediction replay tolerance or model objective has changed. Rework is subject
to the next execution gate; no failed-run score exists.

## J010 — remaining donor-feature path and paired fold-bank test

The query-only test leaves an identifiable supervised path in the donor bank:
if F = H T, donor row j contains H_ji T_i even when query i uses its deleted-row
prediction. Therefore its negative result cannot close the feature-information
question. Register a second, stronger conditional comparison: five-fold QUERY
features alone versus the SAME five-fold query features with each query fold's
ridge model also producing ALL donor identities. Each fold excludes all of its
response targets from that ridge. The decoded-effect teacher, observed-effect
key block, donor values and v1 KL loss remain fixed. One shared Hopfield encoder
is trained; deployment uses the ordinary all-FIT family predictor and donor bank.

This still conditions on frozen response SVD, normalization and raw target basis;
it is not complete nested reconstruction of the entire biological preprocessing.
Compare two arms x three seeds x 180 updates. Query-only controls must reproduce
Stage 3 five-fold selected weights/policies exactly. Test the folded similarity
against an explicit loop and test that changing a held fold's targets cannot
alter any donor feature generated by that fold's ridge. Record actual losses and
gradients on both paths. No outcome from the separately running MSE trial chooses
this experiment's loss, feature scale, donor support or evaluation policy.

## J011 — direct decoded-MSE loss comparison completed

Run 36203989308 at c333a5f passed fourteen focused tests, static checks, exact
three-seed KL-only parent replication and eighteen independent prediction replays.
Viper snapshot: 2cfcce3faaf1e93a499e854ef2c67ea8b8b646988423f20bb8c5b84b47ba6df4.
The initial failed test run remains documented in J009; it trained no models.
All nine successful fits use the same in-sample Family64 and observed-effect keys.

| Objective | Mean TUNE | Canonical HOLD | Mean HOLD |
|---|---:|---:|---:|
| KL only | 0.341997786 | 0.570767845 | 0.570064394 |
| KL + lower MSE weight | 0.343744910 | 0.568641896 | 0.570097345 |
| KL + higher MSE weight | 0.344633463 | 0.566808454 | 0.567462369 |

The actual MSE weights are 684.3422822566295 and 6843.422822566295, calibrated
from initial FIT parameter-gradient norms KL=9.106074333190918 and
MSE=0.0013306315522640944. They set initial gradient ratios of 0.1 and 1.0,
not loss coefficients of 0.1 and 1.0. They remain fixed for all epochs and seeds.

The higher weight wins TUNE but loses 0.002602024 mean HOLD versus KL alone.
The lower weight improves mean HOLD by only 0.000032952 while canonical HOLD
falls. Neither is an established overall improvement. Retain the distinct loss
versions and negative evidence; do not promote a production objective from this
TUNE increase. Fold-bank Stage 3b remains an independently registered KL-only test.
Full scored records and verification are in provenance/response_objective/stage4.

## J012 — fold-bank run interrupted by runner process loss

Run 36204679058 completed the three query-only controls, each reproducing Stage 3,
and wrote epochs 0 through 169 for the first fold-bank seed. At 00:29 UTC, the
original VM was still running but Runner.Listener, Runner.Worker and the training
process were absent; the last epoch file update was 00:25:36 UTC. The inspected
worker/listener logs ended without a recorded termination reason. This is not a
completed negative experiment and no HOLD result is attributed to it.

Cancellation and force-cancellation requests were submitted for the stale run.
The existing original runner was restarted, and unchanged source revision 57f2d44
was dispatched as 36205165940. The interrupted
output directory is preserved. The partial seed did not save optimizer state,
so the replacement reruns the small six-fit panel rather than claiming an exact
resume from epoch 169. No source, loss, checkpoint policy or data changes were made.

Latest dispatch check: GitHub still reports the interrupted run as in_progress,
although its worker and trainer are gone; the replacement run is pending with no
job yet assigned. Runner.Listener is connected and listening again. The recorded
status is pending, not training or completed. Cancellation requests have not yet
produced a terminal server-side state. See stage3b/dispatch_status.json. Stage 3
and Stage 4 results above are complete and independently verified; this queue
condition does not invalidate them. Do not infer a fold-bank score from controls.

## J013 — fold-consistent donor comparison completed

Replacement run 36205165940 at unchanged source 57f2d44 completed all six fits.
All three query-only controls reproduce Stage 3 selected parameters and policies
exactly. Twelve selected TUNE/HOLD prediction matrices replayed bitwise, and all
published files were verified in Viper snapshot
49baa00b9f05796279c4a6daa1e6c145e629dfa939d0706d8bd553c5345a9683.
This completion supersedes J012's pending status; its interruption record remains.

| Five-fold feature routing | Mean TUNE | Canonical HOLD | Mean HOLD |
|---|---:|---:|---:|
| Query only | 0.341978891 | 0.568503707 | 0.565997994 |
| Query and fold-consistent donor identities | 0.340330855 | 0.566788327 | 0.564508702 |

Conditioning the donor ridge on the query's fold decreases mean TUNE by
0.001648035 and mean HOLD by 0.001489291 against the query-only control. It does
not rescue the negative query-only comparison. This is a negative result for
these conditional feature interventions under the registered objective and budget.

The regression excludes a fold's targets; the measured donor responses and
observed-effect key block still use the common FIT bank with self donors masked.
In particular, this is not a held-fold-restricted memory experiment. Response
SVD/decoder and normalization remain fixed, so the result does not claim that
full upstream nested cross-fitting has been completed or universally disproved.

Three comparisons now completed: query features (9 fits), direct matched-MSE
loss (9 fits), and fold-consistent donor features (6 fits). Every fit logged epoch
zero plus all 180 updates, and every selected prediction replayed. No supported
overall HOLD gain emerged. The equation, code, failed preflight, interruption,
and complete receipts remain indexed in this journal and the provenance tree.

## J014 — retrospective ranking-reversal diagnosis

User authorized diagnosis of saved prediction ranking reversals, followed by a
fresh FIT-only confirmation rather than another architecture or loss sweep.
Boundary: Stage 4 saved KL-only and two matched-MSE checkpoints; all three seeds.
Existing HOLD outcomes are development evidence, not independent confirmation.
Report global scoring with and without the COMMON predicted shift, perturbation
contributions, paired uncertainty, response magnitude/cell-count strata, and a
checkpoint-by-retrieval-policy crossed replay. Do not refit using HOLD.

Source inspection found actual matched targets only for FIT/TUNE. The bundle's
`gene_shift_hold` is a prediction, not observed HOLD shift. Consequently subtracting
that field from HOLD truth must NOT be labeled observed matched-response truth.
Report shift-removal scores against the same global target explicitly. FIT/TUNE
allow the additional genuine matched-target and error-cross-term decomposition.
An initial read-only inspection already finds opposite TUNE/HOLD effects before
adding the shift, and a change in TUNE-selected retrieval regime for the stronger
MSE arm. These are exploratory observations, not preregistered confirmations.
Freeze any subsequent internal-partition hypothesis and prediction rule before
its fits. Preserve existing artifacts and record hashes for every consumed file.

Dispatch correction: the separate new workflow was not registered on the default
branch and returned HTTP 404 before any job existed. Reused the already registered
workflow with an explicit ranking_audit input; no data or scientific choice changed.

## J015 — response-strength hypothesis and FIT-only confirmation registration

Diagnostic Actions 36265063814 completed the saved-prediction audit and exact
own-policy replays. Removing the predicted shift leaves a +0.001311 TUNE versus
-0.002437 HOLD difference for stronger MSE. Holding the KL-selected retrieval
policy fixed also retains the reversal. The policy change partially rescues HOLD.
Under FIT-defined global-response-norm quartiles, stronger MSE helps the weakest
bin on both splits and harms the stronger half. The weakest-bin counts are
85/357 TUNE and 18/273 HOLD; stronger-half counts are 170/357 and 205/273.
This association is retrospective, not yet a confirmed generalization mechanism.

Before new fits: construct three disjoint confirmation folds inside original FIT
using RNG 9262601. For each fold, reserve 20% of remaining perturbations for inner
validation using RNG 9262701+fold. Train paired KL-only and KL+MSE models, canonical
initialization 123457, exactly 180 updates. Refit the response decoder, coefficient
projection, source normalization, Family64 ridge, key SVD and feature moments on
inner training only. Donor memory contains inner training only. Use the existing
TUNE search on the inner validation, never the confirmation fold.

This is a ZERO-SHIFT confirmation, isolating the matched-response generator.
Primary prediction is the raw donor mixture scored against global delta, the same
zero-shift surface used above. Actual matched PD and oracle-shift global PD are
secondary diagnostics. No new control/shift predictor is introduced. The fixed
MSE calibration rule sets its initial FIT gradient norm equal to KL, then freezes
its scalar weight; no HOLD or confirmation outcome chooses weights or thresholds.
Primary hypothesis: MSE-minus-KL improvement is larger in the lowest response-norm
quartile than the stronger half; report all bin signs, not merely that contrast.
Thresholds come from each inner training partition. No production promotion follows
from this diagnostic. Preserve source targets and report that controls/OT define
fixed assay targets, whereas response-supervised feature fitting is repeated.

## J016 — ranking reversal localized and strength trade-off replicated

Saved-prediction diagnostic 36265063814 succeeded at 7d0d3f1. Three focused tests
passed and all eighteen own-policy prediction matrices reproduced exactly.
Viper snapshot: 88f71a7f0444368993decf8edc16ef17d17a25c185ff8b546ca9ce430ada9b21
(46 verified files). Evidence: provenance/response_objective/ranking_reversal/.
The stronger-MSE minus KL mean PD change is +0.002635676 on TUNE and
-0.002602024 on HOLD. Before shift addition, scored against the SAME global truth,
it is +0.001311241 and -0.002436566. Thus shift addition does not create the sign
reversal. The absolute matched/shift-error decomposition is available only for
TUNE: no observed matched HOLD target is present in these frozen archives.

A crossed replay also excludes retrieval-policy change as the source: using the
KL-selected policy for both checkpoints gives TUNE 0.341997786 -> 0.343690265,
but HOLD 0.570064394 -> 0.565697927. Switching the stronger-MSE checkpoint to its
own selected policy rescues +0.001764442 HOLD, rather than causing its decrease.

| FIT-defined global-response L2 quartile | TUNE n | HOLD n | TUNE MSE-minus-KL PD | HOLD MSE-minus-KL PD |
|---|---:|---:|---:|---:|
| 1, weakest | 85 | 18 | +0.016214677 | +0.008749060 |
| 2 | 102 | 50 | +0.004043733 | -0.001206214 |
| 3 | 76 | 90 | -0.003095763 | -0.003983780 |
| 4, strongest | 94 | 115 | -0.006537168 | -0.003904216 |

The weakest quartile is 23.8% of TUNE but 6.6% of HOLD; the stronger half is
47.6% versus 75.1%. Reweighting the TUNE binwise changes to the observed HOLD
mix changes +0.002635676 to -0.001964623. This is descriptive standardization,
not causal attribution, an inference-time rule, or permission to tune HOLD weights.

The five largest HOLD regressions are RPS10-NUDT3, CCDC59, C14orf178, POLR1A,
and POLR1C. Their additive contributions to the macro-mean change sum to
-0.002196818, about 84% of the net -0.002602024. This is concentration of the
observed net change, not a reason to exclude those perturbations. HOLD improves
for 137/273 perturbations and its median difference is +0.00000584. The conditional
paired-bootstrap 95% interval for the net HOLD difference includes zero:
[-0.006299, +0.000931]. It conditions on these selected models and fixed seeds.

Fresh confirmation Actions 36265835043 succeeded at b5046cd: six paired fits,
three disjoint outer partitions, 180 updates each, all 1,427 original FIT genes
predicted once without entering that prediction's training or inner validation.
The two new split/source-isolation tests plus sixteen objective tests passed.
Twelve selected inner-validation/confirmation matrices replayed exactly.
Viper snapshot: 17dcb2537a0db112251c5658eb343dd038824a68e737c9bb0bcd6c6cca48aa20
(66 verified files). Evidence: provenance/response_objective/strength_confirmation/.

| Inner-training-defined response-norm quartile | Confirmation n | Global zero-shift PD difference | Actual matched-target PD difference |
|---|---:|---:|---:|
| 1, weakest | 367 | +0.009922036 | +0.009065264 |
| 2 | 343 | +0.002641028 | +0.002373435 |
| 3 | 367 | +0.000766196 | +0.000426146 |
| 4, strongest | 350 | -0.008383996 | -0.008413813 |

All three partitions independently show positive weakest-quartile and negative
strongest-quartile changes. The registered weakest-versus-stronger-half contrast
is +0.013622461, with a conditional perturbation-bootstrap interval
[+0.010555448, +0.016915761]. These intervals condition on fitted models; folds have
overlapping training sets and do not represent three independent datasets.

The nested comparison refitted response decoder/projection, response SVD, donor-key
SVD, raw-prior scaling, Family64 regression, and feature moments on inner training.
Its donor bank contains only inner training. Control/OT targets remain the fixed
assay definition. No predicted shift is supplied. This isolates the response
component instead of silently replacing the production control predictor. The
same trade-off appears against actual matched-response targets, not merely in
global scoring with shifts removed. The internal confirmation is not benchmark HOLD.

Overall internal PD improves +0.001327299, with conditional interval
[-0.000135564, +0.002851912]; it is not an established overall performance gain.
The supported diagnosis is response-strength-dependent loss trade-off plus a
TUNE/HOLD response-strength mixture difference in this KL-versus-MSE comparison.
It is not proof of a universal cause for every unsuccessful graph experiment.
A smaller predicted norm alone cannot explain Pearson differences, since positive
scalar rescaling preserves Pearson; donor-mixture direction changes also matter.

Next acceptance criterion, not an executed new experiment: retain macro PD but
require predeclared response-strength strata and fresh internal validation to
expose strong-response losses. Do not choose evaluation weights using HOLD or
route inference using an unseen perturbation's observed response magnitude.

## J017 — registered radial-gradient intervention and validation membership audit

Base revision f0e15b0. This is a standalone asymmetric Hopfield experiment with
observed-effect SVD64 keys, fixed cleaned Family64, and the Stage 4 decoded-effect
Pearson teacher. Stage 4 run 36203989308 supplies the fixed dataset and MSE weight.
Rebuild KL-only and stronger-MSE trajectories for seeds 123457/123458/123459,
180 updates, unchanged optimizer, clipping and TUNE selection. Require exact parent
selected weights and policy before interpreting the interventions.

At updates 30, 60 and 120 of each reference trajectory, fork identical model and
AdamW states. Compare full KL+MSE, removal of the radial expression cotangent,
full MSE scaled to the blocked MSE parameter-gradient norm, and a full-objective
step with its actual parameter-update norm matched to the blocked step by LR.
The latter is a distinct diagnostic control, not the unchanged-KL-gradient control.
Log actual donor probability changes, average donor radius, cancellation/coherence,
matched Pearson and global Pearson on FIT/TUNE. The ordinary five-term ledger and
radial/angular/mean activation and parameter derivatives are retained every epoch.

Gate registered before fitting: average strongest-quartile actual matched TUNE PD
improvement of radial blocking over EACH control must exceed 1e-7, and be positive
in at least two of three seeds. Strength cutoffs use original FIT global-response
norms. A passing gate triggers no-radial and MSE-norm-matched 180-update trajectories.
This is a small-effect screening gate, not a statistical proof of the mechanism.
An independent amplitude-head experiment remains conditional on trajectory evidence.

The released TxPert manifest at 3e1d8ac5 has 82 validation names. Exact suffix-only
mapping gives 45 current FIT, 15 TUNE, and 22 HOLD names. Hence the stated 1702/82/273
split is not admissible while preserving current HOLD. Both native-82 selection-only
and expanded-FIT arms stop at this membership gate, not at a tool-access gate.
A new benchmark membership requires an explicit decision; no replacement set is invented.

J017 preflight: run 36272060942 reached the original runner and passed Ruff,
but Pyright rejected two typed **array mappings against NumPy’s named
allow_pickle parameter. No study dataset or fit was created. Explicitly binding
allow_pickle=False removes the ambiguity and also declares non-object archives.
This is a serialization/type-boundary repair; the objective and gate are unchanged.

## J018 — radial mechanism screen executed; MSE-strength control matches the rescue

Actions run 36272152398 completed successfully on mantra-rico-l4 at 052fd6c.
Six 180-update reference fits reproduced every parent selected weight, policy and
prediction exactly. Four original graph invariants plus 22 objective/routing tests
passed; scoped Ruff and Pyright passed. Twelve selected prediction matrices and
all 72 one-update forks replayed exactly in a fresh process.

For TUNE's strongest FIT-defined global-response quartile, radial removal changes
actual matched PD relative to the full-MSE update by +0.000418700 on average.
It also beats the actual-step-norm-matched control by +0.000345020. However,
relative to the MSE-parameter-gradient-norm-matched control the difference is
-0.000027499, positive in only one of three seeds. This fails the preregistered
specific-pathway gate. The norm control retains the full MSE direction but scales
its contribution to 0.1863–0.4562 of the original, mean 0.3033 across the 18 anchors.
Thus these local improvements are not specific evidence for removing radial
pressure: weakening MSE relative to KL performs as well or slightly better here.
This does not prove the radial pathway is harmless over complete retraining.

The conditional 180-update routed arms and the later independent amplitude-head
experiment were not launched. Reference canonical/mean HOLD remain respectively
0.570767845/0.570064394 (KL) and 0.566808454/0.567462369 (KL plus stronger MSE).
The native validation82 membership gate independently confirmed 45 FIT, 15 TUNE
and 22 HOLD overlaps against the actual study axes. Its two resplit arms remain
blocked on a new benchmark definition, not on execution access.

Viper Cloud snapshot 9a593ee2f43b71ed8a0a919c4a567b0e15db497267c0f9ac775f3067ea00319f
contains 391 verified files. Compact receipts are indexed under
provenance/response_objective/radial_intervention/; complete traces and fork
checkpoints remain in the cloud snapshot. No overall model upgrade is established.

## J019 — paper split audit and KL-only replay registered

New task authorizes a separately named benchmark with the released paper split,
including reassignment of old developmental HOLD members. Never evaluate an old
model on a new test list containing its training rows and call that unseen testing.
Freeze the released TxPert Zenodo 15420279 manifest (pickle SHA256 d05a0fe13bf24a4892a54ed8840d67c0a8322456e8a7ba50625b3ab0dd6f464c).
Its JSON extraction is 6490a6658cbd407c28bf7a781904a21f5b3ebf5a41b7a44e0621ce4441e7224b.
Actual entries are 734 TRAIN including ctrl, 82 validation, 272 test: 733 treated
training perturbations. Native cells are 111770/10918/38475, exactly AdaPert v1
Table 4. AdaPert Table 5's 733 treated training rows excludes 10691 controls.
Count identity supports a common source but does NOT certify AdaPert author IDs.
The supplied TxPert v1 instead states target fractions .5625/.1875/.25. Its later
onboarding helper defaults to .65/.10/.25. Neither overrides the released lists.

Primary experiment: preserve the RICO CP10K canonical cells, 5000-gene axis,
control-only program bank and corrected four raw priors; change membership.
New TRAIN only fits response decoder, effect coefficients' key SVD, Family64
response target SVD/ridge and moments, control-state cluster bank/MLP and shift
regression. VAL selects MLP checkpoint, shift ridge and Hopfield checkpoint/policy.
Recompute step-1500 control projection and per-perturbation OT on new TRAIN+VAL.
No old supervised coordinate transform, donor bank, or trained encoder is reused.
The fixed linear coordinate projection is applied to perturbation means; this is
algebraically the cellwise mean projection, not an assertion of bitwise rounding.
Use observed-effect SVD64 keys, decoder-Pearson KL, three seeds 123457–123459,
180 updates and the existing optimizer and validation policy grid. No MSE term.
Report released-split TEST PD after selections and compare split counts/effect strength.
This is split-only on the RICO assay, not a native CP4000/batch-control score.
A separate AdaPert membership remains unverified; do not invent a second list or
label a duplicate run as independent verification of AdaPert's author split.

## J020 — all paper-split fits completed; finalize saved artifacts, do not retrain

Run 36274213230 at 768d6e4 passed 21 scoped tests and built the new partition's
step-1500 states, matched targets, response decoder, Family64, observed-effect
keys, control imputer and shifts. It completed all three 180-update KL fits.
Reporting then failed because Stage 4 aggregate receipts use loss_arm, not arm.
The failure is after the selections_frozen marker and saved test predictions;
it does not require another upstream build or another optimizer step.
The repair has a named schema reader and a regression test, validates reference
metadata before future training, and exposes an explicit completion-only phase.
That phase reuses and verifies the already saved data/checkpoints/predictions.
Its source/completion run identities are separate from the original training run.

Additional descriptive comparison: join the two fixed test lists by identity,
not response, giving 79 perturbations unseen by both models. Compare the frozen
old and new predictions on those same canonical gene targets. Report both full
benchmark means and this common-cohort comparison; neither selects a model.
Also report a per-perturbation training-mean global-delta baseline for each split.
Export all original/released memberships to CSV, including excluded genes.
The original published pickle and committed JSON were checked equal, including
order, on all three splits. Completion reporting checks that equality again.
The native H5AD contains 499 cells from five conditions absent from the manifest:
RPS10-NUDT3 (164), C14orf178 (143), C7orf26 (84), SEM1 (78), and FAU (30).
No missing condition is silently reassigned to training or added to test.
AdaPert author-list recovery remains unverified: supplied PDF links, updated
arXiv material, and author-lab publication entries did not supply a split file.
Count-compatible released TxPert membership remains explicitly labeled as such.

## J021 — released paper-split replay verified and compared on common test genes

Completion Actions 36275498541 succeeded at 55c12ec. It fixed only the summary
schema reader, re-scored the already frozen outputs from training 36274213230,
and replayed all six validation/test matrices exactly. No fits were repeated.
The three released-test scores are 0.571789419, 0.583987027 and 0.584520894;
mean 0.580099113. Mean released validation PD is 0.633767286. Selected epochs
are 180/40/40 under the same default KL-only recipe and fixed 180-update budget.

The 79 genes unseen under both protocols give original mean PD 0.571522830
versus released-split mean 0.564110916, a -0.007411914 difference. Hence the
+0.010034719 change between different full-test means is not a paired model gain.
Training-mean global-delta baselines give TUNE/TEST 0.214486/0.358325 originally,
and 0.374274/0.355305 under released membership. The validation population changes
substantially even for a nonlearned predictor.

Replay snapshot 30adf28ce70bf54d2b58cd4e414fe4e0f4a7544f6f036a1392fd6e78715a9666
contains 63 verified files. Comparison snapshot
ee2d9a3c359cedf158703af9ee06d79883b7a2ecef22e0d779d85ddd7dbfe0e8 has five verified
files, including full per-gene membership CSV and common-test scores.
Report: PAPER_SPLITS.md. Receipts: provenance/response_objective/paper_splits/.
The exact released author pickle and JSON lists match including ordering.
AdaPert's v1 table/cell counts match this release; its independent author gene
memberships remain unverified. No second certified AdaPert split is claimed.
Scores use canonical RICO CP10K/QC/global-control semantics, not native CP4000
or cell-eval equivalence. The new role assignment is a separate developmental
benchmark, not an untouched re-evaluation of the old HOLD set.

## J022 — exact omitted-target addition registered before fitting

User requested one extension, not a different loss or a replacement validation set.
Preserve the released ordered 733 TRAIN, 82 VAL, 272 TEST manifest. Append to TRAIN
exactly the 970 members of the original 2,057-target RICO universe absent from all
three released lists. Preserve the native training prefix and use original source
FIT/TUNE/HOLD order for the additions. Result: 1,703 / 82 / 272, no exclusions.
This explicitly includes the five native vocabulary-excluded conditions when present
in the RICO universe. No response strength or prediction score selects additions.

Comparator is the completed released-split run 36274213230, verified by completion
36275498541. Reuse its frozen predictions rather than train that control again.
Use identical RICO CP10K cells, controls-only bank, cleaned priors and gene axis.
Refit all response-supervised producers on expanded TRAIN with exactly the same
recipe as the prior paper-split replay. Step-1500 projection and OT are recomputed;
Family64/response/key transforms, control imputer and shift ridge are refitted.
VAL continues to select checkpoints/penalties/policy; TEST does not select anything.

Run three fresh KL-only seeds 123457, 123458, 123459 for 180 updates. Architecture,
optimizer, teacher-calibration rule and selection grid are unchanged. No added MSE.
Before fitting, require exact ordered VAL/TEST identities, gene axis, and global
truth arrays against the 733-TRAIN control, plus zero evaluation donor overlap.
After all selections freeze, report per-seed and mean VAL/TEST PD with paired
per-perturbation differences and conditional bootstrap intervals on the same 272.
The single intended intervention is extra TRAIN data, including the resulting
refitted representation and larger donor bank; it is not a donor-only ablation.

## J023 — all omitted targets added to TRAIN; paired test gain confirmed

Run 36277943726 succeeded at a5f22441e51e0a47afa52c663fb270a1531ffe9f.
It completed the full rebuild and all three fresh 180-update KL-only fits.
Original released TRAIN=733; expanded TRAIN=1,703 with exactly 970 additions.
Released VAL=82 and TEST=272 remained identical in both membership and target
values. Test responses were absent from the training dataset and did not select
checkpoints. Identical seed-specific initial encoder parameters were verified.

Mean VAL PD increases 0.633767286 -> 0.637027549. Test PD for seeds 123457/8/9:
- original released: 0.571789419 / 0.583987027 / 0.584520894;
- expanded training: 0.593209483 / 0.587193189 / 0.587060527.
Mean TEST increases 0.580099113 -> 0.589154399, paired +0.009055286.
Canonical TEST gain is +0.021420064; other seed gains are +0.003206162 and
+0.002539633. Selected epochs are 50/90/110, never using TEST for selection.
154/272 test targets improve by seed-averaged PD; median gain +0.002406383.
Conditional paired perturbation-bootstrap interval: [+0.000436612, +0.017413883].
It conditions on fixed fitted models and does not represent general seed uncertainty.

The new 970 targets contribute 116,496 treated cells, median response norm 2.562557
versus 4.546603 in the 733 original training perturbations. Most additions are
weaker-effect, but their inclusion helps this fixed test cohort. The intervention
includes all prescribed supervised refits and additional donors, not only memory.
33 focused tests plus four graph-invariant tests passed; scoped lint/type gates
passed. Six selected matrices replay bitwise. Cloud snapshot a88683ece363863e30752884d403af356ce6e9e9912702e90e31edeb1589500c has 70 verified files.
Report and exact memberships/results: PAPER_SPLITS.md and paper_splits/expanded_training/.

## J024 — registered KL plus MSE on the frozen released 733/82/272 split

Reuse the verified prepared dataset from run 36274213230; no upstream rebuilding
or expanded-training members. Nine fits: KL-only and the two existing MSE-strength
recipes (initial canonical-FIT MSE parameter-gradient norm 0.1 or 1.0 times KL),
each with seeds 123457/123458/123459 and 180 updates. Recalibrate scalar weights
on the 733 FIT rows only, then freeze across epochs/seeds; do not silently transfer
the numerical lambdas from the 1427-donor experiment. Use the exact saved decoded
Pearson teacher, observed-effect keys, Family64, shifts, validation selection grid.
Require the KL control to reproduce saved weights, policy and both prediction
matrices exactly before accepting an MSE comparison. Rank arms on validation only;
score the unchanged 272 test rows after all selections. Retain the full same-state
FIT/TUNE loss and gradient ledger. Report all seed scores and paired changes.
Optional response-strength summaries use global-delta L2 quartiles fitted on
released FIT, as descriptive diagnostics rather than selection inputs.
Separately authenticate GEARS paper-era test memberships; neither equal counts
nor common preprocessing establishes equality of perturbation identifiers.

## J025 — released-733 KL+MSE variants completed

Run 36280650981 at 98a9b1d completed nine 180-update fits and 18 exact prediction
replays. KL controls reproduce the parent weights, policies and predictions.
FIT-only gradient calibration produced lambda 481.9907208674 and 4819.9072086740.
Released mean TEST PD is 0.580099113 (KL), 0.582431948 (lower MSE), 0.586053245
(higher MSE); canonical TEST is 0.571789419, 0.575219694, 0.587819489 respectively.
Each MSE variant improves all seeds on identical test targets. Higher MSE's mean
benefit is concentrated in seed 123457; other seed gains are much smaller.
Mean VAL is 0.633767286, 0.633718375, 0.631119866: KL remains validation-selected.
This is not a test-based model promotion and not native paper-table evaluation.
Viper verified snapshot: 3d64afc46c04af1f3819d0b90437a377549c73d80de8a70d40f28f4d60718fd7.
Results and calibration are indexed in paper_splits/released_mse provenance.

## J026 — GEARS published protocol and exact code-defined memberships

Primary paper Fig.2 uses five splits; Supplementary Note10 uses 75% train+val,
25% test, then 90/10 within train+val. Executing the authored DataSplitter at
seed1 on released1087 genes exactly reproduces TxPert's entire 733/82/272 lists
as gene sets. Applying the same code before five native vocabulary exclusions,
on1092 genes, yields737/82/273; its TEST exactly equals original RICO HOLD273.
Those two TEST sets intersect in79 genes. Seeds2..5 match neither complete set.
The paper-repo and PyPI0.1.1 implementations agree for all10 universe/seed cases.
These are confirmed reconstruction identities, not recovered original figure-run
cache files. Preserve Note9's differing summary counts without silently fixing
or using them to invent author membership. Full audit: GEARS_SPLITS.md and
provenance/response_objective/gears_split_audit/ including executable replay.


## J027 — expanded 1703 donor KL/MSE replay registered

User requests the same three-objective comparison on frozen 1703/82/272 data,
then sequential validation optimization. Reuse prepared inputs from 36277943726,
SHA e1f6d16d198e320821d62e973159ee3c742299cdb981d2bfaa4cf35ddf0684a0.
No control/OT/identity refit. Three seeds 123457/8/9, 180 updates, existing policy
selection. MSE strengths are calibrated at canonical FIT initialization (0.1 and
1.0 relative parameter-gradient norms), not transported numeric lambdas.
Require KL-only exact parameter, policy and prediction parity before interpretation.
Rank objectives by mean validation PD before test scoring. Further search will
retain the same 82 validation identities/targets, 272 test identities/targets and
fixed upstream input producers, selecting on mean validation only. This is an
adaptive developmental search, not an untouched confirmation or guaranteed optimum.


## J028 — objective expansion registered after 1703 replay

Expanded replay 36282149206 reproduced KL-only exactly. Mean validation is
0.63702755 (KL), 0.63672889 (lower MSE), 0.63181897 (higher MSE); mean test is
0.58915440 / 0.59172136 / 0.58922752. Stage B is committed before fitting:
control, initial FIT MSE gradient ratios .01/.03/.3, global correlation ratios
.1/.3/1, MSE .1 plus correlation .3, and fixed-policy deployment correlation .3.
All use 1703 frozen donors, 82 fixed validation rows and 272 fixed test rows,
three seeds and 180 updates. The same fixed-policy observer already defined the
correlation losses; this stage activates them instead of silently changing MSE.
Loss coefficients use canonical initial FIT derivatives only. The control must
match the earlier expanded KL weights, policy and predictions exactly.
Added training controls have original defaults and are stored in every checkpoint.
No candidate selection or weight calibration consults test truth; stage rankings
are frozen before scoring. Results will be adaptive validation results, not proof
of unrestricted generalization or of a global maximum. The same 82 rows remain
in validation throughout; no validation row enters optimization or donor memory.


## J029 — objective gate negative; task-specific levers registered

Run 36282534686 completed 27 fits and replayed all 54 predictions. KL-only retains
best mean VAL 0.637027549 (canonical TEST 0.593209483, mean TEST 0.589154399).
`levers.json` is constructed from that VAL winner, not the TEST ranking. It changes
one factor at a time: teacher temperature, train temperature, key scale, learning
rate, inference policy grid, or training-query strength weights. The latter weight
FIT queries by clipped powers of FIT response norms while keeping all 1703 donors.
Every reported VAL/TEST metric remains unweighted on the same exact target lists.
No table with changed row weights is passed off as increased validation PD.
The same control must again replay exactly after the optional weighting branch.

## J030 — completed lever search and registered refinement

Run 36283211653 completed 36 fits (12 candidates, three seeds). Softer teacher
(multiplier 1.4) wins by mean validation 0.637902021 versus control 0.637027549;
its canonical/mean test scores are 0.591840579/0.589482310. Test scores were
opened only after the stage ranking was frozen. Key scale 2 and training
softmax temperature .065 also give small validation improvements separately.
The completed run is pinned in Viper snapshot
29b7fbc393febbcf7e19b9ec6b98a3852c9b0fe4aea50f3d35f431e263ea5543.

Refinement is registered in refinement.json before fitting: 16 candidates,
three seeds and 180 updates on the same frozen 1703/82/272 inputs. The control
must exactly reproduce the preceding teacher_soft model, policy and predictions.
Test labels cannot affect candidate ranking. Interventions: softer teachers,
combinations with key scale/train temperature, small or ramped MSE, key geometry,
donor-only identity weighting, and encoder dimensions. All reported validation
means remain unweighted across all 82 targets, then averaged across three seeds.

New key geometry uses ONLY observed FIT effect coefficients. Decoded keys use
C L, where L L.T = B_center.T B_center, then uncentered FIT SVD64. Independent
coordinate scaling is compared with common RMS scaling, keeping aggregate key
energy comparable. These are training inputs, not replacement decoder values.
The optional donor Family64 scale does not change query identities, donor gene
values or shift estimates. No graph encoder or validation-label input is added.
Each selected key projection, scale, model settings and epoch ledger is retained.
This remains adaptive validation optimization on 82 repeatedly used targets.

## J031 — registered final readout calibration after representation search

After refinement run 36290460680, use ONLY that stage's mean-validation winner.
No new optimizer steps: keep each seed's parameters and selected retrieval policy
fixed, and test the existing prediction y_hat = W V + beta * predicted_shift.
One common beta is selected across all three seeds from the predeclared sequence
[1, .75, 1.25, .5, 1.5, .25, 2, 0]. Exact ties favor beta=1. Validation remains
the ordinary mean Pearson Delta across all 82 rows; no response-strength weighting.
Test truth is loaded only after scalar selection. The eight-value grid is fixed
before the refinement stage's test scores are read. This is readout calibration,
not a newly learned response encoder or an independent amplitude predictor.

Require exact reconstruction of all parent predictions at beta=1, including the
new key geometry and donor-only feature scale. A separate process reconstructs
the full validation curve, selected scalar, and all six final prediction matrices.
Record the parent snapshot and checkpoint/source hashes, calibration grid, curve,
and output hashes. A common scalar does not use unseen observed control states.
Report any gain separately from the trained-model gain, including final test PD.

## J032 — retain completed controls after interrupted refinement

Run 36290460680 passed 31 focused tests and completed all three control fits,
reproducing teacher_soft from 36283211653. During the first teacher_two fit,
the runner recorded KeyboardInterrupt and 'The operation was canceled'. The
run stopped at 03:08:40Z; no numerical exception was recorded. The reason for
the cancellation is not established. The original runner remains online.

refinement_resume.json retains exactly the same sixteen candidates and budgets.
Its three complete control fits are copied only after dataset/configuration,
artifact-hash and complete-epoch checks, then the existing checkpoint/prediction
parity gate is applied. Forty-five remaining fits are run; only the interrupted
incomplete fit is repeated. Old files are not deleted or overwritten. The final
readout calibration in J031 uses this successful continuation's validation winner,
not an unverified partial result from the interrupted source.

New tests reject altered prediction bytes and hash-consistent incomplete histories.
Readout tests confirm exact beta=1 arithmetic, no mutation, shared-seed selection,
tie handling, and invalid-input rejection. Local type preflight found and fixed
the NumPy allow_pickle keyword ambiguity before dispatch; no objective changed.

## J033 — refinement completed; final bounded combinations registered

Continuation 36291130652 completed 48 seed/configuration fits, including three
reused authenticated controls and 45 new fits. All 96 prediction matrices were
replayed and 336 files pinned in snapshot cf04e742e6a325974a1b66732dc337245c33592611990183405c07718959c2e5.
Mean-validation winner donor_response_only removes only donor Family64 while
retaining observed-effect keys and query Family64. Mean VAL is 0.640351804,
canonical TEST 0.590567815, mean TEST 0.589513085. Teacher remains multiplier1.4.
Decoded-RMS keys and hidden width768 gave smaller independent validation gains.

Readout run 36291187378 selected one common predicted-shift scale beta=.75,
mean VAL 0.640503320, canonical TEST 0.590494474, mean TEST 0.589294670.
Six predictions replayed; snapshot 0bd489ebcc1032f5165c62dfb9c1283c2be9f3239f1acbd2c4d415d249ba7ae2 has16 verified files.
The scalar's small gain is readout calibration, not improved donor learning.

final_combinations.json fixes seven candidates around the uncalibrated
response-only donor winner: exact control, decoded RMS or white key geometry,
hidden width768, MSE gradient ratios .03/.1, and decoded RMS with MSE .1.
All three seeds,180 updates,1703/82/272 frozen input rows and targets unchanged.
Selection uses three-seed mean validation only. Require exact control parity
with 36291130652 donor_response_only before interpreting results. After this
panel, apply the previously declared eight-value shift-scale calibration to
its validation winner, then stop this optimization tranche and report. No
further candidate generation from this panel's test results is authorized here.

## J034 — final combinations and calibration completed; tranche closed

Final training run 36292202244 at922e085 completed21 fits and exactly replayed
all42 validation/test matrices. Mean-validation winner response_decoded_white
uses donor_response_only, decoded-gene SVD64 with per-coordinate FIT scaling,
teacher multiplier1.4 and pure KL. Mean VAL0.641335933, canonical TEST0.589795396,
mean TEST0.590083245. Epochs30/30/40. The decoded-RMS, larger-width and added-MSE
combinations did not beat that validation mean. No test ranking selected the arm.

Final readout36292223905 at the same source revision selected common shift
multiplier.75. Mean VAL0.641488639; canonical TEST0.589713648; mean TEST0.589870132.
Six matrices and all eight validation grid points replay exactly. Relative to
the original1703 KL baseline, changes are+.004461090 VAL and+.000715733 TEST.
Validation improves in all three seeds, but paired-perturbation uncertainty and
adaptive search do not support claiming a generalization improvement.

Both Actions succeeded. Model snapshot7fc98245a2be33d1937d0a8bf92f7dd02e90361e8a7d858a373b60f5cba381e8
has174 verified files; readout snapshot3766523606202afe2230330ceebce909f7e2f7ae92470c3b388c1cf2a0fc9131
has16 verified files. Downloaded compact receipts match their manifest hashes.
Consolidated results, exact winning formula and limitations are documented in
VALIDATION_OPTIMIZATION.md. Research winner discovery is separate from production
promotion. This bounded search is complete; no additional trials were launched.

## J035 — discoverable research-winner index pinned

The consolidated report and winner.json are verified in Viper Cloud snapshot
 a58e683c8e726e91530918d2965c69b83dad9fc9048f5301683eebabbb228950.
The winner index records exact source configuration, dataset hash, both model and
readout snapshot references, per-seed checkpoint hashes and selected policies,
canonical seed, achieved scores and the paired uncertainty qualification.
The index represents three separate seed models and their mean scores, not a
prediction ensemble. It is a research selection, not an update of production.
Local compact receipts were checked against cloud manifest hashes before commit.

## J036 — original-split lower-MSE and donor-key alignment registered

User requests final replay on original 1427/357/273 and removal of donor Family64.
Six configurations, each three seeds and 180 updates: exact original KL control,
exact original lower-MSE control, response-only donors with KL or lower MSE,
and the latest decoded-white response-only/soft-teacher design with KL or lower
MSE. This is a fixed transfer panel, not a new hyperparameter sweep. Original
prepared dataset is authenticated against dbbf82a696dff49c406840edcee90d6ffb12670addcac63450cba0855e9f4378
from run36203989308. No expanded-trained checkpoint, response basis, Family64,
control/shift predictor or donor bank is transferred to original HOLD.

Per-coordinate key standardization, projection and teacher entropy calibration
are fit on original FIT; multiplier1.4 is transferred as a design setting in the
aligned pair. Lower MSE uses initial FIT gradient ratio0.1. Exact controls preserve
historical coefficient arithmetic. Original TUNE selects checkpoints/policies;
ranking is saved before original HOLD truth is loaded. A fixed beta=.75 readout
is reported separately for aligned arms, not reselected on original validation.
No production checkpoint is overwritten. The same query biological identity and
measured donor values are preserved when donor-side Family64 is zeroed.

## J037 — original-split final panel completed; removal is not portable for free

Actions36295144375 succeeded at040fed2,18 fits and36 matrices replayed exactly.
Original KL and lower-MSE reference parameters/policies/predictions match exactly.
Mean TUNE/HOLD: KL .341997786/.570064394; lower MSE .343744910/.570097345.
Removing donor Family64 gives KL .338422128/.564139197 and lower MSE
.339128829/.563918818. Aligned decoded-white/soft-teacher response-only gives
KL .338456680/.568195871 and lower MSE .339683073/.569312856. Canonical HOLD
for those six arms is .570767845/.568641896/.562850224/.562754933/.566889859/.568900262.
Thus the requested donor-identity removal was tested, not silently assumed to
improve the original split. Exact lower-MSE replay does not reproduce expanded
TEST .591721 on the original273 targets. No production model was overwritten.

Fixed transferred shift beta=.75 further lowers aligned KL/MSE mean HOLD to
.567916568/.569048321. Do not retune it to rescue the result. Record one shared
implementation with explicit per-split artifacts and presets; current evidence
does not justify forcing the expanded validation winner into the original model.
All35 scoped/invariant tests passed, all160 files verified in Viper snapshot
805f0cf4e530d7809b5ee89ab2c546c934306c0a56c5167fa6ab6bc8ba40aaeb.
Report: ORIGINAL_SPLIT_FINAL.md; compact authenticated receipts in
provenance/response_objective/original_split_final/results/.

## J038 — independently recomputed test-composition accounting

Original273 and released272 TEST share79 genes, with194/193 exclusive genes and
Jaccard16.95%. Fixed original-FIT strength cuts show75.1% versus75.0% in the
stronger half, and median norms4.415909 versus4.227181. Canonical cell medians
141 versus140. A fixed456-common-TRAIN mean predictor scores .357163/.354609,
so the release is not generically easier by that check. On shared79, originalKL,
released733KL,expanded1703KL and expanded lowerMSE score .571523/.564111/.562070/.566165.
Higher full-test averages therefore conceal nonuniform cohort gains. Expanded
training adds970 versus released733 but, versus original1427, replaces200 oldFIT
with476 other targets. The larger training bank cannot be interpreted from count
alone. Configurations learned on the82 released validation genes have already
used22 oldHOLD genes for selection; all transfer results remain developmental.
The audit's source hashes, exact target-array identity checks and full memberships
are retained in original_split_final/composition.json and composition_audit.py.

## J039 — user adopts aligned original-split preset

User chooses aligned_mse as the original-split go-forward preset, accepting the
0.000784489 mean HOLD difference versus the historical lower-MSE reference in
exchange for a common response-only donor architecture. This supersedes the
prior recommendation to retain donor Family64 for the original split.
Query Family64 remains; donor Family64 is zero; observed-effect decoded-white
keys, soft teacher, and KL plus lower MSE remain exactly as scored. Original
shift scale is 1.0, not the separately tested 0.75 transfer. Mean TUNE is
0.339683073; canonical HOLD 0.568900262; mean HOLD 0.569312856.
The expanded TxPert preset is unchanged (same architecture, KL-only, shift .75).
No retraining: reuse run36295144375 and its verified cloud checkpoints.
Acceptance index: provenance/response_objective/original_split_final/accepted.json.
This records user preference, not a claim of statistical equivalence.

## J040 — final paired finishing pass registered

User authorizes the five-recipe closing panel on original1427/357/273 and
expanded1703/82/272. All recipes use [0,0,F64] queries and [0,R64,0] donors,
observed-effect decoded-white keys, hidden384/latent128, and180 updates with
seeds123457/123458/123459. Freeze all upstream tensors and both split manifests.
Baseline: MSE initial FIT gradient ratio .1, teacher multiplier1.4, training
softmax temperature .041. One-factor alternatives: MSE ratio .05, MSE ratio .2,
teacher multiplier1.2, or training temperature .065. Exactly30 fits total.
Each candidate/split calibrates its numerical MSE coefficient on initial
canonical FIT derivatives; freeze that coefficient across all seeds and epochs.
All candidate shift scales remain1.0; no new scalar calibration is authorized.
Original baseline must exactly reproduce user-adopted aligned_mse from36295144375.
The expanded baseline supplies the previously missing decoded-white+lower-MSE
combination. Both cohorts freeze their validation rankings before either new
TEST label array is opened. Existing historical test outcomes remain research
history; this is not an untouched external confirmation.
Select separately using unweighted mean validation PD across three seeds. Compare
the best new recipe with each existing preset's validation mean; retain the
existing preset on a tie or regression. The expanded incumbent uses KL and .75
shift, explicitly distinct from this panel's aligned-MSE baseline at shift1.0.
Report every test outcome but do not select a preset by test or the target score.
Stop after this panel, verify all60 prediction matrices, publish to Viper Cloud,
and create a single closeout index with separate split-trained artifacts.

## J041 — paired finishing pass completed; aligned presets closed

Run36343324983 at168dc686 completed exactly30 fits and verified60 selected
prediction matrices. All original baseline controls reproduced accepted
aligned_mse weights/policies/predictions bitwise. Source data and key transforms
were unchanged; independent NumPy float64 rescoring reproduced both final presets.
Original mean-validation winner is mse_double (initial FIT gradient ratio .20):
TUNE .340139431, canonical HOLD .570014907, mean HOLD .569339556. The original
mean .570 target is not met; canonical .570 is met. Mean HOLD improvement versus
the accepted aligned baseline is only .000026700.
Expanded mean-validation winner is baseline (same aligned architecture, ratio .10):
VAL .641738827, canonical TEST .591380221, mean TEST .591567752. This is the
previously missing decoded-white response-only KL+lower-MSE combination.
Both selected models use teacher multiplier1.4, training temperature .041,
hidden384/latent128, response-only donors, and gene-shift scale1.0.
The warmer softmax arm scores mean HOLD .569913020 on original and mean TEST
.595236871 on expanded, but is not selected by either validation ranking.
All alternatives remain recorded rather than promoted using test performance.
Verified model snapshot:40091d20314be7cbaaadb1c76be7877060b780af7d19d1c988ec81ef3af43ea7
contains251 files. Training/replay/publication succeeded; the overall Actions
status is failure only because the subsequent duplicate GitHub artifact upload
hit repository storage quota. No stored artifacts were deleted; the finishing
phase now uses mandatory verified Viper publication without that duplicate upload.
Current split presets: configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json.
Full results: PAIRED_FINISHING_CLOSEOUT.md and paired_finishing_pass/closeout.json.
No additional fits, calibrations, data changes or candidate expansion follow.

## J042 — final two-split closeout index pinned

The final report, closeout.json, discoverable two-split config, independent
rescoring results and verified model-snapshot reference are pinned as five
verified files in Viper Cloud snapshot
4e7ec14a46b1ddf44bf9785a3f554ef154d0aedcf5ef5aba4b1de1feda0e7edf.
The closeout index records exact selected per-seed checkpoints/policies,
input and key-transform hashes, numerical losses, teacher temperatures, metrics,
and the explicit GitHub duplicate-upload quota failure. Historical presets are
retained; this current index supersedes them for the two-split aligned study.
The original literal mean-HOLD0.570 target remains unmet; expanded mean TEST
0.591568 is preserved. The finishing tranche is closed without further training.

## J043 — user freezes warmer training softmax for both split protocols

The user explicitly adopts the training_warmer recipe on both split protocols.
This supersedes the validation-selected defaults from finishing run 36343324983.
It is a discretionary research selection after validation and test results were
visible, not the automatic validation winner or independent held-out confirmation.
No retraining or new hyperparameter search is performed for this adoption.

Both versions: query Family64 only; donor observed-response decoded-white keys
only; KL plus MSE at initial FIT gradient ratio 0.10; teacher multiplier 1.4;
training softmax temperature 0.065; shift scale 1.0. Checkpoints, donor banks,
FIT transformations and selected retrieval policies remain split-specific.
The training temperature is not a replacement for the saved inference policy.

| Split | Mean validation PD | Canonical test PD | Mean test PD |
|---|---:|---:|---:|
| Original 1427/357/273 | 0.339678213 | 0.569783742 | 0.569913020 |
| Expanded 1703/82/272 | 0.641199144 | 0.595914155 | 0.595236871 |

The original mean is 0.570 when rounded to three decimals, not >=0.570000.
All metrics are the canonical RICO CP10K/log1p/global-control assay.
Prior validation rankings and research history are preserved without alteration.

The current index is configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json.
An acceptance copy and replay script are in provenance/response_objective/
paired_finishing_pass/warmer_softmax/. The model source is Viper snapshot
40091d20314be7cbaaadb1c76be7877060b780af7d19d1c988ec81ef3af43ea7.

## J044 — warmer freeze replayed; Actions artifact cleanup completed

Run36345943162 at94395ee completed on the original L4. All20 scoped/invariant tests passed; all12 prediction matrices replayed exactly. Six checkpoints were downloaded from Viper and their hashes checked. User-selected original/expanded mean TEST remains .569913020/.595236871. The config hash and all fitted transforms/loss settings match the frozen checkpoint contracts. Freeze evidence snapshot:89fa0f0ca6c0ed5f492455824548a436d4d9b0ad29dca43421f050c75df65dd7.

Archived59 older GitHub artifact ZIPs byte-for-byte against GitHub SHA256/size, published and verified63 archive objects in Viper snapshot ced5be32f8ec99cfb18b36a1f56237446ea485b9cd485c0e08e4bcb0398ee695, then deleted only those59 artifact IDs (allHTTP204). Reclaimed13,422,051,863 bytes; fresh inventory221 artifacts/62,020,217 bytes. No runs, logs, workflows, branches or primary model data deleted. Full crosswalk, inventory and recovery instructions:provenance/maintenance/github_artifact_cleanup_2026-09-27/.

Actual Actions compute/replay/Viper persistence work. The optional tiny GitHub upload still hit quota after deletion; continue-on-error step conclusions are not upload proof, and the run artifact API is empty. Do not claim native uploads have recovered before a successful upload is observed. GitHub documents6–12h accounting refresh. This does not block the tested primary Viper pipeline. No additional training or candidate search was performed.

## J045 — frozen warmer-stack donor-source retest registered

User requests the earlier observed-effect/control/identity donor comparison on
our agreed warmer-softmax stack, reporting every validation and HOLD outcome
without treating microscopic TUNE differences as decisive. This is a new bounded
ablation; the accepted presets and split memberships remain unchanged.

Three trained sources on original1427/357/273 and expanded1703/82/272, three seeds,
180 updates each: observed effect, actual matched-control baseline, identity-only.
Observed/control keys receive separate FIT-only decoded-white SVD64 transforms.
Queries retain Family64. Only the explicitly labeled identity-only comparator
restores donor Family64 while zeroing its coefficient block. An additional
untrained full-donor-mean null represents the otherwise identical all-zero keys.

Teacher distributions remain based on observed effects; donor values remain
measured matched-gene responses. Training temperature .065, teacher multiplier1.4,
optimizer, response/control/shift inputs and policy grid remain fixed. To isolate
source effects, the frozen NUMERICAL KL+MSE weights stay identical across sources
within each split. Initial per-term gradients and implied .10-ratio weights are
reported as diagnostics only; source-specific recalibration is NOT applied.

All eighteen checkpoint/policy choices are frozen before new test scoring.
Observed-source controls must reproduce the accepted weights, policies and
predictions exactly. No automatic model promotion or cross-split partition
migration. All arms and paired outcomes will be reported; primary artifacts
are verified in Viper and compact receipts uploaded to GitHub.

## J046 — frozen donor-source retest completed

Actions36356509411 atd1c4cd5 completed18 fits and36 exact fresh-process prediction
replays; all6 observed-source controls reproduce the frozen warmer models.
Original mean TUNE/HOLD: observed .339678213/.569913020; matched controls
.335696323/.565210673; identity-only .341614581/.568859686. Expanded mean VAL/TEST:
observed .641199144/.595236871; matched controls .636163047/.588371499;
identity-only .636771343/.589084452. Canonical original/expanded HOLD for observed
is .569783742/.595914155, controls .563024455/.587748522, identity .568557476/.591193009.
Observed beats both alternatives on test in all three seeds on both protocols.
We do not promote identity-only on its small original-TUNE gain. No preset changed.
The exact frozen numerical loss stays fixed within each split; per-source initial
gradients are retained in loss_contract.json, not used to retune loss strength.

Viper snapshot699b16d6a3b3d98f97928435a958f022318cfc4294db45388e5b6783748f8b83
contains189 verified files. Native GitHub artifact10943849253 uploaded successfully;
downloaded summary/verification hashes match Viper. Twenty-five L4 tests passed.
Report:FROZEN_SOURCE_RETEST.md. Compact receipts:provenance/response_objective/
frozen_source_retest/results/. Frozen recipe SHA256 remains6c0520e2fc1f25f8cf7b0115551ca9713d8fe4943c2ee29d79e3d57018e2345f.
