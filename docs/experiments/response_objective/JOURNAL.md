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
