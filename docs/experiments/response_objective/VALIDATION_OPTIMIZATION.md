# Expanded 1,703-donor loss replay and validation optimization

## Scope and fixed evaluation contract

This tranche uses 1,703 training perturbations, the exact released 82 validation
perturbations and the exact released 272 test perturbations. All scored gene axes,
expression targets and upstream prepared inputs are unchanged throughout. The
input dataset SHA256 is e1f6d16d198e320821d62e973159ee3c742299cdb981d2bfaa4cf35ddf0684a0,
from expanded-training run 36277943726.

The model is the standalone asymmetric Hopfield, not Direct-MIL or a graph encoder.
Queries receive the fixed grouped-ridge Family64 identity. Baseline donor keys
contain observed-effect SVD64 and Family64. Donor output values are measured
matched-control expression changes across 5,000 genes. The predicted gene shift
is added afterward. Keys never revert to matched-control coefficients.

Every objective/architecture trial trains on FIT only, for 180 updates, using
seeds 123457, 123458 and 123459. Each seed selects its checkpoint and retrieval
policy using validation, and each stage ranks configurations by three-seed mean
validation PD. All 82 validation targets receive equal weight; means across seeds
are means of scores, not ensembled predictions. TEST scores are opened after a
persisted stage-selection record and do not select the configuration.

These are adaptive validation-search outcomes, not an independently confirmed
estimate of generalization or a claim of a global optimum. The assay remains
RICO CP10K/log1p/global-control scoring, not native CP4000 paper-table scoring.

## A. Requested replay: KL and two MSE strengths

Run 36282149206 completed nine fits. KL controls exactly reproduced the expanded
reference weights, policies and predictions. All 18 selected VAL/TEST matrices
replayed in a fresh process. The independently recomputed scores agree.

| Objective | Mean VAL PD | Canonical TEST PD | Mean TEST PD |
|---|---:|---:|---:|
| KL only | 0.637027549 | 0.593209483 | 0.589154399 |
| KL + lower MSE | 0.636728885 | 0.594223490 | 0.591721361 |
| KL + higher MSE | 0.631818973 | 0.590701508 | 0.589227516 |

The MSE is mean((softmax(S/.041) @ V_fit - V_query)^2), where V contains
measured matched-response gene vectors, not arbitrary coefficient coordinates.
The canonical initial FIT gradient norms are 8.916401863 for KL and
0.001317934366 for MSE. Coefficients 676.543695461 and 6765.436954607 make the
initial MSE parameter-gradient norm 10% or 100% of KL respectively. They remain
fixed across all epochs and seeds. These are recalibrated on the 1,703-donor
inputs rather than numerically copied from the 733-donor comparison.

Lower MSE improves TEST in all three seeds but slightly decreases mean VAL.
Higher MSE loses 0.005208576 mean VAL and is almost unchanged on mean TEST.
Thus neither MSE arm wins the requested validation objective.

## B. Wider losses and task-specific controls

Run 36282534686 completed 27 fits: lower/intermediate MSE weights, direct global
correlation, fixed-policy deployment correlation, and MSE plus correlation.
The baseline KL-only retained best mean validation PD. The stronger new terms
mostly reduced validation performance; no validation-selected loss upgrade arose.

Run 36283211653 completed 36 fits over key scale, teacher sharpness, training
softmax temperature, learning rate, extended retrieval policies and FIT-query
response-strength weights. The latter changed training only, never validation
metric weighting or donor membership. The winner was a teacher temperature
multiplier of 1.4: mean VAL 0.637902021, canonical TEST 0.591840579, mean TEST
0.589482310. A sharper teacher was worse. Key scale2 and training temperature
.065 separately gave smaller validation gains.

A conditional paired-perturbation bootstrap of the softer-teacher VAL gain
(+0.000874473) spans [-0.001548145, +0.003327383]. It conditions on these fitted
models and ignores the adaptive model-selection history. The point gain alone
is not a robust new generalization result.

## C. Response-key geometry and donor-side identity

Run 36291130652 completed the registered 16-candidate refinement: 48 seed/config
records, comprising three authenticated reused controls and 45 newly trained
models. Original run 36290460680 was interrupted after its controls and part of
a further fit; its logged KeyboardInterrupt/cancellation was not a numerical
failure. Its incomplete fit was rerun and all existing complete files preserved.
All 96 selected matrices replayed exactly, including the reused controls.

| Selected representation change | Mean VAL PD | Canonical TEST PD | Mean TEST PD |
|---|---:|---:|---:|
| Softer-teacher control | 0.637902021 | 0.591840579 | 0.589482310 |
| Decoder-aware RMS-normalized keys | 0.638537523 | 0.589851505 | 0.589312472 |
| Hidden width768 | 0.638493767 | 0.591380758 | 0.590482783 |
| Observed-response-only donor keys | 0.640351804 | 0.590567815 | 0.589513085 |

The winner changes donor inputs from [0,R64,F64] to [0,R64,0]. Query inputs
remain [0,0,F64]. It removes ONLY the donor-side ridge identity, not the query's
biological identity, observed donor response features or donor expression values.
Teacher multiplier remains1.4 and KL remains the sole optimized loss.
The mean VAL gain over the original expanded KL recipe is +0.003324255; the
mean TEST gain is only +0.000358685. This is a validation improvement with little
change in test performance, not a large demonstrated deployment improvement.

Decoded key geometry uses C L with L L.T = B_center.T B_center, followed by
FIT-only uncentered SVD64 and normalization. It preserves decoded centered-gene
inner products before truncation. Independent per-coordinate scaling and a common
RMS were separate ablations. All transforms were saved and re-applied in replay.
Donor-side feature overrides were explicitly tested in both training and inference.

## D. Calibration and bounded final combinations

Run 36291187378 calibrated only the existing predicted gene-shift scale around
the stage-C validation winner. A common beta was selected from
[1,.75,1.25,.5,1.5,.25,2,0] by mean validation PD across all three seeds. Exact
baseline ties prefer1. The selected beta=.75 gives mean VAL0.640503320,
canonical TEST0.590494474 and mean TEST0.589294670. This small change is readout
calibration; it does not imply a better learned donor representation.

Final combinations are separately registered in final_combinations.json, with
no changes to input producers, split identities or metric weighting. Their
verified completion and the final selected configuration are recorded below.

## Provenance index

- Matched replay: provenance/response_objective/paper_splits/expanded_mse/
- Wider objective search: expanded_validation_search/objective_results/
- Lever search: expanded_validation_search/lever_results/
- Refinement: expanded_validation_search/refinement_results/
- First readout calibration: expanded_validation_search/readout_results/

The latter paths are under provenance/response_objective/. Each contains exact
configuration, selection, summary, replay-verification and Viper snapshot receipts.
Per-epoch scalar losses, per-term derivatives, checkpoints, predictions and data
are retained in the referenced snapshots. Review details are in REVIEW.md and
chronology in JOURNAL.md J027 onward. The code review is implementing-assistant
review, not an independent external review.

## E. Final result and stopping point

Run 36292202244 completed 21 fits; its control exactly replayed the preceding
response-only donor model. All42 selected matrices replayed exactly. The final
comparison retained the same three seeds,180 updates and fixed1703/82/272 inputs.

| Final combination | Mean VAL PD | Canonical TEST PD | Mean TEST PD |
|---|---:|---:|---:|
| response_decoded_white | 0.641335933 | 0.589795396 | 0.590083245 |
| response_mse_01 | 0.640519038 | 0.592026679 | 0.590597380 |
| response_mse_003 | 0.640426991 | 0.591158706 | 0.589948629 |
| control | 0.640351804 | 0.590567815 | 0.589513085 |
| response_decoded_rms | 0.639875420 | 0.587138764 | 0.587529675 |
| response_decoded_rms_mse01 | 0.639547035 | 0.588466232 | 0.589216492 |
| response_hidden_large | 0.639485528 | 0.589901718 | 0.589723789 |

The validation winner uses observed-response-only donor keys in decoded-gene
geometry with FIT per-coordinate standardization. It retains the softer teacher,
hidden384/latent128, learning rate.0002, weight decay.001, training temperature.041,
and KL as the sole optimized loss. Selected epochs are30/30/40. The actual teacher
temperature is0.0633545638324 (1.4 times the FIT-calibrated0.0452532598803).

Its raw mean VAL is0.641335933, canonical TEST0.589795396 and mean TEST0.590083245.
Final calibration run36292223905 selects beta=.75 using the same predeclared grid:
mean VAL0.641488639, canonical TEST0.589713648, mean TEST0.589870132.
All six calibrated prediction matrices and the entire validation-selection curve
replay exactly. No further configurations were tested after this final panel.

Compared with the original expanded KL baseline, the final validation gain is
+0.004461090 and test gain is+0.000715733. Validation improves in all three seeds:
+0.003389822,+0.003032422,+0.006961027. Test changes are mixed:
-0.003495835,+0.003204358,+0.002438674. The seed-averaged row scores improve for
44/82 validation and137/272 test perturbations. Conditional paired-bootstrap
intervals are[-0.002853553,+0.012783139] for VAL and[-0.005212032,+0.007047642]
for TEST. These intervals ignore adaptive selection and condition on the fitted
models; they do not establish a statistically supported generalization gain.

The achieved result is a higher observed validation score, not a large test
upgrade. The lower-MSE replay has a higher mean TEST score than the final
validation winner, but TEST was not used to choose configurations.

Final model snapshot:7fc98245a2be33d1937d0a8bf92f7dd02e90361e8a7d858a373b60f5cba381e8.
Final readout snapshot:3766523606202afe2230330ceebce909f7e2f7ae92470c3b388c1cf2a0fc9131.
Compact verified receipts are under expanded_validation_search/
final_combination_results/ and final_readout_results/. Both Actions completed
successfully on mantra-rico-l4. The research winner is indexed separately from
any production-model promotion.

## Winning prediction and optimized loss

The final query input is [0,0,F_i], the donor input is [0,R_j,0], and both are
encoded by the same Hopfield network. F_i is the fixed biological-prior Family64.
R_j is observed effect information projected in decoded-gene geometry, compressed
to 64 dimensions and standardized on FIT. Teacher temperature is 0.0633545638324.
The optimized loss is KL(T_decoded || softmax(S/.041)), excluding self donors
on FIT. No MSE or correlation term is active in the final selected model.
The final gene prediction is W(S; validation_selected_policy) V_fit + .75 s_hat.
Here V_fit is the measured matched-response donor-value bank and s_hat is the
existing predicted gene shift. Neither is replaced with validation/test truth.
