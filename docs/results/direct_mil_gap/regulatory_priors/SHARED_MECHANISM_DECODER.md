# Shared mechanistic expression decoder

The [fresh 16-epoch matched comparison](fresh_unified_v1/RESULTS.md) is complete. All response-predictor parameters were newly initialized and trained jointly on the complete FIT set. Final TUNE/HOLD: heterogeneous baseline 0.661991354/0.619210641; real priors 0.662274936/0.619135903; shuffled targets 0.662271034/0.619127199. Historical HOLD is recovered, but a substantive biological-input gain is not established. The endpoint audit confirms 80 HOLD queries with zero activity output and another 25 with very weak signals. FIT-learned programs for missing terminal routes remain unimplemented. The upstream teacher and cached control-state predictions were reused, so the complete input-to-model rebuild is still outstanding.

[Fresh-training acceptance and remaining rebuild requirements](UNIFIED_TRAINING_ACCEPTANCE.md).

## Historical development record before the fresh comparison

The [older AG integration correction and joint follow-ups](ag_context_v1/RESULTS.md) recover the historical HOLD target. Forced regulatory mixing caused most of the current warm-start penalty; bounded context modulation removes that automatic dilution while retaining AG evidence and learned directed activity. Three joint updates reach TUNE 0.662533157 / HOLD 0.618856263. A further joint update with full-FIT shared-gain gradients reaches 0.662550694 / 0.618861495. Real targets still beat shuffled targets, but activity-disabled HOLD is 0.618870064: net mechanism benefit remains unproven. All results are temporary warm-start diagnostics; fresh unified training remains required.

Earlier follow-ups are retained below as historical results.

The [preserved-mechanism warm start](preserved_mechanism_v1/RESULTS.md) restores the successful backbone while retaining the learned signed activity model and calibration exactly. Its measured mechanism effect is unchanged. Reinitializing only the older AG response-message parameters gives TUNE 0.662405587 / HOLD 0.618767230, with all topology and assay inputs retained. Real mechanism targets still exceed checkpoint shuffling. The saved, replay-verified warm start remains below historical HOLD 0.618852720; the remaining correction concerns the older AG route. No training update or full run was launched.

The [baseline recovery investigation](baseline_recovery_v1/RESULTS.md) is complete: the historical checkpoint replays at TUNE 0.662507765 / HOLD 0.618852720, but the complete AG/activity model has not recovered it. Checkpoint interventions identify harmful old AG messages before continuation. Resetting Adam worsens the result; clean direct expression finishing improves FIT while worsening TUNE/HOLD. Three capped Actions probes took 142.53 seconds of main compute in total. Stop extending this parent unchanged; a new integration must preserve the successful starting prediction and test useful AG/activity contribution jointly. No full run was launched.

The [71-second signed-activity joint check](signed_activity_v1/RESULTS.md) is complete. Unit channel directions and a shared bounded signed-gain budget replace free activity-column magnitudes. Four matched updates increase real activity influence from 0.034% to 0.518% of the FIT reference and learn both signs. Correct evidence beats shuffled evidence on TUNE/HOLD, but still loses 0.000008 HOLD to activity-disabled control. That control itself loses 0.000209 HOLD during continuation. Calibration is functional; a robust predictive gain and longer-training stability remain unestablished.

The [58-second activity sign/strength probe](activity_pressure_v1/RESULTS.md) is complete. The actual FIT expression loss pushes the harmful channels to shrink with clean inputs and with training noise. Distal AG is too strong at this checkpoint; reversing it does not help. Weak reversed RNA-process input yields only +0.000006 TUNE / +0.000008 HOLD. The next training correction concerns FIT-supported signed calibration inside the shared decoder, while raw normalization remains causally untested. No model was trained or selected in this probe.

Latest: the [41-second channel audit](channel_audit_v1/RESULTS.md) is complete. Removing distal AG terminal activity recovers 56% of the current HOLD mechanism penalty; that channel also hurts alone. Correct distal targets outperform shuffled targets slightly on TUNE/HOLD, but no standalone channel improves both splits over all-off. RNA-process and eCLIP channels also hurt alone. The next unresolved issue is signed activity-to-expression translation and channel calibration, not solely channel interactions. The original AG backbone remains active throughout these interventions. No new training run was launched.

Latest: the [fixed two-epoch constrained probe](calibrated_decoder_probe_v1/RESULTS.md) completed in 314 seconds. The linear calibration correction remains stable and the nonlinear decoder adds negligible harm, but the real mechanism still reduces HOLD by 0.001059 when enabled. Its influence falls to 5.22% of the fixed FIT response RMS; correct and shuffled evidence remain nearly tied. No full constrained run has been performed.

Status: the integration check and full matched comparison are complete. The full predictive result is negative; see [results, curves and checkpoint diagnosis](shared_decoder_full_v1/RESULTS.md).

The subsequent [31-second pressure diagnosis and 63-second correction check](decoder_pressure_v1/RESULTS.md) distinguish unequal response-component weighting from common amplitude. Equalizing weights recovers substantially more HOLD than amplitude alone. A constraint preserving the inherited linear map prevents the immediate decoder-only loss in a matched three-update check (HOLD 0.618533 versus 0.596594 with the free decoder). The real biological branch remains active and harmful at this early endpoint; useful biological prediction and full-training stability remain unestablished.

The previous model changed predictions by only about 0.03% RMS when its new
mechanism input was removed. Its final HOLD score was essentially unchanged.
That result did not establish whether the acquired biology was useful. The
readout accepted a finished expression prediction, gave the mechanism a
0.04/13 multiplier, and stayed within a small distance of its initial function.

This candidate replaces that readout. All 210 retrieved response coefficients
are multiplied by their corresponding gene-basis loadings, without summing
them to a finished prediction. These 210 per-gene features and all 13 typed
mechanism channels enter one learned dense 64-unit representation. A paired
SiLU activation and a single learned output map predict expression. There is
no output skip. The inherited control shift remains part of the evaluated
readout in every arm. The 64-unit hidden representation is learned compression;
it is not asserted to preserve every useful interaction among its 223 inputs.

Both input blocks have equal aggregate energy on a fixed 128-query FIT
calibration batch. Initialization recovers the inherited linear factor sum
and an activity pattern with 50% of that sum's FIT RMS, through mixed hidden
units. This deliberately substantial scale tests learnability; it is not a
biological effect-size assertion. No TUNE/HOLD outcomes or FIT response targets
set the calibration. The 50% initialization is not a permanent lower bound.

Both decoder maps have absolute spectral norms capped at 1.5. Their distance
from initialization is unrestricted. The fixed output scale is recorded.
The original AG evidence-map bounds of 1 remain in place. The entire AG
heterograph, process/signaling/stress/RNA activity graph, and shared decoder
optimize jointly. The evaluated expression correlation objective trains the
new parameters; teacher alignment remains 1 and does not directly supervise
the activity branch. Family64 and response-supervision exclusions are unchanged.

The control has the same decoder, initialization, parameter inventory, and
optimizer schedule, with the mechanism input zeroed. Real and target-shuffled
evidence are the other two arms. The null preserves per-query channel coverage
and norms. This control isolates the biological input from the added decoder
capacity; it is not an unchanged historical baseline. The historical baseline
remains a separate reference.

The first Actions job is capped at 90 seconds for the GPU check, with three
updates per arm. It checks direct expression-loss gradients into activity
relations, process-source gains, terminal effects, and both decoder maps;
actual parameter movement; finite gradients; prediction sensitivity before
and after training; all-GPU activity state; absolute gain bounds; identical
initial parameters and training/hiding streams; strict checkpoint replay.
The mechanism must retain at least 5% of the calibration prediction RMS and
the real arm must improve its FIT monitor to qualify for a full run. These
are functional checks, not evidence that the real prior beats its null.

If the check passes, the fixed full comparison has 16 epochs/224 updates per
arm. The backbone continues at 0.0003, then 0.0001 after epoch 8; it does not
restart at 0.001. New parameters use 0.001 then 0.0003. All arms use the same
schedule. TUNE and HOLD are reported for every arm and for mechanism-disabled
evaluation. HOLD is development evidence after repeated inspection. Endpoint
and gate are fixed before outcomes; no checkpoint is chosen on HOLD.

Code: `src/rico/domain/shared_mechanism_decoder.py`.
Runner: `tools/check_shared_mechanism_decoder.py`.
Actions entry points: `shared_decoder_check`, `shared_decoder_full` in
`direct-mil-regulatory-graph.yml`.

## Integration result

[Actions run](https://github.com/pvd232/rico-rebuild/actions/runs/36731027928),
[raw integration record](../../../../archive/reports/direct_mil_gap/regulatory_priors/shared_decoder_v1/integration.json), and
[checkpoint hashes](../../../../archive/reports/direct_mil_gap/regulatory_priors/shared_decoder_v1/github_receipt.json).

The mechanism remains substantial after three matched updates: disabling it
changes FIT predictions by 26.96% of the fixed calibration expression RMS.
The expression loss directly reaches relation logits (gradient norm 0.00217),
process-source logits (0.000415), and terminal effects (0.000690). All three
parameter groups actually move. Peak allocated CUDA memory is 11.41 GB; no
gradient was clipped and all checkpoint replays match. Initial parameters and
FIT/hiding streams match exactly across arms.

There is a concrete concern: the flexible decoder itself starts overfitting
quickly. The disabled-input control improves FIT from 0.42265 to 0.43083 while
TUNE drops from 0.66199 to 0.63822 and HOLD from 0.61868 to 0.59659. The real
arm recovers some of its deliberate initial disturbance (FIT 0.38457 to
0.41593, TUNE 0.60411 to 0.63285, HOLD 0.56712 to 0.59200). The shuffled
arm reaches 0.63186 TUNE and 0.59185 HOLD. These three-update differences do
not establish convergence or useful biology. Disabling the real arm's activity
raises TUNE to 0.65184 and HOLD to 0.60868 at this early checkpoint.

The predefined FIT-only functional gate passes. The fixed full comparison is
needed to determine whether the initial deterioration recovers and whether
real evidence outperforms the matched null after training. No predictive
success is claimed from this integration check.

The first full launch, [36731561679](https://github.com/pvd232/rico-rebuild/actions/runs/36731561679), was stopped during the control arm to correct an orchestration bug: the preflight sensitivity threshold also applied at the full endpoint. The corrected runner records suppression as a valid scientific outcome and saves each epoch checkpoint. This changes result retention only, not model equations, hyperparameters, or the predefined endpoint. The replacement run restarts from the same parent.

## Full result and decoder diagnosis

All three 16-epoch arms completed. Real evidence scores 0.647338 TUNE / 0.603002 HOLD, versus 0.648638 / 0.604136 for shuffled targets and 0.651165 / 0.606043 for the disabled-input training control. The historical heterogeneous reference remains higher.

The decoder attenuates inherited response factors (real-arm median linear gain 0.514554 from 1). Restoring only those gains gives 0.662198 TUNE / 0.616886 HOLD, while disabling only the mechanism gives 0.647689 / 0.603295. The mechanism also shrinks to 1.4225% of fixed FIT calibration RMS. These are diagnostic interventions, not a validated trained replacement. [Full explanation and receipts](shared_decoder_full_v1/RESULTS.md).
