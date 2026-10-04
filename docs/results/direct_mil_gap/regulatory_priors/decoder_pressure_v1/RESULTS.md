# Decoder training pressure: diagnosis and short correction

Follow-up: the [two-epoch continuation](../calibrated_decoder_probe_v1/RESULTS.md) preserves the decoder correction through 28 updates. The biological mechanism still hurts prediction and shrinks to 5.22% influence. The results below remain the preceding diagnosis and three-update check.

**The short correction prevents almost all of the immediate decoder-only accuracy loss. Useful biological prediction remains unestablished.** The checkpoint diagnosis took 31.08 seconds; the matched correction check took 62.84 seconds. Both ran on L4 through GitHub Actions with separate 90-second compute caps.

[Diagnosis Actions](https://github.com/pvd232/rico-rebuild/actions/runs/36747665270) · [correction Actions](https://github.com/pvd232/rico-rebuild/actions/runs/36748089313) · [checkpoint and artifact receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/decoder_pressure_v1/github_receipt.json)

## What caused the measured decoder damage?

The prior full run identified changes to the inherited linear response map as harmful. This follow-up distinguishes a common amplitude change from unequal reweighting of the 210 response components. All interventions below keep the saved real-arm backbone, mechanism and nonlinear terms fixed.

| Saved full checkpoint intervention | Full FIT | TUNE | HOLD |
|---|---:|---:|---:|
| Trained decoder unchanged | 0.449380 | 0.647338 | 0.603002 |
| Double all current linear response gains | 0.443999 | 0.650318 | 0.606758 |
| Equalize gains at their current median, 0.514554 | 0.439324 | 0.660343 | 0.615347 |
| Restore every inherited gain to 1 | 0.433542 | 0.662198 | 0.616886 |

Equalizing relative weights recovers much more held-out performance than doubling amplitude. Our earlier emphasis on overall shrinkage was incomplete: unequal component weighting is the larger measured problem. These interventions overlap and their improvements should not be added as independent effects. Full FIT here uses all 1,703 rows; the earlier report's FIT monitor used 128 rows.

![Gain-intervention curves](../../../../../archive/reports/direct_mil_gap/regulatory_priors/decoder_pressure_v1/gain_interventions.png)

The FIT and held-out preferences differ. FIT benefits from the learned unequal weighting; TUNE and HOLD improve when it is removed. A useful response representation survives in the backbone, while the new decoder learns a transformation that generalizes poorly.

## Exact readout and signed-pressure checks

Training and evaluation targets, donor memory and decoder agree to numerical precision. Maximum FIT target difference is 1.19e-7; memory and basis differences are zero. Under identical clean inputs and hidden donors, maximum retrieval-weight difference is 1.34e-7 and response-coefficient difference is 9.54e-7. The temperature transform is consistent. No material numerical mismatch was found in these checks.

The pressure diagnostic uses the same 128 fixed FIT rows under four input conditions. It measures the directional derivative of the deployed expression loss, with and without the existing reliability weights. The following numbers use reliability weights and omit the common positive gene-loss multiplier 0.2. Positive derivatives mean gradient descent pushes **away from** equalizing the response gains.

| FIT condition | Derivative toward equal gains at fixed median |
|---|---:|
| Clean, leave-one-out donors | -0.000635 |
| Clean, extra donors hidden | -0.000677 |
| Family64 noise, leave-one-out donors | +0.005607 |
| Family64 noise, extra donors hidden | +0.005382 |

Family64 noise at the existing strength 0.6 flips this local weighted-loss preference. Extra donor hiding has little effect on these four measurements. Under unweighted FIT loss, even clean inputs locally favor some unequal weighting, so noise is an amplifier rather than an established sole cause. These are local measurements at one trained checkpoint and one FIT batch, not a causal replay of the entire training history. Simulated donor withholding does not undo previous training on FIT identities.

Pressure toward lower common amplitude remains under every condition. For the inherited response-only predictor, its gain derivative is approximately zero without the control shift, as Pearson scale invariance requires; it becomes nonzero when the control shift is included. This locates the common-gain pressure in the balance of response and shift. It does not establish that the shift itself is incorrect.

Analytic derivatives agree with central finite differences to a maximum absolute error of 1.47e-6. One reversible decoder-only Adam update decreases the mean response gain by 0.005178, with 60.95% of gains decreasing. It uses a fresh diagnostic optimizer on cached clean/hidden FIT inputs, not the saved training optimizer's momentum; the original checkpoint is restored afterwards.

[Raw diagnostic record](../../../../../archive/reports/direct_mil_gap/regulatory_priors/decoder_pressure_v1/pressure.json) · [per-perturbation scores in the original Actions artifact](https://github.com/pvd232/rico-rebuild/actions/runs/36747665270/artifacts/11113177132) · [diagnostic code](../../../../tools/diagnose_decoder_pressure.py)

## The correction tested

The new constrained decoder preserves the inherited linear response-factor gains at 1 during training. The paired-SiLU decoder has an exact linear part and a nonlinear part. After each optimizer update, an affine projection of its input weights restores the linear response map while retaining the spectral bound. Its forward method remains the same shared dense representation and output map.

The activity columns, nonlinear interactions, output weights and complete AG backbone remain trainable. There is no added output bypass or separately fitted residual target. This explicitly restricts one overfitting route; it does not change targets, remove biology or establish that every possible nonlinear distortion is safe. No gain was selected from the diagnostic HOLD curves: 1 is the inherited initialization.

We retain Family64 noise, donor hiding, all original loss weights and teacher alignment at 1 for this comparison. This isolates the new linear-map constraint. Removing noise or changing distillation was not part of the correction check.

## Matched three-update result

The correction restarts from the same parent checkpoint as the earlier short check, with the same initialized parameters and FIT/hiding streams. Each arm takes three batches of 32 FIT examples; this is not a full epoch or a convergence result.

| Arm | Earlier free decoder TUNE | Earlier free decoder HOLD | Constrained decoder TUNE | Constrained decoder HOLD |
|---|---:|---:|---:|---:|
| Mechanism disabled during training | 0.638220 | 0.596594 | 0.661927 | 0.618533 |
| Real mechanism | 0.632849 | 0.592002 | 0.641264 | 0.600562 |
| Shuffled targets | 0.631862 | 0.591847 | 0.640074 | 0.600300 |

The control begins at 0.661985 TUNE / 0.618682 HOLD. Its constrained endpoint is close to that starting point; the earlier free decoder lost 0.022088 HOLD within the same three updates. The constraint prevents almost all of that immediate decoder-only damage while both the backbone and decoder parameters continue changing.

The corrected real mechanism beats its shuffled control by 0.001190 TUNE / 0.000262 HOLD. Both still trail the disabled-input control substantially. Disabling the real checkpoint's mechanism gives **0.661928 TUNE / 0.618545 HOLD**, exposing an early mechanism penalty of about 0.018 HOLD. This small real-versus-shuffled difference is not evidence of a reliable biological improvement.

The real mechanism retains **27.19%** of the fixed FIT calibration response RMS. It is active rather than numerically silent, and the expression loss reaches the process-source, relation and terminal parameters. All those parameter groups move. The run has finite gradients, zero clipped steps, maximum gradient norm 0.412190 and peak CUDA allocation 11.41 GB. Maximum response-gain error is below 1e-7, and both decoder spectral norms remain below 1.06. Three focused tests pass locally and on Actions; all saved checkpoints strictly reload and replay their scores within 3e-7.

[Corrected integration record](../../../../../archive/reports/direct_mil_gap/regulatory_priors/calibrated_decoder_v1/integration.json) · [matched reference check](../../../../../archive/reports/direct_mil_gap/regulatory_priors/shared_decoder_v1/integration.json) · [machine-readable comparison](../../../../../archive/reports/direct_mil_gap/regulatory_priors/decoder_pressure_v1/comparison.json) · [decoder implementation](../../../../src/rico/domain/shared_mechanism_decoder.py)

## Decision and limits

Retain this correction as a candidate for the next bounded training comparison. It isolates and prevents the observed immediate linear-decoder failure. It has not yet demonstrated durable generalization or beneficial mechanisms. The remaining question is whether the substantial initial mechanism disturbance can learn a useful target-specific pattern under this constraint, rather than merely shrink again.

No additional full run was launched. Existing AG, Reactome, complex, signaling, GO-CAM, RNA-processing and stress routes remain unchanged; source and cell-context limitations remain. Family64 is unchanged and Joung-free, and no external response supervision was added. Results are single-seed development evidence; HOLD has been repeatedly inspected. The linked receipt identifies code revisions, artifacts and saved-model hashes.
