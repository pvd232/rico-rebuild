# Saved-checkpoint activity-channel audit

The 13-channel audit completed in **41.26 seconds**, using 3.74 GB peak CUDA memory and no training updates. The main result is that the distal AG activity channel causes the largest measured penalty, and it also hurts when used alone. Harmful interactions between otherwise useful channels therefore cannot explain the whole failure. The mechanism already hurts the clean FIT evaluation at this checkpoint; generalization alone cannot explain it.

[Successful GitHub Actions run](https://github.com/pvd232/rico-rebuild/actions/runs/36751174004) · [execution and checkpoint receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/channel_audit_v1/github_receipt.json) · [all 54 intervention scores](ALL_SCORES.md) · [aggregate diagnostics](../../../../../archive/reports/direct_mil_gap/regulatory_priors/channel_audit_v1/channel_audit.json)

## What was tested

This is the real-evidence checkpoint after the fixed two-epoch, 28-update [calibrated-decoder experiment](../calibrated_decoder_probe_v1/RESULTS.md). For each channel we removed it from the full mechanism, retained it alone, retained its target-shuffled version alone, and shuffled only that channel within the full mechanism. The target permutation is the saved seed-91517 null; it preserves every query/channel's input norm and number of nonzero targets. It does not promise identical output norms after the nonlinear decoder.

The full AG heterograph, learned upstream activity states, all weights, response-factor calibration and inherited control shift remain fixed. These interventions operate on **terminal activity inputs**. Removing `ag_distal` here does **not** remove the original AG region graph from the heterogeneous backbone, nor the separate stress-to-AG channel. The current shared decoder still jointly represents baseline response factors and activity inputs. We did not fit a residual predictor or alter the training objective.

We evaluated all 1,703 FIT, 82 TUNE and 272 HOLD perturbations. FIT uses clean inputs with the query's own donor excluded, without the training-time artificial donor hiding or Family64 noise. Its full-set score is not directly comparable to the 128-query FIT monitor reported during training. The same 128-query subset, TUNE and HOLD reproduce the previous full/off scores within **2.3e-9**. The cached hidden-layer calculation agrees with direct forward predictions within 6.8e-7; CPU tests cover all intervention types against the full nonlinear forward.

## The consequential comparisons

| Fixed-checkpoint intervention | FIT, all 1,703 | TUNE | HOLD |
|---|---:|---:|---:|
| All activity channels enabled | 0.428294 | 0.660475 | 0.617112 |
| All activity channels disabled | 0.429686 | 0.661666 | 0.618171 |
| Remove distal AG activity only | 0.429108 | 0.660944 | 0.617706 |
| Distal AG activity alone | 0.428819 | 0.661133 | 0.617548 |
| Distal AG activity alone, shuffled targets | 0.428832 | 0.660882 | 0.617452 |
| Remove RNA-process targets only | 0.428358 | 0.660625 | 0.617275 |
| Remove eCLIP activity only | 0.428384 | 0.660640 | 0.617244 |

**Distal AG is the largest harmful terminal channel.** Removing it improves TUNE by 0.000469 and HOLD by 0.000593, recovering 39% and 56% of the respective full-versus-off penalties. It is active for 60/82 TUNE and 180/272 HOLD perturbations. Alone, it still reduces TUNE by 0.000533 and HOLD by 0.000623 relative to the same checkpoint with all activity inputs off. The failure is therefore present in its learned activity-to-expression mapping even without the other channels.

**Its target assignments are not interchangeable with the null.** Alone, correct distal AG targets beat shuffled targets by 0.000251 TUNE and 0.000097 HOLD. Shuffling that channel in the full background also worsens HOLD by 0.000114. Both standalone versions nevertheless lose to disabling the mechanism. The correct-target advantage is a clue worth retaining, not proof of a useful trained biological contribution: it is one checkpoint and one permutation, and the standalone advantage does not hold on clean FIT.

**The RNA routes also contribute harm.** Removing RNA-process targets improves TUNE/HOLD by 0.000150/0.000163; removing direct eCLIP targets improves them by 0.000165/0.000132. These are separate interventions, so their recoveries must not be added as a measured joint effect. Both channels hurt when retained alone, and their correct targets perform worse than the permuted targets on TUNE and HOLD. The candidate-target assumptions and learned effect translation need inspection; this does not establish that eCLIP binding data itself is wrong or uninformative.

**No standalone channel improves both TUNE and HOLD over all-off.** Proximal AG and Reactome RNA products have small positive HOLD effects (+0.000007 and +0.000008), with slightly negative TUNE effects. Proximal AG does help within the full background: removing it reduces both TUNE and HOLD. Thus interactions exist, but they do not rescue the broad standalone weakness. The Reactome RNA-product route covers only 14 TUNE and 39 HOLD queries; its tiny aggregate effect should not be interpreted as a broad solution for RNA-processing perturbations. Stress channels have smaller, mixed effects and do not currently supply a convincing standalone benefit.

![Channel removal, standalone contribution and target-assignment sensitivity](../../../../../archive/reports/direct_mil_gap/regulatory_priors/channel_audit_v1/channel_effects.png)

Positive values in the left panel mean removing a channel helps. Positive values in the middle mean the channel helps alone. Positive values on the right mean correct targets outperform the permutation. These answer different questions; a positive value on the right does not imply a useful contribution over all-off.

## What this changes about the failure hypothesis

The fixed response-factor calibration survived the two-epoch probe. This audit localizes the remaining penalty to activity-to-expression inputs that mostly fail even in isolation. A pure channel-combination explanation is insufficient. The next question is why these inputs have the wrong expression effect at their learned signs and scales, especially distal AG and the two RNA routes. The audit does not yet separate inappropriate response direction, scale, missing cell/perturbation context, and insufficient optimization during only 28 updates.

There is a concrete calibration issue to inspect. The existing activity calibration multiplies each channel by the reciprocal of its median nonzero FIT raw RMS before radial bounding. The saved distal AG multiplier is **50,456,832**, corresponding to an initial active median raw RMS of about **1.98e-8**. Stress-distal AG uses **3.94e11**. This can put strongly attenuated routes onto comparable feature scales. Large normalization factors alone are not numerical errors, since raw units are arbitrary; however, this normalization does not preserve weak-path attenuation as uncertainty about biological effect size. The 50% aggregate initialization and subsequent learned suppression were never evidence that those individual channel scales were biologically appropriate.

The shared decoder can also invert a channel globally. Its learned linear contribution has a negative coefficient for the curated activating TF channel (-0.00256), while the terminal graph itself carries activating signs. The nonlinear contribution also matters, so this is not proof that every activating edge is reversed. It does show that preserving signs in the prior does not by itself preserve them in the expression prediction. Both the channel calibration and the downstream signed translation are inspectable implementation choices, not missing database coverage.

**Next focused test:** use FIT alone to measure the actual expression loss's signed pressure on each channel, distinguish rescaling from reversal, and check whether the pressure comes from normalization or from the target pattern. Preserve AG, explicit activity states and joint optimization. Any correction should be trained inside the shared predictor and compared with a coverage-matched shuffled control. Do not choose a subset from these HOLD ablations and call the resulting checkpoint a successful model. More sources or a longer unchanged run are not supported by this diagnostic.

## Coverage and exact records

"Active" means bounded terminal channel RMS exceeds 1e-12. This is computational activity, not verified biological engagement. Per-channel target counts, activity RMS, prediction RMS, effective linear gains, all intervention scores and active-only summaries are in [channel_audit.json](../../../../../archive/reports/direct_mil_gap/regulatory_priors/channel_audit_v1/channel_audit.json). Query-level arrays remain in the [Actions artifact](https://github.com/pvd232/rico-rebuild/actions/runs/36751174004/artifacts/11115006200).

| Channel | Active FIT / 1,703 | Active TUNE / 82 | Active HOLD / 272 |
|---|---:|---:|---:|
| RNA process targets | 284 | 21 | 80 |
| AG distal | 955 | 60 | 180 |
| AG proximal | 955 | 60 | 180 |
| Curated repressive TF targets | 938 | 60 | 178 |
| Curated activating TF targets | 947 | 59 | 180 |
| Curated unsigned TF targets | 952 | 59 | 181 |
| eCLIP RNA binding | 954 | 58 | 183 |
| Reactome RNA products | 151 | 14 | 39 |
| Stress → AG distal | 304 | 22 | 87 |
| Stress → AG proximal | 304 | 22 | 87 |
| Stress → repressive TF targets | 232 | 16 | 66 |
| Stress → activating TF targets | 304 | 22 | 87 |
| Stress → unsigned TF targets | 304 | 22 | 87 |

The [first attempt](https://github.com/pvd232/rico-rebuild/actions/runs/36751023915) stopped before scoring on a diagnostic buffer dtype mismatch. The corrected job completed under the same 90-second process cap; no checkpoint or model weights changed. The 41.26-second figure covers environment loading and the completed calculation; the complete successful Actions job took 59 seconds. The query-level artifact has 30-day retention. No new model was trained or selected. All HOLD comparisons here are exploratory development evidence after repeated inspection, not an untouched paper benchmark.
