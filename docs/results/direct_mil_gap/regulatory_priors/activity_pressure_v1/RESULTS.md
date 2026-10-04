# Activity sign and strength under the actual FIT loss

The probe completed in **57.81 seconds** under the 90-second Actions cap, with 4.22 GB peak CUDA allocation. It shows that the evaluated expression loss already pushes the harmful channels to shrink on clean FIT inputs. Donor hiding and Family64 noise preserve that pressure. Distal AG has excessive strength at this checkpoint, while the RNA-process route has a small signal in the opposite input direction. A uniform sign flip is unsupported, and the observed positive effects remain tiny.

[GitHub Actions execution](https://github.com/pvd232/rico-rebuild/actions/runs/36752355877) · [receipt and hashes](../../../../../archive/reports/direct_mil_gap/regulatory_priors/activity_pressure_v1/github_receipt.json) · [all fixed-gain scores and derivatives](ALL_SCORES.md) · [aggregate JSON](../../../../../archive/reports/direct_mil_gap/regulatory_priors/activity_pressure_v1/activity_pressure.json)

## What was measured

The checkpoint is the same real-evidence, two-epoch calibrated decoder used in the [13-channel audit](../channel_audit_v1/RESULTS.md). All model weights, the original AG heterograph, directed activity graph, inherited response calibration, and control shift remain fixed. No model was trained, no gain was fitted, and no subset was selected.

For the same fixed 128 FIT queries, we differentiate the actual expression objective, including its 0.2 coefficient and reliability weights, with respect to virtual multipliers on all 13 terminal activity channels. Positive loss derivative means gradient descent would reduce a multiplier. We measure this at the current full mechanism and at all activity inputs zero. The latter distinguishes the locally preferred direction from simply reducing a large current contribution.

The three conditions are clean leave-one-out evaluation, training-mode donor hiding without Family64 noise, and training-mode donor hiding with the configured Family64 noise of 0.6. The actual training objective wrapper supplies the hidden/noisy retrieval coefficients, including the deployed temperature transformation. Gradients use only FIT responses. A fixed donor mask and noise draw keep this a short diagnostic. Targets are cast to FP64 for stable finite differences without changing their values.

Separately, we evaluate five predeclared gains, **-1, -0.25, 0, +0.25, +1**, for each channel alone, with correct and target-shuffled inputs. The permutation preserves input norm and support for each query/channel at each gain. These curves cover all 1,703 FIT, 82 TUNE and 272 HOLD queries. Negative gain reverses the terminal input; the shared nonlinear decoder remains intact, so its complete prediction need not reverse exactly.

## The decisive findings

**The expression objective already asks the dominant harmful channels to weaken.** Distal AG's loss derivative at current full strength is +3.049e-4 with clean inputs, +3.046e-4 with donor hiding, and +3.265e-4 with hiding plus noise. RNA-process and eCLIP derivatives are also positive in all three conditions. The pressure exists before adding noise. On this batch, noise increases the strength of that pressure; it does not create it.

These are derivatives of the expression loss itself. Teacher alignment has no direct dependence on the virtual terminal inputs. It still affects the trained backbone indirectly. This probe supplies no evidence that removing distillation would fix the terminal-channel problem. The derivatives describe local functional pressure, not measured Adam updates through the actual model's parameterization and optimizer moments.

**Distal AG's main measured problem is excessive strength, and reversal fails.** On the weighted FIT monitor, its derivative at zero is negative in all three conditions, favoring a small positive input. At current full strength, the derivative is positive, favoring shrinkage. However, every tested nonzero standalone gain loses to all-off on the complete clean FIT set and HOLD. The fixed +0.25 intervention reduces its standalone HOLD penalty from 0.000623 to 0.000031, about 95%, while leaving a small penalty. Full reversal still loses 0.000416 HOLD. This supports weaker influence at this checkpoint, not a blanket sign correction or an established useful AG effect.

The distinction between the weighted 128-query gradient and the unweighted full-FIT curve matters. The first identifies local objective pressure on the fixed diagnostic batch; it cannot select a generally useful gain. No continuous optimum was searched.

**RNA-process targets contain a weak opposite-direction signal.** Their derivative at zero is positive under all three FIT conditions. Using only this channel at gain -0.25 improves full FIT by 0.0000025, TUNE by 0.0000058 and HOLD by 0.0000081 over all-off. The matching shuffled pattern reduces all three scores. This is consistent with an imperfect learned sign/strength, but the benefit is too small and too exploratory to establish successful biological prediction. Reversing at full magnitude harms both held-out splits, so sign alone is insufficient.

**Direct eCLIP is similar but less consistent.** At -0.25, TUNE/HOLD improve by 0.0000051/0.0000039, while full FIT changes by -0.0000006. Correct targets outperform the matched shuffled pattern at that gain. The weighted FIT monitor prefers the reverse direction locally, but the whole-FIT effect is essentially flat. This is a small lead rather than a stable generalization result.

**The curated activating TF channel should not simply be flipped to enforce a biological sign.** Its standalone -1 intervention worsens HOLD by 0.000274 versus all-off; its current +1 intervention loses 0.000089. The decoder's negative linear coefficient in the preceding audit was a reason to inspect translation, not proof that reversing this whole channel would help. Effects depend on the complete upstream activity and decoder context.

| Standalone intervention | FIT, all 1,703 | TUNE | HOLD |
|---|---:|---:|---:|
| All activity inputs off | 0.429686386 | 0.661665868 | 0.618171444 |
| Distal AG, gain +1 | 0.428818760 | 0.661132946 | 0.617548484 |
| Distal AG, gain +0.25 | 0.429628181 | 0.661665302 | 0.618140564 |
| Distal AG, gain -1 | 0.429109172 | 0.660802001 | 0.617755739 |
| RNA-process targets, gain -0.25 | 0.429688892 | 0.661671716 | 0.618179517 |
| Same RNA-process gain, shuffled targets | 0.429685410 | 0.661660365 | 0.618168659 |
| eCLIP, gain -0.25 | 0.429685746 | 0.661670990 | 0.618175336 |
| Same eCLIP gain, shuffled targets | 0.429684693 | 0.661653390 | 0.618169495 |

All other terminal activity inputs are zero in these rows. These are distinct checkpoint interventions, not additive effects or trained competing models. The original backbone, including AG, stays active. Full-mechanism scores replay at TUNE 0.660475108 / HOLD 0.617112443.

![Fixed signed-gain curves with correct and shuffled targets](../../../../../archive/reports/direct_mil_gap/regulatory_priors/activity_pressure_v1/signed_gain_curves.png)

Several other small interventions improve both held-out splits, including +0.25 proximal AG and unsigned curated targets. Their HOLD effects are at most a few millionths, and none yields a broad recovery of useful mechanism signal. Every channel, gain and null is disclosed in [ALL_SCORES.md](ALL_SCORES.md); the displayed four channels were already implicated by the preceding audit.

## What this supports next

The observed loss pressure is consistent with the activity suppression seen during the two-epoch run. The mechanism presents expression changes that are too strong or poorly oriented, and the actual prediction objective rewards reducing them. This is stronger evidence for a problem in the current activity representation and calibration than for an objective that actively demands larger harmful terminal messages.

A training correction should make signed channel strength explicit inside the shared decoder, use FIT-supported initialization and uncertainty about weak paths, and retain joint optimization with the AG backbone. The present calibration's reciprocal amplification and 50%-of-response initial influence require a matched training comparison before claiming they caused the failure. This probe rescales already bounded inputs; it holds the raw normalization rule fixed. It therefore **does not isolate that rule's causal contribution**. Direct gradient directions also do not establish that the existing optimizer can discover the useful small directions efficiently.

The central acceptance criterion remains correctly assigned targets outperforming a matched shuffled control after training. Removing damage by shrinking a channel is insufficient by itself. The tiny RNA gains are a focused lead for signed response translation; they do not justify promoting a hand-adjusted checkpoint or an unchanged long run.

## Verification and limits

Cached signed-gain predictions and their gradients match direct nonlinear forward calculations in CPU tests. FIT analytic gain derivatives agree with central differences to within 4.9e-8. Full/off saved-checkpoint scores replay within 2.3e-9. Source checkpoint and graph hashes are verified in the job. Full per-query arrays remain in the [existing Actions artifact](https://github.com/pvd232/rico-rebuild/actions/runs/36752355877/artifacts/11114973373); only aggregate metrics, plots and receipts are committed.

The JSON also records derivatives along an interpolation toward shuffled targets. Such interpolation can reduce input norm, so that derivative combines strength and pattern changes. It must not be described as isolated pressure for incorrect targets. The discrete matched-norm endpoints supply the target-assignment comparison.

This is one checkpoint, one FIT gradient batch, one mask/noise draw and one target permutation. All gain values were fixed before execution; no endpoint was selected from their scores. TUNE and HOLD curves are descriptive, and repeatedly inspected HOLD remains development evidence. No model or architecture change was trained in this probe.
