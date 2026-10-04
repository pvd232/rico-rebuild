# Correct the older AG route while retaining learned process activity

The corrected joint model recovers the historical HOLD target. Three joint updates reach **0.618856263**; one further joint update with population-averaged activity-gain gradients reaches **0.618861495**, compared with the verified heterogeneous reference **0.618852720**. The older AG integration no longer imposes an automatic penalty merely because regulatory edges exist. Its newly trained context input has a small positive checkpoint effect on TUNE and HOLD. The learned process activity still beats shuffled terminal targets, but remains harmful relative to disabling it. This is progress on integration, not evidence of a robust biological gain or a completed fresh model.

These are temporary warm-start diagnostics. The successful backbone and learned signed activity are retained from the [verified preserved checkpoint](../preserved_mechanism_v1/RESULTS.md). [Fresh unified training from documented inputs](../UNIFIED_TRAINING_ACCEPTANCE.md) remains required. No cached prediction is used as a forward result or training target. No prior assets or external response supervision were added. HOLD remains development evidence.

## What was wrong with the old route

The old gene update allocated a share of the available message budget to regulatory relations. Their presence therefore reduced the contribution of the established graph before the new content had demonstrated any predictive value. A neutral occupancy gate did not mean a neutral model change. This is separate from the earlier excessive projection gains.

The checkpoint diagnosis separates that forced reweighting from the value content of the messages. Retaining the old content while removing the forced dilution recovers **95.6% of the HOLD penalty** of this warm start. This is a conditional intervention ratio through the complete nonlinear model, not an additive decomposition or a universal estimate.

| Fixed-checkpoint intervention | TUNE | HOLD |
|---|---:|---:|
| Old AG integration | 0.662405587 | 0.618767230 |
| Forced dilution only | 0.662420711 | 0.618770262 |
| Content only, no forced dilution | 0.662499678 | 0.618841170 |
| Older AG relations disabled | 0.662515173 | 0.618844585 |
| New context route, neutral initialization | 0.662515173 | 0.618844585 |
| Neutral context, process activity disabled | 0.662507462 | 0.618852749 |

[30.03-second Actions diagnosis](https://github.com/pvd232/rico-rebuild/actions/runs/36759344009) · [complete diagnosis](../../../../../archive/reports/direct_mil_gap/regulatory_priors/ag_context_v1/route_diagnosis.json).

## The implemented correction

The AG encoders, occupancy gates, typed TF–region–gene relations and region computation remain in the model. For gene states, their message now supplies a coordinate-wise context multiplier, bounded to **0.9–1.1 per layer**, on the established graph computation. A zero-initialized trainable head gives the identity multiplier and has a nonzero gradient. A zero established state stays zero under this context operation. The separate directed process/activity route continues to supply new process-to-expression effects through the common decoder.

This changes how static assay evidence enters gene response states. It removes the automatic competition for response mass and the direct assay-value injection at this interface. It is not inference-time attenuation of the failed checkpoint. The architecture is trained jointly, with the same prediction objective and bounded signed activity calibration. The 10% context bound was fixed before this test; it is an engineering constraint, not an established biological scale.

The new route is explicit and opt-in via `configure_ag_route(..., 'context_modulation')`; historical legacy execution remains reproducible. [Implementation](https://github.com/pvd232/rico-rebuild/blob/781f835d0ff00246eb30cb9b7763d1f354176044/src/rico/domain/ag_context_route.py) · [reference/resident and gradient tests](https://github.com/pvd232/rico-rebuild/blob/781f835d0ff00246eb30cb9b7763d1f354176044/tests/test_ag_context_route.py).

Neutral initialization reproduces the disabled-old-AG model to a maximum prediction difference of 1.49e-8. All learned activity/decoder state remains unchanged. Twelve architecture/residency tests pass. The operator bound applies to each gene-layer context operation, not directly to the final whole-model prediction difference.

## Matched joint continuation

All four arms start from identical weights and compatible Adam state, with identical FIT order, hiding and noise. Each takes three updates of 32 identities. Backbone learning rate is 3e-5, AG context heads 1e-3, activity/decoder directions 1e-4, and signed gains 1e-2. All intended components train jointly; the unused old regulatory-share parameter is retired for the new gene interface. Teacher alignment stays at one. This conservative continuation rate is not a new from-scratch schedule.

| Three-update endpoint | TUNE | HOLD |
|---|---:|---:|
| Continued reference control, both added inputs disabled | 0.662531258 | 0.618863873 |
| New AG context, process activity disabled | 0.662533860 | 0.618865487 |
| New AG context + retained real activity | 0.662533157 | 0.618856263 |
| New AG context + shuffled activity targets | 0.662514397 | 0.618845476 |

[70.54-second Actions training](https://github.com/pvd232/rico-rebuild/actions/runs/36760155551) · [complete training, gradients and checkpoints](../../../../../archive/reports/direct_mil_gap/regulatory_priors/ag_context_v1/training.json).

The real model beats the shuffled continuation by **0.000018760 TUNE / 0.000010787 HOLD**, retaining the earlier assignment signal. It exceeds the historical HOLD reference by only 0.000003543, and is **0.000009223 below the matched activity-disabled arm**. The latter is the relevant unresolved mechanism deficit. Shared real-trained ancestry makes this a continuation null, not an independently initialized null or an independent replication.

At the real endpoint, disabling just the new AG context lowers TUNE by 0.000002610 and HOLD by 0.000001621. Disabling just activity improves HOLD by 0.000009229. These effects separate the two routes. They do not yet show that correctly assigned AG context outperforms a matched AG-context shuffle; that comparison has not been run.

Context heads receive gradients on the first update. Region encoders and occupancy gates receive gradients on subsequent updates. Maximum total gradient norm is 0.405; there is no clipping or nonfinite gradient. Backbone, activity and decoder parameters all change. The FIT activity-effect RMS is 0.000380, or about 0.560% of the fixed FIT response reference. The context effect is smaller, with HOLD prediction RMS 6.82e-6. The mechanism is active, not silently switched off. Peak allocated CUDA memory is 11.56 GB. All four saved checkpoints pass strict reload and score replay.

## Why shared-gain sampling needs attention

The next audit uses all **1,703 FIT identities** under the query-excluded deployed readout. It computes gradients only for the 13 shared signed gains, without changing any weights. The latest 96 training identities are separated from four groups covering the other 1,607. They were all eligible for earlier backbone training; these are FIT subgroups, not independent validation sets.

The gain-gradient cosine between the latest 96 and the rest of FIT is **−0.113**. Evaluated locally at the saved endpoint, the actual preceding gain displacement points downhill on the latest 96 and two of the four other groups, uphill on the remaining two. Its full-FIT gradient dot displacement is +7.46e-8, very slightly uphill. This is a local directional check at the endpoint, not a replay proving that the previous updates increased the full-FIT loss.

The strongest full-FIT clean-readout gain gradient asks to reduce proximal AG activity, while the recent updates increased its gain. This motivates a narrowly targeted test of population-averaged gain updates. It does not establish that sampling is the sole generalization problem; the audit's clean condition also differs from training noise and withholding. The follow-up therefore estimates the full-FIT gain gradient under the actual training conditions before testing an update.

[29.36-second Actions audit](https://github.com/pvd232/rico-rebuild/actions/runs/36760548001) · [all group scores and channel gradients](../../../../../archive/reports/direct_mil_gap/regulatory_priors/ag_context_v1/sampling.json).

## Population-gradient follow-up

The follow-up estimates the 13 shared gain gradients across all 1,703 FIT identities under the existing **training noise and donor withholding**, using the same deployed-readout gene objective. The other trainable parameters take the same joint minibatch update in every arm. The population-gradient arms use a fixed 0.01 L2 SGD displacement for these gains, preserving relative gradient magnitudes and avoiding inherited gain moments. The standard arm uses inherited minibatch Adam. Calibration, gain bounds, priors and loss weights stay fixed.

| One further joint update from the real three-update checkpoint | TUNE | HOLD |
|---|---:|---:|
| Activity disabled | 0.662550680 | 0.618870064 |
| Real activity, usual minibatch Adam gains | 0.662547690 | 0.618860414 |
| Real activity, population-gradient gains | 0.662550694 | 0.618861495 |
| Shuffled targets, population-gradient gains | 0.662535559 | 0.618852979 |

[55.81-second successful Actions comparison](https://github.com/pvd232/rico-rebuild/actions/runs/36761178261) · [complete measurements and saved checkpoints](../../../../../archive/reports/direct_mil_gap/regulatory_priors/ag_context_v1/full_fit_gains.json).

The population update improves real TUNE by **0.000003003** and HOLD by **0.000001081** over the usual update. Its real targets exceed shuffled targets by **0.000015135 TUNE / 0.000008516 HOLD**. It remains **0.000008569 below the matched activity-disabled arm on HOLD**, so the proposed mechanism is still not net-positive. The TUNE difference from the disabled control is negligible at 1.38e-8.

The proximal AG gain moves down by 0.00703 under the full-FIT signal; ordinary Adam moves it up slightly. Both clean and noisy full-FIT objectives ask to reduce that gain at the parent checkpoint. Activity influence remains measurable: FIT effect RMS is 0.000374, about 0.552% of the fixed response reference. This is not success through switching the branch off.

The comparison changes gradient aggregation, inherited gain moments and preconditioning together. It tests a specific optimizer correction package; the small gain cannot be attributed uniquely to sample averaging. There is one update per arm, no uncertainty estimate and shared ancestry. It does not establish long-term stability or a new preferred hyperparameter schedule. The first attempt stopped on stale Adam state during checkpoint serialization; the corrected run verifies exact combined optimizer coverage and strict checkpoint replay for every arm. Both attempts are recorded in the receipt.

## Receipts and remaining acceptance

[GitHub and checkpoint receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/ag_context_v1/github_receipt.json). The binaries are in the linked 30-day Actions artifacts; aggregate measurements are committed here. The corrected route and the small positive real-versus-shuffled signal are retained. A net activity benefit, stability over meaningful training, independent matched nulls and fresh end-to-end predictor training remain unproven.
