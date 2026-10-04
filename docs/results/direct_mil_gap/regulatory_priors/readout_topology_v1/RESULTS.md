# Result: no demonstrated topology benefit at the fixed endpoint

The expanded readout is operational, meaningfully sparse and influential, but **the real topology did not improve final HOLD over the continued baseline or the independently fitted rewired control**. A small TUNE advantage did not carry through to HOLD. The predefined reaction-product-supported subgroup also failed to show the predicted real-topology advantage. Keep the existing baseline as the reference; this screen does not justify scaling up this routing/readout expansion.

This conclusion applies to the frozen six-update continuation, one training seed and one constrained rewire. It does not establish that biological topology is generally irrelevant. HOLD has been repeatedly inspected during development.

## Fixed endpoints

All arms start from the original shared-process-program parent, with its optimizer history, full joint objective, teacher alignment 1 and AG active. The two expanded arms have identical capacity, independently FIT-trained W, the same sparse gate rule and temperature, and matched initial added-field influence. Each arm receives six updates on the same identities and hiding masks. Higher PD is better.

| Arm | Initial TUNE | Final TUNE | Initial HOLD | Final HOLD |
|---|---:|---:|---:|---:|
| Existing readout baseline | 0.663589919449 | 0.663947635828 | 0.620002092137 | 0.620082071743 |
| Expanded readout, real topology | 0.663906177604 | 0.664282878842 | 0.620332941644 | 0.620002864078 |
| Expanded readout, constrained rewiring | 0.663644322633 | 0.663918229194 | 0.620389506175 | 0.620088843341 |

| Final paired contrast | TUNE delta PD | Conditional 95% interval | HOLD delta PD | Conditional 95% interval |
|---|---:|---|---:|---|
| Real minus baseline | +0.000335243 | [-0.000392647, +0.001254085] | -0.000079208 | [-0.000427969, +0.000267353] |
| Rewired minus baseline | -0.000029407 | [-0.000654040, +0.000661324] | +0.000006772 | [-0.000385818, +0.000399028] |
| Real minus rewired | +0.000364650 | [+0.000002466, +0.000869668] | -0.000085979 | [-0.000391023, +0.000187325] |

The TUNE real-minus-rewired interval narrowly excludes zero in this conditional identity bootstrap. Its direction does not reproduce on HOLD. This is insufficient evidence of a reliable topology advantage. The intervals do not cover seed/graph variability or dependence among perturbation identities.

## What happened to the initial improvement?

Both expanded readouts initially improve HOLD: real by +0.000330850 and rewired by +0.000387414 relative to the same parent. Real is already slightly below rewired at initialization. Thus the initial mean benefit is compatible with the added FIT-supervised readout and shared membership information; it does not require the targeted real edge assignments in this control comparison.

During the six joint updates, HOLD changes by +0.000079980 for baseline, -0.000330078 for real and -0.000300663 for rewired. Meanwhile FIT-monitor PD rises from 0.432422 to 0.436088 for real and from 0.432762 to 0.436194 for rewired. The mean pattern is improved FIT fit with erosion of the small held-out initialization benefit. The conditional intervals for these within-arm HOLD changes include zero. Because W, V, router, backbone and AG all train jointly, this experiment cannot assign that erosion to the router alone.

The final field-off intervention agrees with the small endpoint effect. Removing the real added field changes HOLD from 0.620002864 to 0.620070765; its direct contribution is -0.000067901 at those fixed trained parameters. Removing the rewired field changes HOLD from 0.620088843 to 0.620069459; its contribution is +0.000019384. Field-off is a sensitivity intervention, not a separately trained baseline.

## The targeted prediction was not observed on HOLD

Before any new outcomes, graph reachability defined 63/82 TUNE and 184/272 HOLD identities as reaction-product-supported. The definition uses a potential membership-seed path of at most 12 directed edges crossing the reaction-product-to-protein/activity relation. It makes no claim of feasible biological activation.

| Final real-minus-rewired contrast | TUNE delta PD | HOLD delta PD |
|---|---:|---:|
| Product-supported identities | +0.000455175 | -0.000125332 |
| Unsupported identities | +0.000064485 | -0.000003697 |
| Supported minus unsupported enrichment | +0.000390690 | -0.000121635 |

HOLD supported-group interval: [-0.000571158, +0.000285122]. HOLD enrichment interval: [-0.000567455, +0.000286066]. TUNE enrichment also spans zero: [-0.000085488, +0.001052068]. The hypothesized concentration of a real-topology advantage is therefore not demonstrated. This conclusion rests on the predefined groups, not on selecting successful identities afterward.

## What the null actually changed

The original movement gate required 50% novel optional pairs overall. Two pre-outcome attempts stopped there, before training or new held-out scoring. Diagnostics showed that the large positive OmniPath relation dominated the unchanged count, while the hypothesis-targeted connections were already almost entirely disrupted. The recorded amendment requires at least 90% novelty separately in each of the three targeted relations. It reuses the exact same graph; no new seed or outcome-guided graph selection occurred.

| Relation | Novel pairs / edges | Novel fraction |
|---|---:|---:|
| Reaction product to protein/activity | 3,098 / 3,113 | 99.52% |
| Product to activator | 1,418 / 1,433 | 98.95% |
| Product to inhibitor | 651 / 654 | 99.54% |
| Positive OmniPath | 15,043 / 62,832 | 23.94% |
| All optional relations | 33,800 / 81,808 | 41.32% |

Directed per-relation in/out degrees, signs, endpoint kinds, destination weight slots, memberships and scorer node features are preserved. Required components, stress masks and original prediction paths remain intact. The null retains substantial original biology and does not test removal of every biological assignment.

The additional FIT-only geometry diagnostic clarifies why a large coordinate change need not create a very different prediction problem. Among the 953 FIT identities active in both arms, the mean cosine between state contrasts at the same coordinates is only 0.0211. Yet centered identity-kernel alignment is **0.96935** over all FIT identities and 0.96905 in the active intersection. The normalized kernel difference is 0.2476, so the representations are not identical. Ridge effective degrees of freedom are 56.41 for real and 60.00 for rewired. These results are consistent with largely similar membership-derived identity information being expressed through different state coordinates, which an independently trained flexible W can partly accommodate. They do not prove that added capacity is the sole cause.

Geometry is not perfectly matched: initial nonzero FIT contrast coverage is 969 versus 956, centered participation rank is 8.779 versus 9.881, and supported state coordinates are 11,430 versus 13,309. The primary comparison controls architecture and initialization recipe; it does not isolate topology while holding its induced geometry fixed.

## The negative result is not a silent-branch failure

The common initial monitor influence is 4.548944% of the fixed FIT reference; achieved amplitudes agree within 1.2e-8 reference units. Each arm adds 4,886,784 W parameters, 3,558 scorer parameters and the same 65-parameter decoder expansion. All original parameter histories are preserved, with no missing or duplicate optimizer parameters.

| Final FIT diagnostic | Real | Rewired |
|---|---:|---:|
| Active-source candidate gates exactly pruned | 47.07% | 51.38% |
| Potential absolute message mass pruned | 4.69% | 2.17% |
| Sparse / dense-reference contrast coverage | 949 / 980 | 960 / 980 |
| Retention of dense-reference identity set | 96.84% | 97.96% |
| Added-field prediction RMS, all FIT | 4.392% | 4.342% |
| Mean null probability | 0.2911 | 0.0980 |
| Maximum combined contraction bound | 0.415656 | 0.415640 |

On HOLD the final added-field influence is 5.200% for real and 5.056% for rewired, with per-query maxima below 7.665%, safely within the declared 25% bound. Gene-loss gradients reach W, router, U/V, AG and backbone before and after training, and every intended module updates. All-null transmission gives exactly zero added contrast. Maximum simplex error is 2.27e-6. Depth 12 agrees with 16 to zero measured prediction difference on the fixed FIT check; all gradient-error gates pass. Thus access, sparse support and integration are working, even though the final predictive advantage is absent.

## Execution and verification

The successful main run is [36813840265](https://github.com/pvd232/rico-rebuild/actions/runs/36813840265), source [310b0701d5b3b1a9552ebe44de7303d6867950aa](https://github.com/pvd232/rico-rebuild/commit/310b0701d5b3b1a9552ebe44de7303d6867950aa). The separate FIT geometry run is [36814344360](https://github.com/pvd232/rico-rebuild/actions/runs/36814344360), source [575268d1730401827a70f1504800b6c12497496e](https://github.com/pvd232/rico-rebuild/commit/575268d1730401827a70f1504800b6c12497496e).

Twenty-nine targeted tests pass. All executable stages have a 90-second shell timeout; the longest main stage took 55 seconds by Actions timestamps, including imports and setup. The six-update measured training sections take 13.87 seconds for baseline, 20.21 seconds for real and 20.24 seconds for rewired. Peak training allocation rises from 11.07 to 12.30 GiB; the largest numerical audit peaks at 12.31 GiB. TF32 stays off and one CPU thread is used. No clipping occurs, and all three exact identity/hiding stream hashes match.

All final checkpoints independently replay with maximum per-identity PD error below 1.99e-9. The main artifact contains initialized/final checkpoints, each arm's FIT contrasts, the constrained graph and group masks, per-identity scores, stage reports and logs. Artifact/checkpoint/input hashes and the pre-outcome amendment history are in [github_receipt.json](../../../../../archive/reports/direct_mil_gap/regulatory_priors/readout_topology_v1/github_receipt.json).

See [PROTOCOL.md](PROTOCOL.md), [METHODS.md](METHODS.md), [ALL_SCORES.md](ALL_SCORES.md), and the raw JSON records for complete evidence. The raw main-run `outcome_splits` field records which truth tensors were loaded; in `compare.json` it says FIT because that stage loads only FIT truth while analyzing the already saved TUNE/HOLD score arrays. The receipt records this metadata qualification; the analysis scope is TUNE/HOLD.

The supported decision is to retain the baseline reference and stop treating further routing training as the current accuracy opportunity. Any follow-up on this branch should first explain why joint training erodes the shared initialization benefit and whether the added representation contains predictive information beyond the existing membership structure. This screen does not authorize an accuracy claim for the real directed topology.
