# RICO resident sprint: matched pass-eight results

Completed 1 October 2026 at 08:51:34 UTC, 17 minutes 13 seconds after the user's twenty-minute cap began. All thirteen variants reached eight full FIT passes. Training is stopped and the follow-through automation is paused. The scientific selection endpoint remains pass sixteen; this is an intermediate report and selects no winner. HOLD outcomes stayed closed.

## Execution correction

The original run preserved 80 completed training passes before cancellation. Its training step used 3665 seconds, of which 1778.19 seconds were recorded in completed training-pass timers. The resident continuation added 24 passes in 637 seconds, including 552.91 seconds in training-pass timers. Time outside those timers decreased from 51.5% to 13.2%. This includes input/model setup, validation and checkpoint IO; it is not a GPU kernel-utilization measurement or a pure estimate of waste.

The shared input environment loaded once. All twelve resumed configurations reproduced their saved FIT/TUNE score summaries with maximum absolute error zero. A0 had already reached pass eight and was retained. All eight epochs have identical batch/hiding stream hashes across the thirteen configurations. Original objective, optimizer, initialization, source-hash checks and scientific update code are unchanged. Both the user deadline and numerical-stage watchdog were tested for worker termination and cleanup.

Run: https://github.com/pvd232/rico-rebuild/actions/runs/36837811462

Execution source: 095a4823c88312c6158bbb3cff35423e26789a76.
Scientific source hash: 0cf66c99e5da66d881ca81b6fd1da5e70afef05254458b1ebb0c9ed4dacc5646.
Driver hash: ed9cd24f50678bab6705c426d41fc9489f87694c833787825b1a21db39f7b0f9.
Artifact: 11150313583, SHA256 a5f860f430a07fce166b3f9e7e96879abd1fc85189a071cb23dc2d61d95039d8.

## Intermediate TUNE results

Seed 123460; 82 perturbation identities; eight full FIT passes and 112 ordinary optimizer updates per configuration. The reported score is identity-mean Pearson Delta. Upstream fitted inputs are the pinned ablation inputs; the final raw-input rebuild remains pending.

| ID | Configuration | TUNE PD | Difference from A1 |
| --- | --- | ---: | ---: |
| A0 | Matched response-context control | 0.661331 | +0.000353 |
| A1 | Correct direct programs, rank 128 | 0.660977 | +0.000000 |
| A2 | Rewired direct programs, rank 128 | 0.658554 | -0.002423 |
| A3 | Correct direct programs, rank 64 | 0.661507 | +0.000530 |
| A4 | Correct direct programs, rank 256 | 0.660450 | -0.000527 |
| A5 | Program map restricted to response span | 0.660900 | -0.000077 |
| A6 | Correct propagated programs, depth 12 | 0.661193 | +0.000216 |
| A7 | Rewired propagated programs, depth 12 | 0.658507 | -0.002470 |
| A8 | Eight program fields | 0.661592 | +0.000615 |
| A9 | Hierarchical process readout | 0.660370 | -0.000607 |
| A10 | Gene conditioner with zero regulatory features | 0.661024 | +0.000047 |
| A11 | Gene conditioner with correct AG/TF features | 0.661022 | +0.000045 |
| A12 | Gene conditioner with shuffled AG/TF features | 0.661003 | +0.000026 |

Correct direct assignments exceed rewired direct assignments by +0.002423 at this intermediate endpoint. The rank-128 direct reference is -0.000353 relative to the matched response-context control. Thus assignment specificity is evident in this seed, while a benefit from adding the reference process route has not been established. The highest observed score belongs to the eight-field variant, with a small difference from A1; no challenger selection is made before the fixed endpoint.

AG/TF-conditioned loadings change little relative to the identical-capacity zero-feature control at this checkpoint. Propagation, basis sharing, rank and grouping comparisons are recorded below without extending or revising the planned search.

## Predetermined contrasts

These are descriptive pointwise 95% paired identity-bootstrap intervals: 5,000 draws, seed 20261001, without multiplicity correction. They describe this intermediate seed and do not replace the planned confirmation run.

| Contrast | Mean difference | 95% paired interval |
| --- | ---: | --- |
| process_value | -0.000353 | [-0.004001, +0.002431] |
| membership_specificity | +0.002423 | [+0.000985, +0.003849] |
| rank64 | +0.000530 | [-0.000011, +0.001151] |
| rank256 | -0.000527 | [-0.001082, -0.000007] |
| shared_expression_span | -0.000077 | [-0.001068, +0.001060] |
| propagation | +0.000216 | [-0.000339, +0.001051] |
| propagation_specificity_increment | +0.000263 | [-0.000415, +0.001121] |
| eight_fields | +0.000615 | [-0.000643, +0.002139] |
| hierarchical_readout | -0.000607 | [-0.001534, +0.000133] |
| conditioner_capacity | +0.000047 | [-0.000110, +0.000207] |
| regulatory_evidence | -0.000001 | [-0.000085, +0.000083] |
| regulatory_assignments | +0.000020 | [-0.000067, +0.000106] |

The complete numeric receipt is sprint_summary.json, including every checkpoint hash and replay record. The artifact contains per-identity arrays and training histories. The next scientific work, if resumed under a new budget, is completion through pass sixteen, the fixed confirmation rule, and then the raw-input rebuild and final three-seed study. Reuse the resident execution path for subsequent preparation and training; do not restore per-stage input loading.
