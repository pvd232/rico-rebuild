# Response-aware cell sampling: canonical results

Keeping the cells farthest from their perturbation mean gives mean HOLD **0.618466101**, a **+0.000058424** change from uniform rotating sampling. Diversity-stratified sampling gives **0.618424762**, a **+0.000017085** change. Both improve two of three matched student seeds and regress on one. These are small positive averages with mixed seed effects; there is no established substantial or consistent gain.

Teacher seed 123460; student seeds 123460/123461/123462. Means average independent model scores, never predictions. The all-cell teacher reference is **0.618398052** under identical all-cell statistics and readout. HOLD has been used for development. Production pointers are unchanged.

## Scores

| Policy | Mean TUNE | Mean HOLD | HOLD difference from uniform |
|---|---:|---:|---:|
| Uniform rotating 192 | 0.660303582 | 0.618407677 | +0.000000000 |
| 192 farthest from perturbation mean | 0.660400519 | 0.618466101 | +0.000058424 |
| Magnitude/direction-stratified 192 | 0.660266712 | 0.618424762 | +0.000017085 |

| Student seed | Uniform HOLD | Farthest HOLD | Diverse HOLD |
|---|---:|---:|---:|
| 123460 | 0.616869937 | 0.617001453 | 0.616992726 |
| 123461 | 0.619732317 | 0.619910038 | 0.619616854 |
| 123462 | 0.618620776 | 0.618486811 | 0.618664706 |

No readout or sampling hyperparameters were tuned after seeing results. The initial positive single-seed screen was followed only by two additional student seeds using the same saved teachers. Thus teacher-initialization uncertainty remains untested. The >=0.619 mean aspiration is not reached.

## What the samplers actually changed

Only 340 of 1703 FIT perturbations have more than 192 cells. The following geometry summaries average those perturbations at training epochs 1, 13 and 25. Full-population target coefficients and all-cell final teacher keys remain fixed.

| Diagnostic | Uniform | Farthest | Diverse |
|---|---:|---:|---:|
| Selected/full response magnitude | 1.000099 | 1.075374 | 0.986712 |
| Selected/full response dispersion | 0.998799 | 1.143618 | 0.985354 |
| 1 - mean pairwise direction cosine | 0.921985 | 0.922176 | 0.932597 |
| Selected-mean shift / population cell scatter SD | 0.034594 | 0.061763 | 0.054466 |
| Selected mean / full mean cosine | 0.971402 | 0.963806 | 0.959250 |
| Fraction of affected cells seen in training | 1.000000 | 0.647112 | 1.000000 |

Farthest selection raises response magnitude by 7.5% and dispersion by 14.4%, with essentially unchanged angular diversity. It uses only 64.7% of cells in the affected perturbations throughout teacher training; the other cells still contribute to the full-cell detached key bank and final keys. Diversity stratification increases angular coverage without increasing magnitude, and reaches every FIT cell by epoch 15. Both targeted samplers shift the selected mean more than uniform sampling. These measurements describe the frozen response64 frame; they do not prove that extra variation is biological.

The literal farthest rule is distance from the perturbation’s own mean, not distance from matched control. Geometry uses all-FIT per-axis cell SD. The alternative crosses four magnitude rank quartiles with four spherical direction clusters and rotates balanced allocations within nonempty strata. This fixed 4×4 scheme is an exploratory sampler, not a validated optimal discretization. See [protocol](RESPONSE_SAMPLING_PROTOCOL.md).

## Teacher and gradient diagnostics

| FIT teacher diagnostic | Uniform | Farthest | Diverse |
|---|---:|---:|---:|
| All-cell direct-head gene PD | 0.547701 | 0.545073 | 0.548170 |
| All-cell retrieval gene PD | 0.469151 | 0.467541 | 0.469845 |
| Disjoint-half retrieval gene PD | 0.454781 | 0.453267 | 0.455322 |
| Disjoint-half key cosine | 0.747888 | 0.745857 | 0.746139 |

Farthest sampling slightly worsens teacher reconstruction and retrieval despite the tiny downstream mean gain. Diversity sampling improves teacher retrieval and cross-half retrieval slightly, but very little reaches student HOLD. Neither outcome establishes a causal explanation. Disjoint subsets share control anchoring, so they are not independent biological replicates.

Teacher gradients stayed finite. Maximum pre-clip norms were 0.68934 / 0.67269 / 0.71216 (uniform/farthest/diverse), below threshold 5. Dense-versus-accumulated gradient relative error was 1.95e-7. Loss-specific gradient norms, parameter norms, relative norms, updates and learned-metric geometry are archived for all runs.

## Error profiles

Mean HOLD differences from uniform by truth response magnitude (68 perturbations per quartile):

| Quartile | Farthest | Diverse |
|---|---:|---:|
| response_Q1 | -0.000075543 | +0.000193738 |
| response_Q2 | +0.000733791 | -0.000167320 |
| response_Q3 | -0.000179335 | +0.000320198 |
| response_Q4 | -0.000245217 | -0.000278275 |

Farthest sampling’s mean gain is concentrated in Q2; the other three quartiles regress slightly. Among HGNC groups with at least 10 HOLD perturbations, farthest sampling helps spliceosomal P complex (+0.001020, n=10), C complex (+0.000765, n=11), and RNA-binding-motif genes (+0.000516, n=12). These small, overlapping exploratory groups do not establish a mechanism. Full profiles and per-perturbation predictions are archived.

## Reproducibility

All nine student predictions and teacher key banks replay exactly in fresh processes. All three uniform-control predictions have exactly the same SHA256 as the prior verified uniform runs. Both new teacher runs preserved all-cell normalization/reliability, full-cell targets and final keys, the historical treated/current 5-MAD-control population, 1703/82/272 split, full176 biology/full240 FiLM, graph/GenePT, C304 scorer, 25/16 epochs and readout temperature ×0.975 / gain 2 / shift ridge 100.

Initial code: `a470e7178c8f4b5a3b245de170989b35c5d5688d`. Confirmation workflow: `654effa553ae9114f81429a7ec5056d173d7175c`.

| Run | Purpose | Verified Viper revision |
|---|---|---|
| [36628150383](https://github.com/pvd232/rico-rebuild/actions/runs/36628150383) | Seed 123460, train new teachers | `5b38f01a97b9266cdba38794f40a061d8964077bdfc3cb3ccdac0fc945279200` |
| [36628492055](https://github.com/pvd232/rico-rebuild/actions/runs/36628492055) | Seeds 123461/123462, reuse teachers | `0448380dde1bb2e9e967a209404e540f63ddaf241b19734619554943135e6dca` |

[Machine-readable summary](../../../../archive/reports/direct_mil_gap/cell_augmentation/response_sampling_summary.json) includes checkpoint/prediction hashes, scores, gradients, sampling diagnostics and error groups. `tools/direct_mil_response_sampling_report.py` regenerates it from the two receipt directories and the prior control run 36626449586. All artifact files were SHA256 verified in Viper: bucket `mantra-mlfg-prod-uscentral1-8e7a`, prefix `viper`, owner `pvd232`, workspace `rico_rebuild`.
