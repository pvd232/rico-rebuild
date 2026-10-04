# GPU execution repair and process-information test

The training implementation is now materially faster on L4, and a separate six-second test finds transferable signal in process membership. This does not establish a new heterogeneous-model HOLD improvement. The historical target remains **0.618853**; no new full accuracy run was launched.

## What was slow, and what changed

The original full-objective step took about 3.43 seconds: roughly 0.51 seconds forward and 2.82 seconds backward. The main problem was repeated-index gradient accumulation, especially expanding just 12 relation-attention vectors over millions of graph edges. The implementation used deterministic generic indexing backward, which was expensive for this extremely uneven reduction. Logging synchronization was a much smaller cost.

The retained execution changes are:

- Use PyTorch's embedding operation for relation-attention expansion. It preserves the attention parameters and mathematical operation while using a specialized gradient reduction.
- Contract response coefficients with the decoder projection before expanding across genes. This avoids the large batch × gene × factor intermediate without compressing inputs or changing the common decoder.
- Compile intervention seed lookups once; gather and scatter a batch together. Pack the 13 typed terminal maps into one sparse operation, retaining known/unknown source-gain semantics.
- Share deterministic AG evidence encodings between masked-query prediction and complete FIT reconstruction within the same objective. Clear that autograd cache before the next update.
- Accumulate loss, gradient and training-stream diagnostics on CUDA and transfer summaries at the epoch boundary.
- Retain models and optimizer moments between epochs. The full-run workflow now uses one process instead of 16 separate jobs.
- Reuse retrieval coefficients only when evaluating activity-enabled versus activity-disabled readouts of the same unchanged model. AG-disabled interventions still recompute the graph.

The established heterogeneous relations, AG region/occupancy/cis encoders, mechanism graph, loss terms, teacher-alignment weight, precision, deterministic-algorithm setting, sampling and full FIT reconstruction are retained. Topology compilation and file loading happen once before training; logging and checkpoint serialization still use the host. Small convergence checks in the constrained projections remain. This is GPU-resident numerical training, not a claim of zero host activity.

A larger fixed graph chunk was tested and rejected: in that tested configuration it increased step time from 3.41 to 4.05 seconds and increased memory. It is not used by the retained runner. The 12 dependent activity-propagation steps remain sequential; vectorization applies across queries, edges and relation outputs within each step.

## Measured verification

Same L4, model initialization, input batch, masks, RNG stream and complete objective. The reference source is pinned at `0b7ab61f659ab61f595121511338d3f071b5bc0d`.

| Measurement | Reference | Retained optimized path |
|---|---:|---:|
| Median full-objective step | 3.40697 s | 1.78093 s |
| Peak allocated GPU memory | 11.82 GiB | 10.93 GiB |
| Speed ratio | 1× | 1.913× |

These are warmed representative minibatch timings, not a timed 16-epoch run. Preparation is shared outside the paired timing loop. There were three measured steps after the first update; the last step includes additional parity checks, making its timing conservative. The separate runner check includes preparation and diagnostics.

All 176 gradient-bearing parameters were checked at initialization and after matched updates. At the final checked step, the maximum absolute gradient difference was **3.35e-8**, the maximum reported loss-component difference was **0**, and the maximum parameter difference after the update was **4.49e-6**. The result is numerical equivalence within the declared tolerances, not bitwise identity. The 21 existing graph/decoder tests passed.

The production runner then completed an execution check in **46.70 seconds**, including initialization, two 128-query rounds for each of three arms, full FIT reconstruction each step, evaluation and checkpoint I/O. All three models were reused in GPU memory on the second round; strict checkpoint score replay passed. Real-arm training steps including preparation and diagnostics took **1.98 and 1.87 seconds**. Peak allocation with all three resident models was **11.05 GiB**. This check is explicitly not an accuracy experiment.

The raw integration receipt retains an inherited sentence about an epoch-16 selection policy; that sentence does not apply to this flagged two-round execution check. The saved `integration_check=true`, examples/updates and final interpretation identify its actual scope. The runner's future metadata has been corrected.

An intermediate benchmark failed because its harness compared optimized step 0 against reference step 3 after overwriting the reference snapshot. The corrected harness stores snapshots by step and passed both comparisons; the failed run was not used for the throughput claim.

## Does the process information transfer?

The agreed small information test completed in **5.93 seconds**, with **0.70 GiB** peak CUDA allocation. It predicts the 5,000 measured expression responses directly with linear ridge regression. It does not fit residuals and uses no cached model predictions, teacher keys, Family64, response basis or control-state shifts.

Three folds hold out perturbation identities **inside FIT**. Each fold selects ridge regularization using a separate validation subset of its training identities. Feature centering/scaling and the response mean are fitted inside each training fold. TUNE and HOLD response files are not opened. All 5,000 response genes are retained; there is no learned response compression.

The direct representation preserves separate membership roles, using binary membership rather than treating annotation weights as known effect sizes. Two independent bipartite rewires preserve each perturbation's degree, each process's support, relation role and zero-coverage pattern exactly. Depending on role, about 81–98% of assignments change. This is a meaningful input null for a learned expression map; a mere output-column permutation would be undoable by that map.

| Input to the same ridge predictor | Identity-held-out FIT PD |
|---|---:|
| Training-fold mean response | 0.235859 |
| Direct process memberships | 0.314314 |
| Rewired memberships, seed 1 / seed 2 | 0.241166 / 0.240469 |
| Current untrained 12-step propagated states | 0.312285 |
| Existing raw annotation blocks | 0.311364 |
| Annotation blocks plus real process memberships | 0.319173 |
| Annotation blocks plus rewired memberships, seed 1 / seed 2 | 0.298962 / 0.298920 |

Correct process membership exceeds the two rewired controls by **0.07315 / 0.07384 PD**. Adding it to the annotation comparator improves PD by **0.00781**; the paired identity-bootstrap interval is **[0.00662, 0.00904]** conditional on these fixed fold fits. Direct membership covers **1,405/1,703 FIT** identities, versus the earlier model's stricter requirement to reach an annotated terminal output.

The annotation comparator contains raw HGNC family groups, domains, Reactome memberships, localization and sequence. It is **not the complete successful heterogeneous predictor**, so this result does not prove incremental value over that predictor or recover its HOLD score. The bootstrap also excludes training-seed and fold-selection uncertainty.

Direct memberships exceed propagated states by only **0.00203 PD** in this test, and propagated states have lower MSE. Thus the evidence does not support claiming that the untrained propagation representation generally destroys the available signal. This compares the state representations, not the restricted terminal-output mapping and not trained end-to-end dynamics.

## Architectural implication

There is useful shared process information to learn from FIT, including for interventions that lack a complete annotated process-to-expression path. The next targeted change should allow process activity to learn shared expression programs for those unknown effects, jointly with the successful heterogeneous predictor and retained AG route. Known downstream links can constrain supported effects without making every unannotated effect identically zero.

This test strengthens that hypothesis; it does not prove the restricted terminal map is the sole failure. Shared optimization and the actual deployed readout still need to be tested. It argues against discarding the priors or replacing the whole backbone, and against spending another full run on amplitude-only patches. Any native-model comparison must still beat its continued baseline and a coverage-matched input rewire.

## GitHub receipts

- [Original L4 profile](https://github.com/pvd232/rico-rebuild/actions/runs/36773298531), [raw profile](../../../../../archive/reports/direct_mil_gap/regulatory_priors/gpu_information_v2/baseline_profile.json).
- [Initial 9% execution improvement](https://github.com/pvd232/rico-rebuild/actions/runs/36773683574), [measurement](../../../../../archive/reports/direct_mil_gap/regulatory_priors/gpu_information_v2/initial_optimization.json).
- [Rejected larger-chunk experiment](https://github.com/pvd232/rico-rebuild/actions/runs/36774131969), [measurement](../../../../../archive/reports/direct_mil_gap/regulatory_priors/gpu_information_v2/rejected_coalescing.json).
- [Final throughput and numerical parity](https://github.com/pvd232/rico-rebuild/actions/runs/36774723181), [measurement](../../../../../archive/reports/direct_mil_gap/regulatory_priors/gpu_information_v2/throughput_parity.json).
- [Resident multi-epoch integration check](https://github.com/pvd232/rico-rebuild/actions/runs/36774890331), [raw receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/gpu_information_v2/resident_integration.json).
- [FIT-only process-information test](https://github.com/pvd232/rico-rebuild/actions/runs/36774592112), [results and input hashes](../../../../../archive/reports/direct_mil_gap/regulatory_priors/gpu_information_v2/process_information.json).
- [Previous full model results and scope](../fresh_unified_v1/RESULTS.md).

The full accuracy workflow was skipped by its explicit launch guard. Only capped profiles, execution checks and the FIT-only information probe ran in this investigation.
