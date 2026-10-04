# Propagation settles early; downstream transmission remains weak

The tested implementation does not show a useful early signal being erased by later propagation. It reaches an almost unchanged state after a few updates. The initial perturbation remains dominant, and the additional downstream activity is small from the outset. Pooling and row normalization show no predictive-loss signal under the fitted readout used here; row normalization improves validation performance substantially.

This changes the rationale for a sparsity experiment. Sparse routing could help select relevant transmissions and avoid dilution by irrelevant predecessors. The present measurements do not support sparsity as a remedy for observed late-step washout.

[Successful GitHub Actions run](https://github.com/pvd232/rico-rebuild/actions/runs/36790464326) · [Methodology and derivations](METHODS.md) · [Every score](ALL_SCORES.md) · [State/readout measurements](../../../../../archive/reports/direct_mil_gap/regulatory_priors/process_depth_trace_v1/trace.json) · [Full-predictor interventions](../../../../../archive/reports/direct_mil_gap/regulatory_priors/process_depth_trace_v1/checkpoint_depth.json) · [Execution and checkpoint receipts](../../../../../archive/reports/direct_mil_gap/regulatory_priors/process_depth_trace_v1/github_receipt.json)

![Propagation depth, activity magnitude, feature geometry and validation readouts](../../../../../archive/reports/direct_mil_gap/regulatory_priors/process_depth_trace_v1/depth_diagnosis.svg)

Panels A/B summarize all 2,057 perturbation identities. Panel C uses FIT identities. Panel D uses a fixed internal FIT validation split and zero-update activity parameters. The shaded band in A marks float32-scale changes. Participation rank in C measures the concentration of variation in the centered feature kernel.

## Concise methodology

We observed steps 0, 1, 2, 4, 8 and 12 of the existing update in one rollout per query batch. Its initial disruption is reintroduced at every step. We traced three parameter snapshots: zero updates, [one complete FIT pass](../fresh_process_depth_v1/RESULTS.md), and the [earlier trained shared-program checkpoint](../shared_process_programs_v1/RESULTS.md) with HOLD 0.620002. That earlier checkpoint combines a trained backbone with the short program continuation documented in its original receipt; it is not a completed from-input training run for the entire current architecture. The graph contains 38,178 activity states, including 14,284 named process states pooled into 2,981 groups; we traced all 2,057 perturbation identities.

For the information test, only zero-update activity parameters were used. At each depth, the same linear kernel-ridge readout was fitted on 1,362 FIT identities and evaluated on 341 held-out FIT identities. We compared named process states, group means, and normalized group means. The regularization coefficient was fixed at .01; training-only kernel scaling and response centering were identical procedures across representations. The readout predicted all 5,000 genes without response compression. The fixed procedure was also refitted on all FIT to report TUNE/HOLD. These isolated readout scores are distinct from full-model performance.

For full-model interventions, both saved checkpoints retained their backbone, AG context, fitted programs, scales and decoder. Only the added program route's depth changed. The one-pass checkpoint kept its old terminals disabled; the earlier checkpoint kept its old terminal route active at its original depth. Depth-twelve score replay passed before comparison. No neural training or sparsity penalty was introduced.

## 1. Later updates are largely redundant

The infinity-norm contraction bound calculated from the actual coefficients is 0.2978 at initialization, 0.2978 after one FIT pass, and 0.3122 in the earlier trained checkpoint. A perturbation to the current state can therefore shrink rapidly through repeated fixed-parameter updates. This is a bound on state iteration, not on differences between different intervention seeds or on expression error.

The largest absolute state update falls from about 0.033 at step one to 0.0017 at step two, about 0.000054–0.000060 at step three, and approximately 1e-7 by step five. Later changes are at the scale of float32 reduction differences. The pooled normalized feature rank rises rather than collapses: 62.35 to 68.27 in the zero-update snapshot. Mean pairwise cosine decreases from 0.01868 to 0.01728. These aggregate measurements give no evidence of global oversmoothing.

The full-predictor interventions agree:

| Added program depth | One-pass TUNE | One-pass HOLD | Earlier trained TUNE | Earlier trained HOLD |
|---|---:|---:|---:|---:|
| 0 | 0.638151243 | 0.590267146 | 0.663576455 | 0.619985881 |
| 1 | 0.638183856 | 0.590325577 | 0.663589778 | 0.620001934 |
| 2 | 0.638184348 | 0.590326115 | 0.663589924 | 0.620002091 |
| 4 | 0.638184349 | 0.590326118 | 0.663589919 | 0.620002093 |
| 8 | 0.638184349 | 0.590326118 | 0.663589919 | 0.620002092 |
| 12 | 0.638184349 | 0.590326118 | 0.663589919 | 0.620002092 |

Four steps reproduce the depth-twelve mean scores to below 1e-9 at these checkpoints. This supports four steps as a computational simplification candidate. Truncated-depth training gradients and its end-to-end speed have not been compared here; future changed propagation coefficients or routing require a new depth check.

## 2. The added downstream signal is small from the first update

At initialization, the first update changes the state vector by 2.407% of the seed-state norm. Twelve updates change it by 2.438%. Activity on states that were initially unseeded has only 1.890% of the seed norm at depth twelve. The other two parameter snapshots show almost the same pattern: total changes of 2.430% and 2.449%.

Many additional query–state pairs become nonzero, but their combined magnitude remains small. This illustrates why structural reachability alone overstated useful information flow in earlier work.

The normalization audit identifies a plausible contributor. At depth zero, the mean ratio of active-source to full incoming denominators is 0.640 over reachable query–destination pairs; at depth twelve it is 0.562. Inactive predecessors therefore reduce coefficients relative to an active-source normalization. These are unweighted averages over those pairs, with source activity threshold 1e-8. They do not establish that changing the denominator improves predictions, nor isolate normalization from the bounded relation and propagation gains.

Broad cancellation and saturation are weak explanations in this measurement. Ordinary messages retain about 99.0% of their absolute mass after signed aggregation, and no state exceeds the 0.95 saturation threshold. Those aggregate results cannot exclude a localized problem in particular processes.

## 3. Pooling and normalization are currently useful simplifications

Group averaging retains approximately 93.4% of process-state projection energy and 99.4% of signed mass. More importantly, the equally fitted validation readouts show no detectable loss from pooling:

| Representation | Depth | Internal FIT validation PD | TUNE PD | HOLD PD |
|---|---:|---:|---:|---:|
| Named process states | 0 | 0.293446 | 0.547979 | 0.506753 |
| Group means | 0 | 0.294302 | 0.550592 | 0.508778 |
| Normalized group means | 0 | 0.306773 | 0.577799 | 0.543075 |
| Named process states | 12 | 0.293440 | 0.548721 | 0.506607 |
| Group means | 12 | 0.294295 | 0.550994 | 0.508635 |
| Normalized group means | 12 | 0.307108 | 0.577987 | 0.543893 |

At depth twelve, pooling changes internal validation PD by +0.000856, with paired conditional interval [-0.000134, +0.001681]. Row normalization then adds +0.012812, interval [+0.008185, +0.018200]. Thus the proposed concern about normalization discarding useful magnitude is not supported by this estimator and split.

Within the normalized representation, depth twelve versus zero adds +0.000335 validation PD, interval [-0.000099, +0.001014]. The curve is flat after approximately two to four steps. The mean-response-only baseline scores 0.224893 on internal validation, confirming that the process features carry response information even before activity-parameter training.

These findings are conditional on one fixed linear estimator, one validation split and the existing groups. They do not establish that every discarded state distinction is irrelevant, or resolve the separate 128-program rank and AG feature-compression questions. TUNE/HOLD were reported without selecting depth or regularization; HOLD remains development evidence.

## Interpretation and next steps

The measured architecture behaves as a strongly seed-preserving, rapidly convergent activity model. Short-range propagation contributes some information; deeper iterations mostly repeat an already settled computation. The direct-program result is therefore not evidence that a large downstream signal was generated and subsequently destroyed by twelve steps.

The immediate low-risk candidate is four propagation steps, with a gradient and timing check before adopting it for training. Keep the successful group pooling and per-query normalization as the reference. The main accuracy comparison remains full matched training of the real process input, its coverage-matched control and the heterogeneous baseline.

For a subsequent propagation experiment, test selective routing together with its normalization. Compare the current dense set of supported incoming edges against learned gates on uncertain routes, with the denominator reflecting the retained routes and an explicit zero-message option. Preserve known signs, required-component semantics, joint optimization and a common bounded contribution scale. A scale-matched dense control is necessary to distinguish useful edge selection from simply strengthening messages.

Gates computed once from the intervention/evidence context and held fixed during each rollout would preserve the form of the contraction argument. Gates depending on the evolving state require a new stability analysis because their derivatives also contribute to the update. No gate design is validated by this diagnostic; the evidence supports testing selective transmission rather than adding a generic penalty on activity magnitude.

## Execution and receipts

The state/readout diagnostic took 9.70 seconds, and the saved full-predictor diagnostic took 32.01 seconds including environment preparation. Peak allocated CUDA memory was 1.73 GiB and 4.08 GiB respectively. Fifteen tests passed, including observer value/gradient parity and intermediate-depth checks. Existing predictor scores replayed within the required tolerance.

The first attempt stopped on an unnecessarily exact GPU pooling comparison: maximum absolute discrepancy 1.16e-10. The successful run uses rtol2e-6/atol1e-9 and reports observed discrepancies, whose maximum across the three snapshots is 1.49e-8. The state update itself was unchanged. Both attempts are recorded in the receipt. The committed observer is optional and has no effect when unused.
