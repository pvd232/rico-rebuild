# Fresh process programs: direct memberships versus propagated activities

Correct process assignments provide a clear early-learning advantage over degree-preserving rewiring when the predictor and program weights are rebuilt from inputs. Most of that advantage is already available from the grouped memberships. Twelve recurrent propagation updates add a small amount to the score and increase training time; their additional advantage over the rewired control remains uncertain.

This experiment completes one full FIT pass for every arm. The previously trained model remains the reference for mature accuracy. The scores below describe early training from a fresh predictor, with previously constructed upstream FIT inputs held fixed.

[Initial training run](https://github.com/pvd232/rico-rebuild/actions/runs/36786631837) · [Successful control completion](https://github.com/pvd232/rico-rebuild/actions/runs/36787208453) · [Coverage verification](https://github.com/pvd232/rico-rebuild/actions/runs/36787629096) · [Complete results](../../../../../archive/reports/direct_mil_gap/regulatory_priors/fresh_process_depth_v1/comparison.json) · [Checkpoint and artifact receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/fresh_process_depth_v1/github_receipt.json)

## Construction and pairing

The four arms share an exact zero-update predictor initialization, the same 2,981 process groups, rank-128 program maps, shared decoder width 64 and 2,040,729 total parameters. AG context is active and jointly trainable in every arm. The original thirteen-channel terminal route is disabled throughout.

Each program is initialized from its own activity representation and direct FIT responses using the same ridge rule and a freshly computed FIT-only response basis. This supervised initialization is part of the algorithm. There are no trained predictor weights or optimizer moments at initialization. Teacher keys, Family64/descriptors, response basis, donor values and control predictions are reused upstream FIT-derived inputs with their hashes recorded. Their construction is outside this run.

Each arm then trains jointly for fourteen batches covering all 1,703 FIT perturbations exactly once. The batches, hiding masks and CUDA RNG streams match. Teacher alignment remains one, and the complete FIT reconstruction loss is evaluated at every update. The gene loss uses the deployed shared decoder. U, V, AG context, backbone and decoder parameters all update; the propagated arms also update their activity dynamics.

Program initialization uses a five-percent FIT input-relative prediction scale. The existing spectral bounds and twenty-five-percent per-query program bound remain. Rank, initialization rule, scale and endpoint were fixed before the scores were observed.

The direct arm uses depth zero within the existing pooled process representation. Those groups themselves incorporate two rounds of typed graph refinement from FIT intervention signatures. The comparison therefore isolates the additional recurrent activity propagation. It does not remove all graph-derived knowledge from the direct arm.

## Results after one FIT pass

| Arm | Initial TUNE | Initial HOLD | Final TUNE | Final HOLD |
|---|---:|---:|---:|---:|
| Direct, correct memberships | 0.567060033 | 0.528129363 | 0.637707353 | 0.590132613 |
| Direct, rewired memberships | 0.556236829 | 0.517972632 | 0.630266461 | 0.582958506 |
| Propagated, correct memberships | 0.567141595 | 0.528261611 | 0.638184349 | 0.590326119 |
| Propagated, rewired memberships | 0.556236418 | 0.517977277 | 0.630385179 | 0.583044134 |

Direct correct memberships exceed their rewired control by **0.007440892 TUNE and 0.007174107 HOLD**. The conditional paired HOLD interval is [0.005684392, 0.008832982]. Propagated correct memberships exceed their control by **0.007799170 TUNE and 0.007281985 HOLD**, with HOLD interval [0.005759630, 0.008998084].

The biological assignment advantage already exists after FIT-supervised program initialization, before neural updates. Joint training preserves a substantial advantage. These measurements cannot attribute the whole gap to learning the propagation dynamics during those fourteen updates.

Propagation changes the real arm by +0.000476996 TUNE and +0.000193506 HOLD. It also changes the rewired arm by +0.000118718 TUNE and +0.000085628 HOLD. The increase in the real-versus-rewired gap is therefore only **+0.000358278 TUNE and +0.000107878 HOLD**. Its HOLD interval, [-0.000022739, +0.000274266], spans zero; the TUNE interval also spans zero. The raw real-arm increment overstates the extra biology-specific advantage attributable to the recurrent propagation at this endpoint.

All intervals resample identities conditional on this single run. They do not measure across-seed uncertainty. HOLD is development evidence, and no longer-training endpoint was selected here.

## The program remains active in the evaluated prediction

| Saved arm with program disabled | TUNE | HOLD |
|---|---:|---:|
| Direct, correct memberships | 0.629976277 | 0.583622542 |
| Direct, rewired memberships | 0.630168035 | 0.583327092 |
| Propagated, correct memberships | 0.629926430 | 0.583594853 |
| Propagated, rewired memberships | 0.630171803 | 0.583332018 |

Removing the direct real program lowers HOLD by 0.006510071. Removing the propagated real program lowers it by 0.006731266. Removing the rewired programs slightly improves their HOLD scores. The shared readout is therefore using a helpful real input and a mildly harmful rewired input at these saved weights.

Setting the propagated real checkpoint to depth zero changes TUNE/HOLD to 0.638151243/0.590267146, a HOLD reduction of 0.000058973. A checkpoint intervention and separate training answer different questions; both point to a small contribution from the twelve additional updates at this early endpoint.

All program U/V maps have nonzero prediction-loss gradients and parameter updates. The real propagated branch also has nonzero relation and propagation gradients. Its first-step prediction-loss propagation gradient norm is 7.46e-7; the propagation-logit parameter changes by 0.000216 over the pass. Direct depth-zero arms correctly have no propagation-parameter gradient or update. AG context weights update in every arm.

## Control coverage and capacity

The membership rewires preserve role- and split-specific query/process degrees and each query's seed weights. The same rewired seed tensor is used at both depths. A separate saved-model audit verifies **the exact same nonzero-activity identities after training** in all four arms:

- FIT: 1,405 of 1,703.
- TUNE: 77 of 82.
- HOLD: 243 of 272.

No real-versus-rewired identity has a coverage mismatch at this endpoint. Propagation reaches more process groups but adds no covered perturbation identities in this representation.

Signed role combination and pooling can cancel an activity. At initialization, real FIT activity is nonzero for 1,404 queries and rewired activity for 1,405; the difference disappears after training. The post-training audit explicitly checks effective activity, beyond raw membership degree.

Equal parameter count does not imply identical feature geometry. Initial FIT kernel effective ranks are 195.74 for direct real, 502.33 for direct rewired, 204.62 for propagated real and 505.90 for propagated rewired. Biological assignments induce more sharing and correlation. This is an intended consequence of changing the assignments, but the experiment does not separately identify exact mechanistic correctness versus the benefit of that structured sharing. Grouping and rank capacity remain distinct questions for further study.

## GPU execution and validation

| Arm | Fourteen-update training time | Seconds per update | Peak allocated CUDA memory |
|---|---:|---:|---:|
| Direct real | 21.117 s | 1.508 | 11.000 GiB |
| Direct rewired | 20.948 s | 1.496 | 11.000 GiB |
| Propagated real | 25.459 s | 1.819 | 11.000 GiB |
| Propagated rewired | 25.362 s | 1.812 | 11.000 GiB |

Direct programs reduce mean training time by **17.23%** relative to propagated programs in this run. Inputs, model parameters and activity buffers remain on CUDA during training. The existing resident episode compiler, evidence reuse and contracted shared decoder are retained. The recurrent-depth loop preserves its sequential dependency; edge and batch operations remain vectorized.

Fourteen activity/decoder tests pass. All arms have finite gradients, zero clipping, maximum norms below 0.556, and strict saved-checkpoint replay. The largest measured per-query program prediction change stays below the 0.25 reference bound. Parameter counts, shared initialization, FIT response basis, null assignments, manifests and training-stream hashes all pass pairing checks.

The first Actions run completes the direct pair in 75.96 seconds, then reaches the ninety-second cap during the propagated pair. Its propagated real checkpoint is complete. The completion run replays that saved arm and trains only the missing control from the same zero-update initialization, completing in 60.69 seconds. The interrupted unsaved attempt is not counted as additional training for the final control. Both run receipts are retained. The reusable workflow now stages the two propagated arms separately to keep each invocation within the cap.

## Decision

The result strengthens the case for **shared process-to-expression programs**. Their useful signal survives fresh predictor initialization, FIT-only program reconstruction and joint optimization. The extra recurrent propagation has a small early effect, with an uncertain additional real-versus-rewired advantage and a measurable runtime cost.

Use the direct program architecture as the simpler experimental reference while retaining the propagated variant and the AG/curated source assets. A full matched training comparison can determine whether the small propagation advantage grows. The previously trained 0.620-level model remains intact; these one-pass checkpoints are diagnostic candidates rather than replacement endpoints. The [configuration receipt](../../../../../archive/configs/fresh_process_depth_screen_20260930.json) records that scope.
