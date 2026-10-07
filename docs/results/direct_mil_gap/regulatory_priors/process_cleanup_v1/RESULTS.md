# Process evidence audit and architectural cleanup

The immediate cleanup is justified at the activity readout. The old thirteen terminal channels add almost no checkpoint benefit alongside the learned process programs. A matched six-update continuation with those channels disabled remains stable and retains the useful program signal. This reduces training time by 16.6% in the measured two-arm run.

There is no broad duplicate-edge problem to fix: 527,280 rows across 51 current relation tables have no repeated directed pair within a relation. All 42,786 typed intervention seeds are unique. Cross-relation overlaps are real and should be treated according to their roles and witnesses, rather than merged by gene pair alone.

[Source and component audit](https://github.com/pvd232/rico-rebuild/actions/runs/36783845845) · [Matched continuation](https://github.com/pvd232/rico-rebuild/actions/runs/36784230023) · [Source registry export](https://github.com/pvd232/rico-rebuild/actions/runs/36784431511) · [Raw audit](../../../../../archive/reports/direct_mil_gap/regulatory_priors/process_cleanup_v1/cleanup_audit.json) · [Raw continuation](../../../../../archive/reports/direct_mil_gap/regulatory_priors/process_cleanup_v1/continuation.json) · [Checkpoint and artifact receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/process_cleanup_v1/github_receipt.json)

## Changes implemented

Typed process-seed construction now has one implementation in MechanismActivity.process_seed, reused by the original and program routes. The terminal projection is exposed separately as outputs_from_states without changing its equations or checkpoint keys. This removes duplicated seed logic while retaining distinct original-intervention and membership-only state computations.

An optional stacked-batch execution was tested. It preserves outputs and all seven gradient-bearing activity/program parameter tensors in the probe, but is slower: 122.48 ms versus 118.88 ms for a 32-query activity forward/backward. It is therefore not selected; separate execution remains the default. These are branch timings, not full-step timings. Maximum value difference is 9.54e-7, maximum parameter-gradient difference 2.33e-10. The retained separate execution replays checkpoint scores within 3.25e-13. Thirteen tests pass.

The new source registry exports all current compiled edge rows using existing canonical HGNC identifiers and source-scoped region indices. No new alias/name mapping, edge weights, degree normalization or biological assets were introduced. The final registry records the exact input file for each component, its hash, and the count of local witness records where available.

No old architecture was silently substituted. The active core remains ResidentTypedRegulatoryCore; activity remains ProcessPrograms wrapping MechanismActivity; decoding remains ProgramSharedDecoder. The older JointGeneReadout class is not instantiated. The three nontrainable parameters are the fixed core eta and two regulatory-share parameters; their nontrainability alone is not evidence that all related computation is unused.

## Overlap audit

The inventory covers:

- 8,228 interaction-similarity edges from interaction_graph.pt.
- 64,924 directed TF/DepMap traversal edges from relations.pt.
- 44,852 occupancy/cis traversal edges from regulatory_features.npz.
- 409,276 activity and terminal edges from mechanism_graph.npz.

Within each semantic relation, duplicate pair counts are zero. No pair carries both positive and negative labels within the compiled curated terminal signs or the compiled OmniPath signaling signs. This checks the compiled assets, not every conflicting assertion in the original biological databases.

Important overlaps include:

- 12,027 TF–gene pairs in both proximal and distal AG terminal channels.
- 1,307 process pairs in both product-to-catalyst and product-to-input relations.
- 171 activating, 44 repressing and 216 unsigned curated pairs shared by the heterogeneous response graph and activity terminal map.
- One GO-CAM pair with both direct-positive and upstream-positive labels, which merits a witness-level redundancy check.
- Several AG/curated/eCLIP target overlaps. These sources represent different biological claims, including transcriptional regulation and RNA binding.

A shared pair does not identify a duplicate biological event: different regulatory elements, physical entities, cellular processes or traversal roles may explain it. The existing compiler uses dictionaries keyed by relation and directed pair, so it already merges repeated insertions within a relation. We have not changed its confidence aggregation or adjudicated source-level conflicts.

The final mechanism witness archive does not include local per-edge witnesses for 265,165 inherited compiled rows. Their upstream graph assets and source receipts are pinned; this is a provenance-indexing gap, not proof that evidence is missing. The registry makes the file lineage explicit. Publication-level witness consolidation remains upstream work. Family64 feature construction is also outside this edge-row registry.

## What each route contributes at the successful checkpoint

All changes below use saved weights. No retraining, gain selection or recalibration occurs. Direct-only means depth zero for the added membership-seeded program route; its existing learned U,V maps and FIT calibration remain unchanged. The original activity route retains depth twelve unless its terminal output is disabled.

| Intervention | Real TUNE | Real HOLD | Rewired TUNE | Rewired HOLD |
|---|---:|---:|---:|---:|
| Full saved program model | 0.663589919 | 0.620002092 | 0.661937150 | 0.618654704 |
| Learned program disabled | 0.662473487 | 0.619210056 | 0.662476779 | 0.619213920 |
| Old thirteen terminal channels disabled | 0.663595051 | 0.620004282 | 0.661940758 | 0.618655279 |
| Both activity readouts disabled | 0.662478924 | 0.619211620 | 0.662482193 | 0.619215485 |
| Added program uses direct memberships only | 0.663576454 | 0.619985881 | 0.661947687 | 0.618653909 |
| Direct program; old terminal channels disabled | 0.663581580 | 0.619988072 | 0.661951302 | 0.618654481 |
| AG context disabled | 0.663469636 | 0.619971391 | 0.661762186 | 0.618599146 |
| Compiled AG terminal channels disabled | 0.663591294 | 0.620002237 | 0.661938369 | 0.618654323 |
| Both AG routes disabled | 0.663471100 | 0.619971576 | 0.661763482 | 0.618598816 |

The direct-membership intervention retains about 98% of the real checkpoint's mean HOLD gain over program disabling. Its change from the full model is -0.000016211 HOLD, compared with -0.000792036 when the program is removed entirely. This locates most of the currently measured benefit in membership-to-program sharing. It does not establish that a separately trained direct-only model is equivalent, or that directed propagation can never help.

Removing the old terminals changes HOLD by +0.000002189, with paired conditional interval [-0.000010013, +0.000015889]. That is negligible here. The compiled AG terminals have an even smaller effect. Removing AG context changes HOLD by -0.000030701 and TUNE by -0.000120284; both conditional intervals span zero. We retain AG context while testing a better integration into the learned readout.

The correct-membership advantage survives old-terminal removal. The old targets therefore do not explain the real-versus-rewired gain, and there is no basis for discarding the new program route.

## Matched continuation of the readout simplification

Both arms start from the same verified successful program checkpoint, with inherited optimizer moments, identical FIT batches, hiding masks and RNG streams. Both receive six 128-query updates under the existing complete objective, teacher alignment one and full-FIT reconstruction every step. The intervention disables the old terminal output and its separate original-intervention propagation pass. Membership-seeded propagation, learned programs and AG context remain active.

| Arm | Initial TUNE | Initial HOLD | Final TUNE | Final HOLD |
|---|---:|---:|---:|---:|
| Continue full program model | 0.663589919 | 0.620002092 | 0.663828906 | 0.620040026 |
| Disable old terminal readout | 0.663595051 | 0.620004282 | 0.663662613 | 0.620223373 |

The disabled-minus-reference difference is -0.000166294 TUNE, with conditional paired 95% interval [-0.000549090, +0.000211610], and +0.000183347 HOLD, interval [+0.000039122, +0.000346986]. The mixed TUNE/HOLD movement does not justify claiming an across-the-board accuracy improvement. It supports carrying the simpler route configuration into the next matched training experiment.

Disabling the learned program after that continuation reduces HOLD to 0.619147715. The retained positive signal still depends on the learned program input. U, V and AG context weights all change during training. The disabled terminal output logits receive no gradients and remain unchanged, and the corresponding terminal gain gradients are exactly zero.

Both checkpoints reload and reproduce scores. There are no clipped steps or nonfinite stops; maximum gradient norms are approximately 0.2414.

## GPU execution and scope

The checkpoint audit takes 53.99 seconds. The two-arm continuation takes 58.91 seconds including setup, evaluation and checkpoint work, with 24.77 seconds inside the two training loops. The registry finalization takes 8.29 seconds and performs no model evaluation or training.

| Continuation arm | Six-step training time | Seconds per step | Peak allocated GPU memory |
|---|---:|---:|---:|
| Full program model | 13.507 s | 2.251 s | 11.181 GiB |
| Old terminal readout disabled | 11.262 s | 1.877 s | 10.983 GiB |

The old terminal slots, projection parameters and buffers remain in the checkpoint for compatibility. This run disables their runtime route; it does not physically remove every inactive parameter or decoder column. The remaining shared constraints still operate on that compatible decoder layout. Structural compaction is a distinct follow-up with its own parity or matched-training check.

No full predictor retraining or upstream rebuild was performed. All intervals are conditional identity-bootstrap intervals from one checkpoint/seed; HOLD remains development evidence.

## Decision and next architecture

Keep the successful learned programs and AG context. Carry the terminal-disabled configuration forward as an explicit simplification candidate, preserving the original checkpoint as the reference. The candidate configuration and checkpoint hash are in [the configuration receipt](../../../../../archive/configs/process_program_cleanup_candidate_20260930.json).

Retain the compiled TF, AG and RNA evidence as source assets. The tests show that their existing thirteen-channel readout contributes little alongside the new programs. They do not show that the underlying annotations lack useful information. A promising next integration is to condition the learned transcriptional program map with AG/TF context and RNA-processing programs with RNA evidence, using the same audited source registry.

The next matched from-input experiment should distinguish direct memberships from propagated states and resolve the program-capacity/grouping question. The current positive result primarily supports shared downstream program learning; it does not establish that all curated multi-step mechanisms are being used effectively.
