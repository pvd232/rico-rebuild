# Connected-readout topology test, frozen before new outcomes

## Hypothesis and falsification

The pooled process readout discards useful downstream protein/activity structure. Giving a shared expression readout access to that structure should improve unseen-perturbation prediction, and real directed biological connections should outperform a constrained rewired graph with the same readout capacity. The competing explanation is extra FIT-supervised capacity or a different encoding of membership information. The primary contrasts at the fixed final endpoint are real minus baseline and real minus rewired. A real-versus-rewired advantage should be enriched in the prespecified graph-supported group below. Equal real/rewired gains weaken the topology explanation. Neither expanded arm improving fails to justify this extra complexity at the tested budget.

This is one seed and one constrained graph realization, a short continuation screen. Repeatedly inspected HOLD is development evidence. No untouched final-test claim, best-checkpoint selection, hyperparameter selection or graph-seed selection is permitted.

## Matched arms and intervention

Start all arms from the original program-real checkpoint, SHA256 `e459d8550b5bdd8cc486e0a07d3b236e56c74264a66820fce3847626be7c2b00`, run 36780362934. Do not start from the later three-update routing integration checkpoint.

1. Baseline: continue the existing shared-process-program model.
2. Real: append the bounded all-state optional-transmission contrast readout on the real graph.
3. Rewired: identical added architecture, independently FIT-initialized W, with only the added branch's optional edges rewired.

Old terminal/process paths, membership seeds, required-component minima, stress feasibility masks, canonical query/state/gene axes and AG context stay identical at initialization. All intended parameters then train jointly with the full inherited objective, teacher alignment 1 and preserved parent Adam history. The extra W has 38,178 by 128 entries; both expanded arms also add the same scorer and decoder column. Their new field adds a third <=25%-of-FIT-reference influence budget to the parent's two budgets. The baseline therefore controls whether expansion helps; real versus rewired controls capacity and initialization recipe.

## Constrained topology null

Use seed 904733 and 64 rounds of disjoint GPU source swaps. Strata preserve relation, raw-weight sign, source state kind and target state kind. Each accepted swap preserves directed per-relation in/out degrees, each target's edge/weight slots, known sign, relation counts and state identities. Reject new self-loops, existing directed pairs and duplicate simultaneous proposals. Required-component edges and all nonoptional arrays remain byte-identical. Verify compiled degree/type/membership scorer features are unchanged. Record movement, novel-pair fractions and immovable edges per relation; require at least 90% novel pairs in each of the three hypothesis-targeted relations: reaction-product-to-protein/activity, product-to-activator and product-to-inhibitor. This algorithm is a constrained null realization, not a claim of uniform sampling. Weighted source degrees, paths, reachability and activity geometry are allowed to change and will be measured.

## Fixed gates, initialization and amplitude matching

Use 1.5-entmax, inverse temperature **999.5**, width 16, shared scorer initialization seed 819271, and the existing optional relation whitelist. This temperature is fixed from the completed FIT-only repair; no normalization comparison is part of this experiment. In each topology, freeze its per-pool reference as the mean maximum raw score on the same 128 FIT monitor (seed 142161). The calibration recipe is identical; topology-dependent reference values are reported. Null offset is -.5; no transmission renormalization after the null.

Use depth **12** in both branches throughout, and the original parent depth in old paths. Verify 12 versus 16 on 32 fixed FIT identities before and after training: contrast relative error <=1e-4, prediction RMS error <=1e-5 reference units, full-objective and router-gradient relative error <=1e-3. A failure stops the fixed protocol for diagnosis; no held-out result chooses depth.

Each arm builds its own FIT state-contrast matrix. Scale by its median nonzero FIT row norm; initialize W via ridge to direct FIT responses projected onto existing V, lambda .01 times 1,703. Unsupported W rows receive their supported state-kind mean, or zero if none. Normalize W spectral norm to 1. Fix median nonzero FIT field RMS; bound every resulting field at RMS 1. These are supervised initializations, not evidence of generalization.

To match actual initial amplitude, measure each arm's maximum added-field prediction influence at gain 1 on the common monitor. Fix the common target to min(.05, .999 times the smaller maximum), requiring at least .01. Binary-search each gain to this same target. Preserve old outputs at zero added gain and old optimizer moments. Audit all-FIT coverage, active-source sparsity, null mass, state contrast, state geometry, weighted pruned mass, and actual prediction influence. Semantic/numerical validity and finite nonzero gene-loss gradients in W/router/U/V/AG/backbone are hard gates. Differences in sparsity/coverage/geometry between valid topologies are reported, not individually tuned away.

## Training and endpoints

Exactly **six joint updates**, batch 128, same 768 FIT rows/order, hiding and CUDA RNG seeds 123507/130918/343451. Learning rates .001 for programs/router; .0003 times inherited multiplier otherwise. Accumulate weighted gain gradients and perform one averaged gain update at .015 after the six steps. Preserve parent moments, zero-pad new decoder moments, initialize only new parameter moments. Clip global norm at 5 and report clipping. Use existing constraints and contracted decoder.

All training and post-training FIT gates finish before any new TUNE/HOLD evaluation. Evaluate initialized and final checkpoints, and new-field-disabled interventions for each expanded checkpoint. Report all means and per-identity paired differences, training changes and final influence. Replay final saved checkpoints independently. No arm is selected by these scores.

## Targeted subgroup analysis

Before outcomes, compute membership-seed potential directed reachability at <=12 edges on the original real graph for all canonical identities, respecting stress masks. Primary graph-supported group: a path crosses `product_state_to_activity_unknown` (reaction product to protein/activity state). This is graph support, not a claim that a path is numerically active or biologically sufficient. Required-component edges here represent potential reachability only. Record separately whether any optional path reaches a nonprocess gene/activity state and whether any membership seed exists.

Report real-baseline, rewired-baseline and real-rewired paired differences in each split, in the primary supported/unsupported groups, and their supported-minus-unsupported enrichment. Use 10,000 identity bootstrap resamples, seed 780331, conditional 95% intervals. These intervals omit training-seed/rewire variability and identity dependence; they are descriptive uncertainty for this screen. Initialized scores distinguish supervised-readout effects from six-update changes.

## Execution and publication

Use the L4 Actions runner, concurrency group `direct-mil-crossfit-rico-l4`, no cancellation, CUDA-resident active numerical data and packed operations, TF32 off, one CPU thread. Every diagnostic/training invocation has a 90-second shell timeout. Split stages and reuse verified successes on incidental failure. Publish methods, equations, all scores, bounded biological interpretation and pinned protocol/source/run/artifact/checkpoint/input receipts.

## Pre-outcome amendment: control movement gate

Initial source 542ff93df91929a180c2679e8f667ae5fa6ec8fa required 50% novel pairs over all optional relations. Runs 36813437930 and 36813650416 stopped before any training or new TUNE/HOLD evaluation at that gate. Diagnostics at source 780a4be1490dede36eb5683f2fe24f4fd98127e0 show 33,800/81,808 novel optional pairs (41.32%), but 3,098/3,113 reaction-product-to-protein, 1,418/1,433 activator and 651/654 inhibitor pairs are novel (each >98.9%). Most unchanged pairs are in the large positive OmniPath relation. The gate is amended to require >=90% novelty separately for those three target relations. No graph seed, rounds, topology or prediction setting changes. Reuse the same saved graph and verify its source-array hash and invariants. Publish overall and per-relation movement, including retained topology in the null. The paired comparison tests disruption of the specified pathways; it does not remove all biological routing information.
