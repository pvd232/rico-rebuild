# AdaPert selector information-loss experiment

## Question and source boundary

At the already selected equation6_mean checkpoint, all 82 native validation queries produced one identical 26-node support and one identical context despite differing soft probabilities. Does information disappear predominantly when training noise is removed at inference, when probabilities become binary unweighted sums, or already in the learned representation? A score gain is not assumed.

The attached AdaPert v1 PDF, section 3.3 equations 11–13, specifies categorical Gumbel probabilities, thresholded support and unweighted sum pooling. It does not specify our hard-threshold gradient estimator or deterministic inference convention. The binary arm preserves the prior reconstructed forward. The weighted arm is a NAMED DIAGNOSTIC EXTENSION, not a recovered author method. Nothing in this experiment can establish faithful numerical reproduction by itself.

## A. Read-only replay before any new fit

Use parent run 36266994314, fixed equation6_mean/best.pt SHA256 cae528159da70bfe5101ab98821a82c1d6906cb4dddd55864fe80f2dd84aa1fe. Reproduce its selected native validation global-control gene PD (0.4069116739080669) to 1e-6. Inspect the completed GAT-control checkpoint as an additional read-only reference, without using its result to redesign the experiment.

On each frozen checkpoint measure deterministic binary pooling; binary Gumbel Monte Carlo prediction averaging (64 draws, two fixed RNG seeds, with nested 16-draw estimates); and deterministic support-weighted pooling. Common random numbers across perturbations are used for each Monte Carlo draw so independent noise cannot masquerade as semantic conditioning. Average DECODED expression predictions, not contexts. Report Monte Carlo repeat disagreement; do not treat common-noise draws as independent biological replicates. No threshold/temperature search. All replay performance comparisons are VALIDATION-ONLY, not promotion candidates; changing pooling after training is explicitly an out-of-training-distribution diagnostic.

Measure distinct supports and contexts, centered stable rank, score/probability variation, selected mass, fixed-control output differences, and a cyclic semantic-query permutation. These distinguish actual target information from differing counts, control/batch effects or independent noise. Do not infer meaningful biology merely from restored diversity.

## B. Matched 2 x 2 training comparison

| Arm | Training Gumbel noise | Pooling on selected nodes |
|---|---|---|
| hard_gumbel | yes | unweighted binary sum |
| hard_deterministic | no | unweighted binary sum |
| weighted_gumbel | yes | normalized relevance weights, total mass k |
| weighted_deterministic | no | normalized relevance weights, total mass k |

For the weighted extension, w_i = k * m_i * p_i / sum_j(m_j*p_j); k is the selected support size. Thus the forward support, absence of an empty-set fallback and total pooling mass match binary pooling for given scores/noise. The categorical straight-through derivative is retained for m; additional differentiation of within-support probabilities is part of the declared intervention. No parameters or semantic bypass are added. Noise and weighting effects are separately contrasted at each level of the other factor; an interaction is not reported as a single-factor effect.

All four fits start afresh with identical parameters (seed 1), literal equation-6 encoder, the same v1 cache, 111770 FIT cells, 82 validation targets, 272 native test targets and 5000 expression outputs. The baseline is freshly fit because RNG streams are now isolated: identical minibatch and dropout streams across arms, plus a separate selector stream. It is not falsely described as a bitwise replay of the older training run. Dataset split, semantics, DEG labels, normalization, scalar losses and architecture remain unchanged.

Batch64/drop-last; AdamW lr5e-4 WD1e-4; maximum100 epochs; validation early-stop patience20/minimum improvement1e-5; ReduceLROnPlateau factor.5/patience5/min_lr1e-6. No scientific wall-clock cutoff. Every arm selects checkpoints and scheduler decisions by deterministic native GLOBAL-CONTROL gene PD only. Batch-matched PD remains a secondary named column. Equal stopping rules do not imply equal realized epochs. Log cheap conditioning statistics per epoch; no full-gradient tracing campaign.

After all four complete, freeze their validation ranking. Only if the best nonbaseline gains >=0.003 validation PD AND has more than one distinct deterministic validation context, train a matched baseline/winner pair at seed2. Positive effects in both seeds with a two-seed mean >=0.003 count as a follow-up signal, not paper reproduction or production eligibility. This rule is fixed before any run; no HOLD value enters it.

Only after the final validation decision is persisted score native TEST for every completed training arm, both deterministic (primary) and a fixed 64-draw binary/weighted Monte Carlo sensitivity (secondary; never selected on test). Report all completed arms, even negative ones. The preprocessed cache physically contains all splits; training/diagnostic consumers are restricted to FIT or validation as declared. Test evaluation is not used to update any state or control continuation. All scores remain native, NOT RICO; the 0.620 RICO target is unchanged.

## Execution, review and recovery

User requested design, code review, queue and completion report. Self-review will inspect the exact in-scope model, replay, trainer, tests and workflow, with findings and repairs recorded separately. Do not claim a separate human or independent reviewer. Focused checks cover parent parity, mass/support/empty cases, noise isolation, common-noise negative controls, nonlinear Monte Carlo averaging, RNG/state resumption and selection boundaries.

Use GitHub Actions on mantra-rico-l4 with the SAME concurrency group and filesystem lock as run36266994314, cancel-in-progress=false. The current GAT training is neither cancelled nor changed. New files live outside the existing v1 workflow's push paths, avoiding an accidental second fidelity run. Check GPU idle after obtaining the lock. Failures are execution failures, not negative hypotheses.

last.pt is the authoritative epoch transaction and embeds the best model, its metrics, optimizer/scheduler state, minibatch/selector/Python/NumPy/Torch/CUDA RNGs and full history. Resume checks scientific config, input/cache hash and dependency code hashes. Derived history/best/result files are reconstructible. Source, configurations and result artifacts are preserved; existing parent checkpoints are never mutated. A workflow infrastructure interruption is resumed, not interpreted as convergence. No incumbent is promoted.
