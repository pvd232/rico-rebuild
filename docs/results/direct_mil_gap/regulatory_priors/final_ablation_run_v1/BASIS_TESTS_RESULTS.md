# Rank64 basis experiments — completed 2026-10-01

Both authorized comparisons completed at eight FIT passes. The fixed-response-span experiment used all three matched seeds and reused the completed free-map fits. The learned shared-basis screen used one matched seed and failed its predefined TUNE gate; no K32/K128 sweep or additional confirmation seeds were launched.

## What was already learned?

The existing rank64 activity route learns a process-to-program map and a free 5000×64 program-to-gene map V. Its donor response pathway uses a separate 5000×210 basis B. B was fitted on FIT upstream and then frozen during joint predictor training. The common nonlinear decoder also has hidden width 64; that is a third, separate dimension.

| Model | Donor response basis | Activity gene map | Jointly learned expression loadings |
| --- | --- | --- | --- |
| Existing A3 | Frozen B, 210 dimensions | Free V, 5000×64 | V |
| S64 composition | Same frozen B | V = Q C, C is 210×64 | C |
| Shared K64 frozen | FIT-initialized D, 64 dimensions | D A, A is 64×64 | A |
| Shared K64 learned | Same initialization, trainable D | D A | D and A |

Q is an orthonormal basis for span(B), so V = Q C is the same span constraint as V = B A, using better-conditioned coordinates. The response and activity encoders still infer different coefficients. The shared nonlinear decoder can produce expression outside these intermediate linear spans.

## 1. Compose the activity map from the fixed response basis

| Model — three-seed mean | TUNE PD | HOLD PD |
| --- | ---: | ---: |
| Free rank64 V — reused A3 | 0.662576 | 0.620807 |
| V constrained to span(B) — S64 | 0.662356 | 0.620691 |
| Paired S64 minus A3 | **−0.000220** | **−0.000116** |

The shared map was slightly worse on TUNE in all three seeds. The seed-averaged HOLD difference has a pointwise paired identity-bootstrap 95% interval of [−0.000758, +0.000458]; the across-seed SD of paired HOLD differences is 0.000148. This is close observed performance, not a formal equivalence result.

The gene-loading parameter count falls from 320,000 to 13,440: 306,560 fewer trainable parameters, or 95.8% of this map. The experiment supports expression-space sharing as a plausible simplification. It does not establish an accuracy gain, or that outside-span expression directions can never help. Fixed basis storage and dense composition remain, so parameter reduction is not a runtime or checkpoint-size claim.

The original objective, optimizer, streams, common zero-update predictor and eight-pass budget were preserved. [Per-seed results and receipts](RANK64_FIXED_SPAN_RESULTS.md).

## 2. Learn the shared response basis during joint training

Seed 123460, eight passes, identical initial state and batch/hiding streams:

| Model | FIT PD at pass 8 | TUNE PD | HOLD PD |
| --- | ---: | ---: | ---: |
| Shared K64 frozen | 0.438831 | 0.657364 | 0.616422 |
| Shared K64 learned | 0.460155 | 0.632700 | 0.595712 |
| Learned minus frozen | **+0.021323** | **−0.024665** | **−0.020709** |

The learned arm scored below the matched frozen arm on TUNE at every pass. Its basis received gradients, changed by Frobenius norm 5.194, and moved outside its initial span by norm 3.701. Orthonormality error remained below 4.8e-7; saved TUNE predictions replayed exactly for both arms. This was a functioning basis-learning experiment.

Better FIT correlation alongside worse TUNE and HOLD is consistent with poorer generalization. These observations do not distinguish overfitting from a suboptimal basis learning rate, coordinate changes during optimization, or insufficient regularization. They do reject this particular training recipe as a promising replacement under the fixed budget. The one-seed HOLD paired identity-bootstrap 95% interval is [−0.025328, −0.016321]; this measures identity uncertainty, not seed uncertainty.

The decision to stop was sealed before new HOLD scoring. The required TUNE improvement was at least +0.001 over frozen K64 while staying within 0.001 of the same-seed A3 TUNE score. Neither condition passed.

This pair uses fixed gene-space loss targets so that moving the basis cannot move the training target. Those objective changes are identical within the pair. Same-seed A3 scored 0.661507 TUNE and 0.620062 HOLD, but comparison against A3 combines basis, rank and objective changes. It cannot isolate a pure compression penalty. Upstream teacher, graph, identity and control assets remain pinned; this was not the final raw-input end-to-end rebuild.

## Decision and execution cost

Keep the fitted 210-dimensional response basis for the final candidate. The three-seed V = B A composition is a credible simplification with a small measured TUNE cost; retain the free-V result as its reference. Do not promote the jointly learned shared K64 recipe or expand its rank sweep on these results.

Five new fits completed: three S64 fits plus the frozen/learned K64 pair. All three existing A3 fits were reused. There were 560 retained training updates plus five discarded integration updates. Each experiment loaded GPU inputs once. Combined worker runtime was **17m26s**, including **14m13s** in training timers; orchestration, checks, evaluation and saving account for the remainder. Implementation and report preparation are outside that worker runtime.

The original four-file scientific hash is unchanged: `0cf66c99e5da66d881ca81b6fd1da5e70afef05254458b1ebb0c9ed4dacc5646`. New basis/objective code is isolated and separately hashed. Four focused tests passed, followed by integration and actual-run checks. HOLD is an already examined development benchmark, not an untouched publication test.

- [Fixed-span execution](https://github.com/pvd232/rico-rebuild/actions/runs/36903780771), source `98ebb3126cf9709a38012af0e10f31f2ab0854d4`.
- [Learned-basis execution](https://github.com/pvd232/rico-rebuild/actions/runs/36905249501), source `804c58bf56c063852b27c1c6aa269e58304f4d29`.
- [Fixed-span numeric receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/final_ablation_run_v1/rank64_fixed_span_results.json).
- [Learned-basis numeric receipt and all eight training checkpoints' scores](../../../../../archive/reports/direct_mil_gap/regulatory_priors/final_ablation_run_v1/learned_shared_k64_results.json).
- [Prespecified comparison protocol](BASIS_TESTS_PROTOCOL.md).

The workflow artifacts contain sealed predictions, per-identity scores, training records and logs; their IDs, hashes and expiry dates are recorded in the numeric receipts. Runner checkpoints remain at the recorded output paths. The broader sixteen-pass study and raw-input rebuild were not launched in this bounded comparison.
