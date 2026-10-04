# Full-basis dependency sweep: final ten-model comparison

**Decision:** retain the fixed 210-dimensional response basis with the composed rank64 activity map for the primary architecture. The composition preserves observed validation performance while reducing learned activity gene-map parameters from 320,000 to 13,440. The learned full-basis recipes show small, uncertain endpoint gains and deteriorate with continued joint training. Keep 128/32 as the economical challenger if further confirmation is needed; this screen does not justify a larger search.

**What the results say:**

- **Sharing is supported.** Shared210/64 and free210/64 score 0.618911 and 0.618908 on HOLD. Their paired difference is effectively zero. At matched pass16, TUNE is 0.659182 versus 0.659171, although the free map fits FIT better (0.458671 versus 0.447922). The extra free gene-map parameters buy training fit without an observed validation gain here.
- **Full rank32 loses useful predictive information in this rebuilt pipeline.** Its best endpoints trail shared210 by about 0.014 HOLD correlation, with both paired intervals entirely negative. Full rank64 also trails by about 0.0032–0.0033; its selected checkpoints come from the frozen-basis warmup.
- **Full rank128 and256 are competitive, with uncertain gains.** TUNE selects 256/64 (0.660781); 128/32 is nearly tied (0.660639). Their HOLD gains over shared210 are +0.001724 and +0.001749, with paired95% intervals [-0.000638, +0.004156] and [-0.000424, +0.004004]. The slightly higher HOLD mean for 128/32 is descriptive, not a new checkpoint-selection rule.
- **Larger activity maps did not help.** Smaller activity ranks have slightly higher HOLD means in every pair. At full 256, activity64 exceeds activity128 by 0.000497, paired95% [0.000209,0.000774]. This is an exploratory, one-seed comparison without multiplicity correction.
- **Sustained training is the problem to resolve before promoting a learned basis.** Rank128/256 peak at pass5, immediately after the four-pass frozen warmup. By pass16, their TUNE scores decline while full-FIT scores improve. This does not isolate basis updates as the sole cause: predictor updates, feature refits and teacher adaptation also continue. It establishes deterioration under this alternating recipe.

The earlier successful “rank64” model was **fixed full210 with activity64**, not a full response basis of rank64. Also, a smaller response dimension does not necessarily mean fewer learned weights: a trainable 5000×128 basis alone adds 640,000 parameters.

![Per-pass TUNE learning curves](../../../../../archive/reports/direct_mil_gap/regulatory_priors/full_basis_dependency_sweep/learning_curves.png)

All basis-dependent inputs were rebuilt from full-gene FIT residuals. Model selection and stopping used TUNE only; HOLD was opened after all ten prediction files were sealed. One seed: 123460.

The requested fixed210/shared64 reference uses V=Q C=B A, with B=Q R and A=R^-1 C. B and the per-donor residual coefficients stay fixed; query retrieval weights and the activity coefficients C learn. The free-map reference retains its independently learned V.

| Model | Trained / selected pass | TUNE | HOLD | HOLD delta vs shared210 | Paired 95% interval | Stop |
|---|---:|---:|---:|---:|---|---|
| fixed210/free64 | 32 / 6 | 0.659519 | 0.618908 | -0.000004 | [-0.000653, +0.000737] | complete |
| learned32/shared16 | 16 / 7 | 0.646768 | 0.604953 | -0.013959 | [-0.017486, -0.010325] | pruned |
| learned32/shared8 | 16 / 7 | 0.646537 | 0.605031 | -0.013880 | [-0.017449, -0.010209] | pruned |
| learned64/shared32 | 16 / 4 | 0.657149 | 0.615581 | -0.003330 | [-0.006081, -0.000524] | plateau |
| learned64/shared16 | 16 / 4 | 0.657374 | 0.615736 | -0.003175 | [-0.006067, -0.000341] | plateau |
| learned128/shared64 | 16 / 5 | 0.660606 | 0.620414 | +0.001502 | [-0.000702, +0.003722] | plateau |
| learned128/shared32 | 16 / 5 | 0.660639 | 0.620660 | +0.001749 | [-0.000424, +0.004004] | plateau |
| learned256/shared128 | 16 / 5 | 0.660373 | 0.620138 | +0.001227 | [-0.001192, +0.003720] | plateau |
| learned256/shared64 | 16 / 5 | 0.660781 | 0.620635 | +0.001724 | [-0.000638, +0.004156] | plateau |
| fixed210/shared64 | 32 / 6 | 0.659273 | 0.618911 | +0.000000 | [+0.000000, +0.000000] | complete |

## Matched training checkpoints

| Model | TUNE at pass8 | TUNE at pass16 |
|---|---:|---:|
| fixed210/free64 | 0.658145 | 0.659171 |
| learned32/shared16 | 0.645365 | 0.641376 |
| learned32/shared8 | 0.645046 | 0.641261 |
| learned64/shared32 | 0.653865 | 0.647359 |
| learned64/shared16 | 0.654353 | 0.647947 |
| learned128/shared64 | 0.659871 | 0.653171 |
| learned128/shared32 | 0.660056 | 0.653670 |
| learned256/shared128 | 0.657084 | 0.649114 |
| learned256/shared64 | 0.657622 | 0.649812 |
| fixed210/shared64 | 0.657883 | 0.659182 |

## Interpretation boundaries

This is alternating optimization: basis gradients update the predictor and donor coefficients within each pass; Family64, SVD frames, control predictors and teacher inputs are refit between passes. It is not differentiation through every upstream fitting operation.

Best checkpoints before basis learning: learned64/shared32, learned64/shared16. These support their compressed initialization, not an improvement caused by basis learning.

Original early-pruning comparisons used fixed210/free64. The exact composed fixed210/shared64 reference was added before HOLD access; retrospective checks confirm each stopped arm also satisfies the original plateau rule or the same deficit rule against this requested reference. The retrospective check does not alter selected checkpoints.

Confidence intervals bootstrap identities, not training seeds; they are not adjusted for multiple comparisons. HOLD is development evidence, not an untouched final test. This adaptive screen is not a uniform-budget final benchmark.

Rebuilt: both main and control Family64; control-distribution predictor; response64 cell projection, normalization, cell selection and reliability; teacher coefficient targets, anchors and keys; graph response seeds and fallback neighbors; donor coefficients. Preserved response-independent primitive evidence, process groups, control clusters and transport policy. Full details and hashes are in PROTOCOL.md, source_recipe.json and method receipts.

## Implementation and control checks

The fixed reference keeps the compatible old residual encoder E and donor values M=Y E. Its activity loadings are V=Q C=B A, where B=Q R and A=R^-1 C. Numerical composition error was 2.38e-7, and both activity coefficient matrices received nonzero gradients. The 210-dimensional response basis remained frozen.

For each replacement basis D, initialize from full-gene FIT residuals, retain orthonormal columns, and recompute donor values M=Y D within every training forward pass. Main Family64, the control branch's separate Family64, cell coordinates, reliability, teacher targets/anchors/keys, graph response observations and fallback neighbors are rebuilt for the current basis. Each scored checkpoint contains the refreshed dependency state. Every candidate records 13 distinct basis/main-Family/control-Family states: the initial frozen state plus 12 learned-basis refreshes.

The raw cell source has 239,844 FIT cells and 5000 genes. Residuals are constructed with matched-control subtraction before projection. The perturbation-mean replay error is 1.84e-6; a newly predicted control shift is added once at the final output. The old basis is retained only for the reference, a replay validation, and one common scalar loss-weight calibration. At ranks below 64, response-derived interfaces use genuine available directions and zero padding.

The two fixed 210 references have identical per-pass basis, main Family64, control Family64, teacher-key, minibatch and hiding-mask hashes. Thus the extra reference isolates the activity-map restriction under matched upstream inputs. The V=B A constraint applies to gene loadings: the activity route still supplies one gene-shaped field to the common nonlinear decoder, whose final outputs need not lie in the linear span of B.

The rank comparison changes the entire response-dependent pipeline, including input representation capacity; it is not a decoder-only rank ablation. The original nine-arm protocol was fixed before this sweep's outcomes. The composed 210 reference was added after TUNE inspection to correct the reference interpretation, before any HOLD scoring. Original pruning used the free-map reference. All stopped candidates also meet the same deficit rule against the composed reference or the reference-independent plateau rule. No checkpoint or budget was changed using HOLD.

## Training budget and execution

Both fixed 210 references ran 32 full-FIT passes. Each of eight candidates ran 16 full-FIT passes; two rank32 candidates were pruned and the remaining six met plateau stopping. Each pass contains 14 minibatches covering all 1703 FIT interventions. Select the best checkpoint by 82 TUNE interventions; score 272 HOLD interventions only after sealing all ten prediction files. Teacher initialization used 25 epochs per full rank, shared between its two activity-rank variants; teachers then adapted one epoch per predictor pass. Control predictors were refit whenever the basis changed.

Total: 192 predictor passes, avoiding 128 additional passes against the maximum 320-pass budget. Recorded predictor training totals 69.6 minutes, with another 11.3 minutes inside passes for dependency updates, teacher adaptation and evaluation. These timings exclude startup, initial upstream fits, checkpoint writes, source construction and implementation time. Raw full-gene cell-source construction took 4.0 minutes. One metadata serialization failure resumed from its already saved checkpoint; it repeated no predictor training.

## Reproducibility

- [Frozen protocol and reference addendum](PROTOCOL.md)
- [Full numeric results](../../../../../archive/reports/direct_mil_gap/regulatory_priors/full_basis_dependency_sweep/results.json), [training analysis](../../../../../archive/reports/direct_mil_gap/regulatory_priors/full_basis_dependency_sweep/analysis.json), and [per-intervention scores](../../../../../archive/reports/direct_mil_gap/regulatory_priors/full_basis_dependency_sweep/per_identity_scores.npz)
- [Source derivation receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/full_basis_dependency_sweep/source_recipe.json), [source replay checks](../../../../../archive/reports/direct_mil_gap/regulatory_priors/full_basis_dependency_sweep/sources_complete.json), [input integration](../../../../../archive/reports/direct_mil_gap/regulatory_priors/full_basis_dependency_sweep/dependency_integration.json), and [training integration](../../../../../archive/reports/direct_mil_gap/regulatory_priors/full_basis_dependency_sweep/training_integration.json)
- [Original method receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/full_basis_dependency_sweep/method_receipt.json) and [composed-reference method receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/full_basis_dependency_sweep/shared210_reference/method_receipt.json)
- [Rank sweep workflow](https://github.com/pvd232/rico-rebuild/actions/runs/36919946266), [reference and final scoring workflow](https://github.com/pvd232/rico-rebuild/actions/runs/36926309766)
- [Sweep trainer](../../../../tools/run_full_basis_sweep.py), [dependency rederivation](../../../../tools/full_basis_dependencies.py), [composed reference](../../../../tools/run_rebuilt_shared210_reference.py), and [figure generator](../../../../../tools/plot_full_basis_sweep.py)

Each arm's training and seal JSON files accompany this report. Checkpoints remain under `/home/machina/rico-controlstate-stopping-experiment/full_basis_dependency_sweep/20261001-v1`, with the exact composed reference in `shared210_reference/B210_S64`. Seals record checkpoint and prediction hashes. Published numbers are one-seed development evidence, not an untouched final evaluation or an equivalence proof.
