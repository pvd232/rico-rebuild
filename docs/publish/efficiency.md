# How many observations does RICO need?

[Paper plan](README.md) · [Components](components.md) · [Future plans: distribution-aware teachers](FUTURE_PLANS.md)

The two resources are the number of measured perturbations and the number of treated cells per perturbation. A third quantity, the number of cells used to estimate each evaluation response, controls measurement noise. Hold that third quantity fixed throughout.

## Separate three experiments

1. **Fixed representation.** Give a fresh Hopfield model fewer FIT perturbations with the upstream representation frozen. Restrict keys, values and the teacher to the same rows and renormalize. In MIL vary the teacher bag size or restrict the final donor bank at inference. These are inexpensive sensitivity measurements conditional on full-data pretraining.
2. **Training from scratch.** Subsample before learning any response-dependent representation. Refit all learned components below. This measures the actual cost of obtaining a predictor with fewer observations.
3. **Reuse across screens.** Freeze an encoder from a different line. Refit with the same reduced budgets on the destination line. Exclude shared held-out genes from source training for a novel-gene claim. Report source and destination budgets separately.

## Training curves

Use K562 Essential first and repeat the fixed protocol on RPE1, Jurkat and HepG2. Preserve the same TUNE and HOLD cells, donors' gene order and response axis within screen. Draw nested FIT sets by shuffling gene identities once for each of three subset seeds (1223, 1224, 1225). Cross with three optimizer seeds. Compare models within each draw. Stratify on annotation coverage and cell count, using no outcome estimates.

| Model | Vary | Hold fixed |
|---|---|---|
| MIL | Cap each FIT bag at 1, 8, 16, 32, 64, then all cells | All FIT genes and the same eligible control bank |
| MIL | 426, 852, 1,277, 1,703 FIT perturbations | Cap each bag at 32 cells, then repeat using all available cells |
| Hopfield | Same four FIT perturbation counts | Matched source of response means, with every available cell per retained perturbation |
| Both | 426 × 64, 852 × 32, 1,703 × 16 | Approximately 27,250 treated cells before shortfalls. Report realized counts and repeat at equal realized cost. |

Cell counts are caps. Sample without replacement, retaining smaller bags intact. Randomize within GEM, interleave in proportion to each perturbation's original lane counts and reuse prefixes. Never discard a gene only in one arm. Run a separate complete-case curve on genes with at least 64 cells to expose composition effects. Hold the QC-selected controls and the control-only program bank fixed and disclose their cost. Retain cell IDs and verify subset nesting.

**Prevent full-data leakage.** Rebuild treated-cell OT plans, residuals, population means, projection bases, response PCs, FIT-supported annotation transforms, ridge map, graph initialization and all measured node features. Recompute neighbors, donor keys, values, reliability, dictionary and supervision. Excluded perturbations may retain public annotation features only. Build the Hopfield teacher anew from the retained data. Never slice a full-data graph checkpoint for this claim. Keep the response panel fixed independently of held-out outcomes. Match optimizer updates and report exposure per example. Repeat critical contrasts at matched epochs.

**Empirical threshold.** For each model estimate the smallest tested budget whose paired score is within 0.005 Pearson of its own full-data score. Use a one-sided 95% lower bound on reduced minus full above −0.005 and require all larger budgets to pass. Prespecify this margin for the new screens. Also show the budget needed for graph Hopfield to match full ridge Hopfield. Use paired resampling by perturbation and subset draw, report seed dispersion, and correct simultaneous claims across budgets. A crossing between two tested points gives a bracket at this resolution. Do not infer a theoretical sample-complexity bound. Use TUNE to lock settings, then publish TUNE and HOLD, noting exploratory reuse of K562 HOLD.

## What can single cells teach a mean predictor?

The [MIL teacher](../../src/rico/domain/mil/teacher.py) maps projected cell residuals through a nonlinear encoder, conditions them on identity, applies self-attention and pools with learned weights. Its normalized pooled vector is a retrieval key. Its coefficient head receives an unnormalized vector. A model can exploit dispersion or cell mixtures to estimate a mean more reliably. A second possibility is that it learns a complicated approximation to averaging.

For each intervention train a new teacher and student, and separately replay the original teacher. Keep the full response supervision unchanged for mechanism tests. Recompute it only for the training-budget curves.

| Intervention | Information retained | What the contrast tests |
|---|---|---|
| Repeat the exact projected mean at the original bag length | Mean and bag size | Incremental value of variation during training |
| Shuffle cells independently within each projected coordinate and perturbation | Mean, variance and each marginal distribution | Dependence among coordinates, including coherent subpopulations |
| Rotate centered residuals across cells with an orthogonal map fixing the ones vector | Mean and full sample covariance | Information beyond second moments. Check synthetic support and repeat rotations. |
| Feed mean, variance and count to a matched-capacity teacher | Simple uncertainty statistics | Whether an explicit summary recovers the gain |
| Uniform pooling, then disable self-attention separately | Same cells and nonlinear cell encoder | Learned selection versus interactions among cells |
| Repeat shuffles within each GEM and compare B with W | Lane composition | Whether apparent cell structure follows capture effects |

Measure change at each step using teacher-key cosine, coefficient error, retrieval-weight divergence, effective donor count, prediction cosine and paired Pearson. Track the fraction of the difference lost at the final readout. For small and large bags, compare independent halves to estimate sampling noise. Test whether attention downweights low-depth cells, tracks GEM, or consistently enriches the same state across halves. Use split-half response reproducibility for validation. Attention correlations alone cannot establish mechanism.

For five pages, show one learning-curve figure and a small table of all cells, repeated means, marginal shuffle and mean-plus-variance. Keep the full matrix here. If repeated means survive retraining, report that result directly.
