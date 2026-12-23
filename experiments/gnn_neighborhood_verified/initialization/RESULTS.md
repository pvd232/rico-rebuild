# FIT response initialization improved the mean on one seed

At the fixed epoch-16 endpoint, G gained **0.002189** over the annotation SVD baseline U on adjusted TUNE Pearson. The result is sensitive to a few perturbations. G improved 40 of 82 queries and the median paired difference was −0.000240. The largest individual gain was +0.151239. Removing that query reduces the mean difference to +0.000349. All queries remain in the primary result.

| Seed 123464 | U | G |
| --- | ---: | ---: |
| Epoch 5, adjusted | 0.662905 | 0.670968 |
| Epoch 16, adjusted | 0.668988 | 0.671177 |
| Epoch 16, raw | 0.668342 | 0.670211 |
| Graph injection zeroed at inference, adjusted | 0.661075 | 0.660786 |
| Effective donors before adjustment | 63.49 | 54.97 |
| Top-16 matches among 1,312 slots | 825 | 820 |
| Raw probability on nearest 96 responses | 59.67% | 57.40% |

G led at all 16 epochs. The advantage narrowed as U caught up. The graph ablation uses the trained checkpoints with the graph injection matrix zeroed at scoring time. The small reversal warrants a separate interaction test. It cannot isolate the effect of training without the graph.

## Controls and uncertainty

Only the starting student projection changed. The teacher kept the original annotation covariates. Keys, draws, noise, masks, RNG states, and learning rates matched throughout. Both arms retained the same 403 zero rows at initialization and epoch 16. No additional neighborhood losses were applied. The earlier [support correction](../../mil_residual_20261221/MASK.md) remains active.

The [paired scores](G.json) use float64 correlations across 5,000 genes per query. For the [post hoc diagnostics](diagnostics.json), sort the 82 signed G minus U differences and resample with replacement using NumPy default_rng seeded with 123464. The 2.5th and 97.5th percentiles of 20,000 resampled means were −0.004752 and +0.009623. This descriptive interval treats queries as exchangeable, conditional on the fitted models. It excludes training-seed variation. Tail deletions are sensitivity checks.

The [design](../INITIALIZATION.md) uses in-sample FIT supervision and a single exploratory seed. HOLD labels stayed sealed. No Lean certification was performed.
