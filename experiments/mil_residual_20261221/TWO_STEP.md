# Two-step annotation encoder

## Decisions before training

This direct experiment follows [the feature diagnostic](IDENTITY.md) and [the donor reliability study](GRAPH.md). The reference is RR with FIT residual reliability. Each model is one independently trained predictor. Use the same R1_100 data, 6,766 annotations, interaction features, graph edges, 1,703 FIT donors, 82 TUNE and 272 HOLD queries, seeds 123464 through 123466 and early stopping as before. Use fresh teachers trained with the new primary identity. No previous checkpoint supplies model parameters.

For every new arm initialize a shared 64-output annotation layer by two full-batch gradient updates from zero against the centered FIT response coordinates. Use reciprocal squared spectral norm as the step size. Standardize outputs on FIT. Keep this initialization as the teacher's biological covariates. The teacher continues to learn cell pooling. In the trainable arms the query and donor features share the updated layer. The student receives gene-correlation, coefficient, alignment, reconstruction and metric losses. The residual branch remains in the training loss at 0.75. Keep the inference-only residual reliability weighting and fixed temperature exactly as in the reference.

| Arm | Change from previous row |
|---|---|
| frozen | Replace the primary ridge map everywhere with the two-step map |
| learned | Update the complete student annotation matrix on the prediction objective |
| supervised | Add a 0.1 mean squared error against standardized FIT response coordinates |
| proxy | Recompute proxy similarities and propagate gradients through the selected neighbors |
| clean | Remove teacher control conditioning, initialize process loadings with two gradient steps, train a reconstruction head and remove dictionary-derived loss scaling |

The first four arms keep the original auxiliary control inputs. The last arm tests a bundle of dependency removals. It retains fixed response geometry, the teacher/student schedule, and FIT donor measurements. End-to-end learning here concerns the student path from annotations to predicted gene responses. Discrete graph membership does not carry gradients.

Use the original per-seed TUNE checkpoint rule. Rank the reference and all five arms on three-seed mean TUNE Pearson Δ with the fixed residual reliability rule. Ties favor the reference and then table order. Save hashes, measures of encoder movement and decisions before scoring HOLD. Report all arms and paired changes against the reference using 20,000 bootstrap draws over perturbations after averaging seed scores. Intervals condition on the split and fitted models. This is an exploratory comparison outside VIPER.
