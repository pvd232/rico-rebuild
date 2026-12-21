# Learning an annotation map with FIT support

## Plan before training

Use the same folds, seeds, teacher schedule, inputs and residual rule as [the two-step experiment](TWO_STEP.md). Freeze weight rows for all annotation columns constant in FIT at zero. Keep all 6,766 columns. Retain the earlier fixed graph for the main comparison. The simpler learned model omits the additional FIT identity penalty. The teacher still supplies alignment and the model still has a reconstruction objective.

| Variant | Contrast |
|---|---|
| unconditioned | Start from learned. Remove the teacher's control features and the control predictor. |
| descent | Also replace process initialization by two gradient updates. |
| direct | Also replace variable projection with a learned reconstruction head. |
| auxiliary | Add the 0.1 FIT coordinate loss to direct. |
| masked | Separately repeat proxy with the 403 rows frozen. Keep its control predictor, process initialization, variable projection and FIT coordinate loss. |

Preserve the original coefficient-loss scale of 12.667215347290039 in every fit as a fixed hyperparameter. This number was taken from the previous preparation. The new fits do not recompute the dictionary to choose the scale. Keep FIT response coordinates as supervised initialization targets. The comparison concerns eliminating ridge fits in MIL, with prepared biological inputs held fixed.

Select the no-ridge version from direct and auxiliary by three-seed mean TUNE Pearson Δ, breaking ties in favor of direct. Also report the maximum TUNE score over original RR, learned, supervised and the five new variants in that order. Keep the earlier proxy model for the mask contrast. Lock selection and file hashes before HOLD. Report single-model scores averaged across seeds, paired bootstrap intervals over perturbations with 20,000 draws and seed 1221, and all intermediate contrasts. The earlier runs already informed this exploratory design. This is a direct run outside VIPER.

## How an unseen annotation acquired a weight

An annotation column can be zero on every FIT gene and still appear in the graph. The input matrix is binary. Exactly 403 columns are zero on all 1,703 FIT rows. Of these, 108 occur only on TUNE genes, 282 only on HOLD genes, and 13 in both groups. The prepared FIT graph packs include all 39 TUNE genes and 111 HOLD genes that have at least one of these annotations. Counting repeated neighbors, these genes occur 23,468 and 56,953 times respectively. This is a transductive use of node features. The training data excludes HOLD response labels.

For a FIT-only linear map, the gradient for weight row j is the sum over FIT genes of the feature value in column j times the upstream gradient. With an all-zero input column every summand vanishes. In the dynamic graph variants a FIT gene can receive a message from a neighboring gene with that annotation. The neighbor's proxy is a weighted mixture of FIT responses. Backpropagation through the mixing weights can therefore update weight row j. An unobserved feature has a FIT mean of zero and a standard deviation of zero. The denominator floor of 0.000595746 converts a one to 1,678.57 before division by the square root of 6,766. This amplifies small changes in those rows.

The [trainer](mask_fit.py) derives the mask from FIT, verifies all 403 initial weight rows are zero and masks their gradients before global clipping. It checks after every update that the weights remain zero. The [scorer](mask_score.py) verifies the checkpoint independently. This protection covers columns absent from FIT. The graph still uses unlabeled neighbor features on the remaining columns.

## Auxiliary supervision

The previous auxiliary term regresses the 64 annotation outputs onto standardized FIT response coordinates during training. Dropping it leaves the two gradient updates used for initialization, the teacher alignment loss, reconstruction and the prediction objective intact. Previously, adding this term changed three-seed TUNE by +0.000415 and HOLD by −0.000142. The paired HOLD interval was [−0.000342, +0.000053]. The new direct and auxiliary pair tests this question again after the three removals.

## Replay

Use the [previous study's workspace](TWO_STEP.md) including its score arrays under `step/`. Make this experiment directory importable as `arm`. The following commands use the same model and split settings as the distributed execution. A training worker only needs one iteration of the nested loop. On the scoring host collect each run's model, training history, specification, configuration, digest and TUNE predictions in the corresponding directory.

```bash
set -eu
for arm in unconditioned descent direct auxiliary masked; do
  for seed in 123464 123465 123466; do
    run="mask/${arm}_${seed}"
    python -m arm.mask_fit work "$run" "$seed" "$arm"
    (cd "$run" && sha256sum model.pt >model.sha)
  done
done
python -m arm.mask_score tune
python -m arm.mask_score hold
```
