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

The original analysis plan was to select the no-ridge version from direct and auxiliary by three-seed mean TUNE Pearson Δ, breaking ties in favor of direct. Also report the maximum TUNE score over original RR, learned, supervised and the five new variants in that order. Keep the earlier proxy model for the mask contrast. Lock selection and file hashes before HOLD. Report single-model scores averaged across seeds, paired bootstrap intervals over perturbations with 20,000 draws and seed 1221, and all intermediate contrasts. The earlier runs already informed this exploratory design. This is a direct run outside VIPER.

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
python -m arm.mask_score
```

The original [archived run](archives/mask.zip) used the [two-stage scorer](https://github.com/pvd232/rico-rebuild/blob/c3f16473/experiments/mil_residual_20261221/mask_score.py). Its TUNE ranking was recorded before HOLD. The current exploratory command loads each checkpoint once, reports TUNE and HOLD together under `mask/paired/` and leaves model choice to the investigator. It preserves the epoch already saved during training. The original ranking in the archive is historical metadata. No baseline change has been made.

## Results

Scores are mean Pearson Δ over the same three seeds. Each row represents individual predictions scored separately. Intervals resample the 272 HOLD perturbations after averaging paired score differences over seeds. They condition on these checkpoints and exclude training-seed and model-search uncertainty.

| Variant | TUNE | HOLD | HOLD change | Compared with | Paired 95% interval |
|---|---:|---:|---:|---|---|
| Ridge reference | 0.667906 | 0.630396 | — | — | — |
| Learned annotation map | 0.668177 | 0.630416 | +0.000020 | Ridge reference | [−0.000259, +0.000321] |
| Remove teacher control conditioning | 0.668346 | 0.629889 | −0.000527 | Learned map | [−0.001092, +0.000040] |
| Two-step process initialization | 0.668325 | 0.629885 | −0.000004 | Unconditioned | [−0.000156, +0.000137] |
| Direct reconstruction head | 0.668234 | 0.629770 | −0.000114 | Two-step process initialization | [−0.000265, +0.000023] |
| Add auxiliary identity loss | 0.668625 | 0.629664 | −0.000107 | Direct reconstruction head | [−0.000279, +0.000060] |
| Dynamic graph, original | 0.662972 | 0.621097 | — | — | — |
| Dynamic graph, masked | 0.668273 | 0.629654 | +0.008557 | Dynamic graph, original | [+0.004223, +0.013230] |

Masking improved the dynamic graph in all three seeds and for 183 of 272 HOLD perturbations. It reduced TUNE coordinate drift from 0.5681 to 0.0695 RMS. The graph remains below the fixed-graph supervised comparison (0.630274 HOLD). This identifies a preventable problem with unsupported features. It gives no evidence for a new performance record.

Removing teacher control conditioning produced the largest average decrement in the regression-removal sequence. The three paired changes were +0.000040, −0.001752 and +0.000130. Seed 123465 accounts for the entire mean decline. Removing inputs also changes layer dimensions and initialization, so these data give weak evidence for the specific value of control information. Replacing the process solve had a negligible effect. The simpler direct model was 0.000626 below the original reference. The extra identity loss improved TUNE and decreased HOLD in each seed.

The [checkpoint summary](mask.json) is regenerated by `python mask_report.py`. [Gradient norms](mask_gradients.json) come from the first minibatch of epoch two. All 15 encoders, six reconstruction heads and three dynamic graph similarity matrices received nonzero gradients. All 15 checkpoints had exactly zero weights on the 403 excluded rows. The archive SHA-256 is `6021059b9880d15a4f35b7cced9849b60507b2f204c6df7eecc7add1e9693158`.

## Graph comparison by seed

The fixed comparison is the supervised two-step encoder with control conditioning. Both versions train graph attention. The masked arm additionally updates the missing-node proxy similarities through the annotation layer. The fixed arm retains the initial similarities. The 403 unsupported weight rows remained zero in both versions.

| Seed | Fixed epoch | Masked epoch | Fixed HOLD | Masked HOLD | Masked minus fixed |
|---|---:|---:|---:|---:|---:|
| 123464 | 7 | 7 | 0.630129 | 0.630146 | +0.000017 |
| 123465 | 9 | 6 | 0.630341 | 0.628563 | -0.001778 |
| 123466 | 8 | 8 | 0.630352 | 0.630252 | -0.000100 |

The masked graph averaged −0.000620 against the fixed graph, with a paired perturbation interval of [−0.001157, −0.000101]. Seed 123465 accounts for about 96% of the net difference. It is also the only seed with different saved epochs. The shared training streams agree across common epochs. For this seed the masked run ended at epoch 8. The fixed run's training-time TUNE score rose from 0.668720 at epoch 6 to 0.669054 at epoch 9. We cannot infer how the masked run would have scored at epoch 9.

A follow-up could compare both graph variants at the same epochs across all seeds, reporting both splits for each checkpoint. Separately compare fixed similarity, refreshed similarity with gradients detached, and refreshed similarity with gradients enabled. This isolates the effects of changing donors and backpropagating through their scores. These experiments remain open.

The current [control identity](control_identity.py) fits grouped ridge maps to FIT control-state fractions. The two-step and masked experiments used response targets. For a strict control-only identity, initialize from control fractions and freeze the identity or restrict its updates to a control objective. Allowing the response loss to update that encoder gives a control-initialized joint model and should be labelled separately.
