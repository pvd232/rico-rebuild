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
