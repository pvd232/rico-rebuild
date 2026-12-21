# Matched graph and identity comparisons

## Design recorded before training

Use the direct MIL configuration from [the mask study](MASK.md). Keep all 6,766 columns, freeze the 403 unsupported weight rows, omit teacher control conditioning, keep the original coefficient scale as a constant, and train a reconstruction head. Retain two-step process initialization. No auxiliary coordinate loss. Use the same teacher schedule, masking streams, graph edges, 0.75 residual scale and inference-only residual reliability as before. Keep the original learning-rate schedule through epoch nine and report that epoch for every MIL model, including seed 123465. Nine is the later of the two checkpoints in the previous comparison. This is exploratory work on the existing split.

| Arm | Intervention |
|---|---|
| base | Use initial proxy similarities throughout. Learn the query and donor annotation map. |
| refresh | Recompute proxy similarities, membership and weights. |
| fixed | Recompute proxy scores on the original eligible 16 neighbors. Keep gradients through those scores. |
| slow | As in fixed, with graph-specific parameters and context terms at one quarter of their original learning rates. Keep the retrieval optimizer unchanged. |
| residual | As in base, with a zero-initialized projection from the query's graph representation to donor scores. Modify only residual weights and preserve all masks. |
| control | As in base, with a frozen two-step identity fit to FIT control fractions. |
| control_residual | Apply the same trainable graph residual correction to control. |

Both control arms keep response losses out of the annotation layer. All models still predict expression responses. The control fractions are measured on perturbation-labelled cells projected onto control programs. They need not describe pre-perturbation states. The response and control arms differ in both supervision and fine-tuning. Include a frozen two-step response comparison to isolate supervision if feasible.

Also apply the two-step identity substitution to both Hopfield variants, retaining their original training recipe, seed set and amplitude adjustment. All matched epoch comparisons concern MIL. Report TUNE and HOLD side by side on the scoring host without automatic model selection. Report mean individual scores, paired differences and 95% intervals from 20,000 resamples over perturbations after averaging differences over seeds. Each fit is a single model.
