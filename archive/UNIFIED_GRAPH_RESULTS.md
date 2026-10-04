# Unified biological graph experiment results

Both replacements regress against the promoted CORUM-removed baseline. Keep that baseline. Both L4 jobs completed successfully; selected TUNE and HOLD scores were saved and printed before any ViperCloud publication.

| Model | TUNE | HOLD | Selected / completed passes | Seconds to scores | Trainable parameters |
|---|---:|---:|---:|---:|---:|
| Promoted baseline | 0.664603656 | 0.621092629 | 6 / 9 | — | — |
| Unified 176 | 0.639466880 | 0.597214009 | 11 / 14 | 470.7 | 4,764,432 |
| Unified 64 | 0.640090620 | 0.595197150 | 19 / 22 | 720.4 | 1,721,728 |

Both stopped on the predeclared TUNE plateau rule; HOLD was not used for selection. One seed (123464); this is not independent confirmation.

| Comparison | TUNE delta [paired 95% CI] | HOLD delta [paired 95% CI] |
|---|---|---|
| Unified 176 minus baseline | -0.025137 [-0.041769, -0.010144] | -0.023879 [-0.033353, -0.014891] |
| Unified 64 minus baseline | -0.024513 [-0.040078, -0.010217] | -0.025895 [-0.035825, -0.016429] |
| Unified 64 minus 176 | +0.000624 [-0.008887, +0.010772] | -0.002017 [-0.007507, +0.003358] |

Intervals use paired resampling of perturbation identities, 10,000 resamples, seed 20261003; they do not measure across-training-seed uncertainty.

## Interpretation
The full-width 176 model also regresses, so reduced input dimensionality alone cannot explain the loss. The width comparison does not show a clear advantage for either width. This replacement changes supervised Family64, the direct Interaction112 path, response proxies, graph input paths and optimization together; it does not isolate which change caused the regression or establish that biological graphs are intrinsically worse.

## Completed review and provenance
An explicit first-pass implementation self-review and post-run saved-checkpoint review are in UNIFIED_GRAPH_CODE_REVIEW.md. Fixed source-weight handling, duplicated interaction paths, sparse index ordering and redundant projection work before launch. Both full-data gates passed exact legacy-input and hidden-response poison invariance, live annotation/PPI/regulatory gradients, optimizer coverage, fixed basis and strict replay. Saved checkpoint dimensions match each declared width; both selected checkpoints match the maxima of their TUNE curves.
Both widths used the identical prepared input manifest and identical common training streams. Their first 39 teacher epochs match each other exactly; all 34 available baseline teacher epochs also match exactly. Teacher/control retained their baseline inputs.
Both publication receipts exist and all cloud artifacts were verified, including prepared inputs, frozen biological sources, selected model, training snapshot and predictions. Run-specific cloud_refs.json and publication.json locate the immutable objects. Native VIPER stage verification and independent confirmation are not claimed.

Launch commit: b52d4cc8da051170a3da6058a4300cd943da897e

Actions: https://github.com/pvd232/rico-rebuild/actions/runs/37175590410

Draft PR: https://github.com/pvd232/rico-rebuild/pull/10
