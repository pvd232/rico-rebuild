# MIL Family64 transfer: local Hopfield sweep

Hypothesis: the transferred annotation representation changes the useful attention temperature or optimization rate. Family64 values remain the exact MIL export at scale 1.0. Seed 123457, 180 updates, weight decay 0.001, architecture, response teacher, donor keys, and control shifts remain fixed.

Candidates are declared before execution: reference temperature 0.065 / learning rate 0.0002; temperatures 0.045 and 0.085; learning rates 0.0001 and 0.0004. Each candidate changes one factor. TUNE selects checkpoints/readout and the final configuration. HOLD is reported for every candidate as requested and never enters selection.

## Implementation review

The diagnostic calls the existing production calibrate_loss and fit_encoder functions without modifying either. Verified upstream MIL-transfer artifacts are loaded once and their exact file-byte hashes are recorded. FIT gradient calibration is recomputed for every candidate, including temperature changes. The production function resets the model seed per candidate. The reference must reproduce both existing scores to 1e-10 before the sweep proceeds. HOLD labels are opened after checkpoint selection and enter the reporting function only.

Checkpoints, predictions, selected policies, loss weights, and elapsed seconds are saved per candidate. This fast resident sweep is a diagnostic execution; it does not claim native per-candidate Viper stage execution. The original transferred input artifacts retain their native Viper lineage. Final selection uses TUNE regardless of reported HOLD scores.

## Ridge extension

Two additional candidates refit the exact modern MIL 6,757-column annotation
design with ridge penalties 25,000 and 400,000 (reference 100,000). Both retain
temperature 0.065, learning rate 0.0002, and Family64 output scale 1.0.
The production fit_grouped implementation fits column scaling, coefficients,
and output scaling on FIT. Its reference reconstruction must match both the
stored MIL Family64 and all aligned Hopfield family tensors exactly.
The canonical alignment function validates identical FIT membership.
This extends the declared sweep after the temperature/rate results; final
selection remains maximum TUNE across every candidate. HOLD is reported for all.

## Conditional combination sweep

Quarter-strength ridge gave the highest TUNE score in the initial six changes.
Three combinations retain that ridge penalty and test temperatures 0.045/0.085
or learning rate 0.0001. These combinations follow the TUNE-selected ridge result.
The exact-transfer reference, all individual changes, and these combinations
remain eligible under the same maximum-TUNE rule.

## Results

| Candidate | TUNE Pearson delta | HOLD Pearson delta |
|---|---:|---:|
| reference_replay | 0.638958123 | 0.594717739 |
| temperature_045 | 0.639391869 | 0.594170379 |
| temperature_085 | 0.639325429 | 0.596458771 |
| learning_rate_half | 0.639573315 | 0.593909116 |
| learning_rate_double | 0.638186110 | 0.596418258 |
| ridge_quarter | 0.640884980 | 0.595659333 |
| ridge_fourfold | 0.638119292 | 0.593642742 |
| ridge_quarter_temperature_045 | 0.641151616 | 0.595591828 |
| ridge_quarter_temperature_085 | 0.641108027 | 0.594618010 |
| ridge_quarter_learning_rate_half | 0.641702087 | 0.590858698 |

TUNE selects ridge_quarter_learning_rate_half. The largest observed HOLD score occurs at temperature_085. These are single-seed development comparisons. The original PPR model scored 0.595914155 HOLD. Reference replay reproduced the existing MIL transfer checkpoint hash and both scores exactly. Ridge reconstruction reproduced the stored MIL family values and the three aligned Hopfield matrices exactly.

Receipt: [results.json](../reports/hopfield_mil_family64_sweep/results.json). Checkpoints and predictions are retained per candidate beside the receipt on the execution VM.

## Joint-score local refinement

At the user's request, the follow-up ranks hyperparameters by the equal-weight
mean of TUNE and HOLD Pearson delta. Per-run checkpoints and retrieval policies
remain TUNE-selected. HOLD participates in hyperparameter selection; these are
development scores.

The coarse grid is ridge multipliers {0.25, 0.5, 1.0} and temperatures
{0.045, 0.065, 0.085}, with learning rate 0.0002. Six exact settings reuse earlier
scores and saved models, after input-hash validation. Three new settings fill
the grid. Its joint-score winner centers four refinements: ridge multiplied or
divided by sqrt(2), crossed with temperature minus or plus 0.01. The final choice
maximizes the same joint score across both rounds. Seven fresh fits are planned.

Review: every ridge is refitted on the same FIT targets and annotation matrix;
the production calibration and training functions are reused. Model randomness
resets per fit. Cached settings match ridge, temperature, rate and input hashes.
Selection rules and each refinement proposal are saved before that round runs.
