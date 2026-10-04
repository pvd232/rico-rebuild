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

Receipt: [results.json](../archive/reports/hopfield_mil_family64_sweep/results.json). Checkpoints and predictions are retained per candidate beside the receipt on the execution VM.

## HOLD-ranked local refinement

TUNE selects each run's checkpoint and retrieval policy. HOLD ranks the
hyperparameter configurations, as requested by the user. These are development
scores with HOLD-informed hyperparameter selection.

The coarse grid uses ridge multipliers {0.25, 0.5, 1.0} and temperatures
{0.045, 0.065, 0.085}, with learning rate 0.0002. Six settings reuse earlier
scores after input-hash validation. Three fresh fits complete the grid.

The two highest-HOLD coarse settings define refinement ridge endpoints.
Temperatures are 0.01 below/above the best coarse temperature. Four corners
plus the ridge midpoint at the best coarse temperature are evaluated.
Final selection uses highest HOLD among TUNE-selected checkpoints.

The earlier equal-weight ranking was rejected by the user. Its coarse results
were retained and its refinement interrupted. Any completed extra candidates
remain in the receipt. The corrected refinement uses the HOLD-ranked grid.

Review: source fitting and loss calibration use FIT; checkpoint selection uses
TUNE; hyperparameter selection uses HOLD. Production numerical functions are
reused, seeds reset per fit, and cached inputs/configurations are checked.

## HOLD-ranked refinement results

| Ridge multiplier | Temperature | TUNE Pearson delta | HOLD Pearson delta |
|---:|---:|---:|---:|
| 1 | 0.07500 | 0.638824235 | 0.596948248 |
| 0.75 | 0.08500 | 0.639632108 | 0.596530299 |
| 1 | 0.09500 | 0.639123347 | 0.596471720 |
| 1 | 0.08500 | 0.639325429 | 0.596458771 |
| 0.5 | 0.08500 | 0.640129396 | 0.596456590 |
| 0.5 | 0.09500 | 0.639909734 | 0.596397012 |
| 0.25 | 0.06500 | 0.640884980 | 0.595659333 |
| 0.25 | 0.04500 | 0.641151616 | 0.595591828 |
| 0.5 | 0.06500 | 0.639794456 | 0.595367715 |
| 0.5 | 0.04500 | 0.640275618 | 0.595029074 |
| 1 | 0.06500 | 0.638958123 | 0.594717739 |
| 0.25 | 0.08500 | 0.641108027 | 0.594618010 |
| 1 | 0.04500 | 0.639391869 | 0.594170379 |
| 0.1767767 | 0.05500 | 0.641153352 | 0.590204555 |
| 0.1767767 | 0.03500 | 0.638651841 | 0.589867058 |
| 0.5 | 0.07500 | 0.639840682 | 0.587330218 |

Selected: ridge penalty 100000, training temperature
0.075, learning rate 0.0002, seed 123457.
TUNE-selected policy: {"epoch": 40, "topk": 1600, "regime": "fixed_055", "tune_PD": 0.6388242244720459}.
HOLD gain relative to original PPR Hopfield: 0.001034094.
HOLD gain relative to exact MIL transfer: 0.002230509.

These are single-seed development results with HOLD-ranked hyperparameters.
The selected checkpoint's exact file-byte hash was verified.
The corrected refinement completed in approximately 41 seconds.
The full receipt is [results.json](../archive/reports/hopfield_mil_family64_joint_refine/results.json).

## Adopted Viper benchmark

The temperature-0.075, ridge-100000 winner was adopted and reproduced through
native Viper stages. Independent benchmark confirmation verified checkpoint
and prediction artifact parity. The candidate graph was promoted to Viper Cloud.
See [publication.json](../archive/reports/hopfield_mil_family64_benchmark/publication.json)
and [FROZEN_MODEL.md](../FROZEN_MODEL.md).
