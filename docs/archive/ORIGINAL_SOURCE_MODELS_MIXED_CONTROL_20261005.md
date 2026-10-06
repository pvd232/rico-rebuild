# MIL and Hopfield from original sources

Both models use **1,703 FIT, 82 TUNE and 272 HOLD perturbation genes**, with
responses on the same ordered 5,000-gene axis. TUNE selects each checkpoint.
HOLD has informed model development, so the scores below are development results.

The inputs are rebuilt from the original Atlas, GEARS and prior downloads.
Both models retain all original treated cells for the included perturbations
and use QC-selected controls. Main-model priors exclude Joung. The dedicated
control-state predictor retains its separate Family64, CORUM and existing
regulatory inputs.

## Shared inputs

The main Family64 fit maps **6,757 annotation columns to 64 coordinates**.
MIL's teacher, student and proxies, and Hopfield's queries share this fit.
GenePT and PPI112 use the current 1,703-gene FIT population.

[MIL inputs](../../configs/inputs/mil.json) and
[Hopfield inputs](../../configs/inputs/hopfield.json) identify the assembled datasets
and their source runs. [Model pipelines](VIPER_MODEL_PIPELINES.md) connects the
downloads, prior fits, model stages and predictions.

The accepted fitting population differs from the historical 1,427-gene
population. These are new fits; their coordinates are not required to reproduce <!-- direct-prose: allow -->
the historical coordinates. The
[input comparison](../../archive/reports/source_rebuild_20261005/input_comparison/comparison-current.json)
records the measured differences, including float32 response-normalization
differences.

## Confirmed predictions

| Model | Seed | TUNE Pearson delta | HOLD Pearson delta |
|---|---:|---:|---:|
| MIL | 123464 | 0.6641122103 | 0.6235783446 |
| Hopfield | 123457 | 0.6573542556 | 0.6060199348 |
| Hopfield | 123458 | 0.6529074116 | 0.6043166592 |
| Hopfield | 123459 | 0.6496710218 | 0.6056647760 |

Mean Hopfield HOLD Pearson delta: **0.6053337900**.

Independent Viper confirmation reproduced each selected checkpoint and HOLD
prediction artifact exactly. Direct checkpoint replay also reproduced the
training-time TUNE and evaluation-time HOLD prediction arrays exactly, with
zero maximum absolute error. Array equality includes the ordered gene and
perturbation axes; it does not require identical NPZ metadata. <!-- direct-prose: allow -->

The [confirmation summary](../../archive/reports/source_rebuild_20261005/model_confirmation_1703.json)
links all four benchmark records. The
[checkpoint replay records](../../archive/reports/source_rebuild_20261005/model_replay_1703/runs)
retain the training, inference and evaluation comparisons.

MIL selects pass 9 and terminates at the TUNE plateau. Hopfield selects epoch 40
with top-k 1,600 and training temperature 0.075; seeds 123457 and 123459 use
`fixed_055` retrieval, and seed 123458 uses `fixed_070`.

Current model references: [MIL](../../models/direct_mil.json),
[Hopfield](../../models/asymmetric_hopfield.json), and the
[benchmark index](../../benchmarks/current.json). Each model reference identifies
the native configuration, independent confirmation and cloud checkpoint.
