# MIL and Hopfield from original sources

Both models use **1,703 FIT, 82 TUNE and 272 HOLD perturbation genes**, with
responses on the same ordered 5,000-gene axis. TUNE selects each checkpoint.
HOLD has informed model development, so the scores below are development results.

The inputs are rebuilt from the original Atlas, GEARS and prior downloads.
Both models retain all original treated cells for the included perturbations
and use QC-selected controls. Both main models and the dedicated control-state
predictor exclude Joung. The control predictor fits its separate Family64 from
annotation, physical PPI and CORUM features. Mixed PPI/Joung diffusion has been
removed; annotation, physical PPI and CORUM remain separate inputs.

## Shared inputs

The main Family64 fit maps **6,757 annotation columns to 64 coordinates**.
MIL's teacher, student and proxies, and Hopfield's queries share this fit.
GenePT and PPI112 use the current 1,703-gene FIT population.

[MIL inputs](../configs/inputs/mil.json) and
[Hopfield inputs](../configs/inputs/hopfield.json) identify the assembled datasets
and their source runs. [Model pipelines](VIPER_MODEL_PIPELINES.md) connects the
downloads, prior fits, model stages and predictions.

The accepted fitting population differs from the historical 1,427-gene
population. These new fits describe the accepted population; the historical
coordinates describe the earlier population. The
[input comparison](../archive/reports/source_rebuild_20261005/input_comparison/comparison-current.json)
records the measured differences, including float32 response-normalization
differences.

## Confirmed predictions

| Model | Seed | TUNE Pearson delta | HOLD Pearson delta |
|---|---:|---:|---:|
| MIL | 123464 | 0.6641454690 | 0.6235700287 |
| Hopfield | 123457 | 0.6573420995 | 0.6060268955 |
| Hopfield | 123458 | 0.6528747321 | 0.6043080798 |
| Hopfield | 123459 | 0.6496302285 | 0.6056656500 |

Mean Hopfield HOLD Pearson delta: **0.6053335418**.

Independent Viper confirmation reproduced each selected checkpoint and HOLD
prediction artifact exactly. Direct checkpoint replay also reproduced the
training-time TUNE and evaluation-time HOLD prediction arrays exactly, with
zero maximum absolute error. Array equality checks the ordered gene and
perturbation axes and decoded values. NPZ container metadata is outside that
comparison.

The [current model pointers](../benchmarks/current.json) link all four benchmark
records through the MIL pointer and Hopfield seed entries. The
[checkpoint replay records](../experiments/model_control_checkpoint_replay_20261005/runs)
retain the training, inference and evaluation comparisons.

MIL selects pass 6 after 9 passes and terminates at the TUNE plateau. Hopfield selects epoch 40
with top-k 1,600 and training temperature 0.075; seeds 123457 and 123459 use
`fixed_055` retrieval, and seed 123458 uses `fixed_070`.

Current model references: [MIL](../models/direct_mil.json),
[Hopfield](../models/asymmetric_hopfield.json), and the
[benchmark index](../benchmarks/current.json). Each model reference identifies
the native configuration, independent confirmation and cloud checkpoint.

The [control comparison](CONTROL_CORRECTION_COMPARISON.md) holds OT responses,
cell populations, gene axes and other priors fixed. Removing the mixed block
changes MIL HOLD by −0.0000083 and the Hopfield mean by −0.00000025. These results
measure the effect of removing the combined block on this development split.
Isolating Joung requires retaining the physical-PPI diffusion content.
