# MIL and Hopfield from original sources

The final models use **zero control correction**: the predicted response is the
OT-matched perturbation response, with the added control-state shift set to zero.
Both models use **1,703 FIT, 82 TUNE and 272 HOLD perturbation genes**, on the
same ordered 5,000-gene response axis. TUNE selects checkpoints and retrieval
settings. HOLD has informed development, so these are development scores.

## Inputs

The [input inventory](MODEL_INPUT_INVENTORY.md) connects every original source
to its transformation and shared or model-specific use.

Original Atlas, GEARS and prior downloads supply both models. Both retain all
original treated cells for the included perturbations and QC-selected controls.
OT matching remains part of response construction. Zero correction removes the
additional expression shift; it leaves the observed response targets intact.
Joung is excluded from both final models.

Main Family64 maps **6,757 annotation columns to 64 coordinates**, shared by
MIL's teacher, student and proxies and Hopfield's queries. GenePT and PPI112
use the current 1,703-gene FIT population. The separate control predictor retains its annotation, physical-PPI and CORUM
fits and learned control conditioning for MIL. Hopfield reads only the expression
shifts from the shared control artifact. Both models set that added correction
to zero.

The [MIL inputs](../configs/inputs/mil.json) bind its zero-correction assembly.
The [Hopfield pointer](../models/asymmetric_hopfield.json) binds the exact stored
inputs in each saved native run. The general Hopfield assembly configuration
still describes the earlier distribution dataset; the frozen run configuration
is authoritative for this model. Original reconstruction sources are recorded
for [MIL](../experiments/control_correction_comparison_20261005/mil_zero.sources.json)
and [Hopfield](../experiments/control_correction_comparison_20261005/hopfield_zero.sources.json).

The accepted fitting population differs from the historical 1,427-gene
population. The [input comparison](../archive/reports/source_rebuild_20261005/input_comparison/comparison-current.json)
records those differences and the float32 response-normalization differences.

## Frozen results

| Model | Seed | TUNE Pearson delta | HOLD Pearson delta |
|---|---:|---:|---:|
| MIL | 123464 | 0.6644600245 | 0.6241416640 |
| Hopfield | 123457 | 0.6573173052 | 0.6046831491 |
| Hopfield | 123458 | 0.6522101846 | 0.6023923605 |
| Hopfield | 123459 | 0.6497356571 | 0.6046316709 |

Mean Hopfield HOLD Pearson delta: **0.6039023935**.

MIL selects pass **9** after **12** passes and terminates at the TUNE plateau.
Hopfield selects epoch **40** with training temperature **0.075**. Seeds 123457,
123458 and 123459 select **600**, **400** and **1,600** donors, respectively;
their retrieval policies are `fixed_055`, `fixed_070` and `fixed_055`.

## Saved checks and checkpoints

MIL has an independently confirmed cloud checkpoint and existing exact TUNE/HOLD
[replay results](../experiments/model_control_zero_checkpoint_replay_20261005/runs/mil/123464/comparison.json).
The three Hopfield zero runs completed successfully and retain their candidate
measurements, selection records and checkpoints in immutable native stage
snapshots on the stopped GPU VM's persistent disk. Their saved checks cover
candidate execution; independent confirmation and cloud-checkpoint replay
remain outside that verification. Freezing used the saved records;
it ran neither training nor replay.

The [benchmark index](../benchmarks/current.json) identifies the frozen models.
The [MIL pointer](../models/direct_mil.json) and
[Hopfield pointer](../models/asymmetric_hopfield.json) identify their exact
configurations and checkpoints. The [control comparison](CONTROL_CORRECTION_COMPARISON.md)
retains all twelve runs and the earlier distribution models.
