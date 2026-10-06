# MIL and Hopfield from original sources

Both models use all original FIT and TUNE treated cells for optimal-transport
(OT) anchoring against **10,576 QC-selected controls**. The added control-state
expression correction is zero. Both use **1,703 FIT, 82 TUNE and 272 HOLD
perturbation genes** and the same ordered **5,000 response genes**. TUNE selects
checkpoints and retrieval settings. HOLD has informed development; these are
development scores.

## Inputs

The [input inventory](MODEL_INPUT_INVENTORY.md) connects original sources to
shared and model-specific inputs. Atlas, GEARS and biological-prior downloads
supply both models. OT includes **253,188 original FIT/TUNE treated cells**;
HOLD responses never enter matching or representation fitting. Population
responses subtract the all-treated OT anchor. MIL cell observations subtract
each cell's own matched control expression. The active rebuild has no
filtered-treated anchor or recentering step.

Main Family64 maps **6,757 annotation columns to 64 coordinates**, shared by
MIL's teacher, student and proxies and Hopfield's queries. GenePT and PPI112
use the 1,703-gene FIT population. The separate control predictor retains its
annotation, physical-PPI and CORUM blocks, its QC-selected training population,
and learned control conditioning for MIL. Hopfield reads the zero expression
shifts. Joung is excluded from both models.

The current [MIL inputs](../configs/inputs/mil.json) and
[Hopfield inputs](../configs/inputs/hopfield.json) identify the adopted prepared
files and their locations. The [shared input list](../experiments/treated_qc_ablation_20261006/shared_inputs.json)
identifies response representations rebuilt in the completed experiment.
Original source paths and training settings are retained in its
[source record](../experiments/treated_qc_ablation_20261006/sources.json).

## Frozen results

| Model | Seed | TUNE Pearson delta | HOLD Pearson delta |
|---|---:|---:|---:|
| MIL | 123464 | 0.6630993783 | 0.6244887105 |
| Hopfield | 123457 | 0.6510025445 | 0.6029313668 |
| Hopfield | 123458 | 0.6483377777 | 0.6037712098 |
| Hopfield | 123459 | 0.6527180546 | 0.6077985963 |

Mean Hopfield HOLD Pearson delta: **0.6048337243**. The canonical Hopfield seed
remains **123457**. MIL selects pass **6** and completes **9** passes. Hopfield
selects epochs **40, 40 and 50**, with **300, 800 and 1,600** donors and policies
`fixed_070`, `fixed_070` and `fixed_055`, respectively. Training temperature
remains **0.075**.

## Saved results and storage

The [benchmark index](../benchmarks/current.json),
[MIL pointer](../models/direct_mil.json) and
[Hopfield pointer](../models/asymmetric_hopfield.json) bind these results to
checkpoint hashes and saved selections. Checkpoints and TUNE/HOLD predictions
have local copies under the experiment's `artifacts/` directory. Small training
and selection records are tracked under `records/`.

Full numerical inputs remain on the persistent disk of `rico-source-l4-uswest4c`
in `us-west4-c`, under
`/home/machina/rico-treated-qc-20261006/experiments/treated_qc_ablation_20261006/artifacts/`.
The [artifact index](../experiments/treated_qc_ablation_20261006/artifact_index.json)
records retained file hashes and remote locations. The
[input comparison](../experiments/treated_qc_ablation_20261006/input_comparison.json)
confirms unchanged evaluation truth, perturbation order and FIT cell identities.
Adoption reused completed direct measurements. No retraining, replay or Viper
confirmation was performed, and older confirmation records do not apply to
these checkpoints.
