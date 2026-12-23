# October MIL and Hopfield from original sources

This report describes the October benchmark. See [G](G_RELEASE.md) for current MIL inference.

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
MIL's teacher, student and proxies and Hopfield's queries. GenePT and STRING112
use the 1,703-gene FIT population. STRING v12.0 functional associations replace
the provider union in MIL retrieval features and interaction-neighbor selection.
Edges retain combined scores ≥700; the separate control PPI128/CORUM128 inputs
remain unchanged. The separate control predictor retains its
annotation, physical-PPI and CORUM blocks and learned control conditioning for MIL.
Both Family64 fits now use the same all-treated response target and whitening
frame. Existing control-cluster labels and decoder remain fixed; their observed
cell targets still come from the QC-selected state projection. The
[representation comparison](CONTROL_FAMILY64.md) gives the remaining differences. Hopfield reads the zero expression
shifts. Joung is excluded from both models.

The current [MIL inputs](../configs/inputs/mil.json) and
[Hopfield inputs](../configs/inputs/hopfield.json) identify the adopted prepared
files and their locations. The [MIL shared inputs](../experiments/control_target_repair_20261006/shared_inputs.json)
retain the repaired control predictor alongside unchanged response geometry.
[Hopfield shared inputs](../experiments/treated_qc_ablation_20261006/shared_inputs.json)
remain unchanged. Original downloads and training settings are listed in the
[MIL source record](../experiments/string_interactions_20261006/sources.json)
and [STRING settings and coverage](../experiments/string_interactions_20261006/graph/string.json).

## Frozen results

| Model | Seed | TUNE Pearson delta | HOLD Pearson delta |
|---|---:|---:|---:|
| MIL · STRING112 | 123464 | 0.6628920543 | 0.6245667841 |
| Hopfield | 123457 | 0.6510025397 | 0.6029312756 |
| Hopfield | 123458 | 0.6483377789 | 0.6037712136 |
| Hopfield | 123459 | 0.6527180537 | 0.6077985935 |

Mean Hopfield HOLD Pearson delta: **0.6048336942**. The canonical Hopfield seed
remains **123457**. MIL selects pass **6** and completes **7** passes. Hopfield
selects epochs **40, 40 and 50**, with **300, 800 and 1,600** donors and policies
`fixed_070`, `fixed_070` and `fixed_055`, respectively. Training temperature
remains **0.075**.

## Saved results and storage

The [October benchmark index](../benchmarks/string112_20261007.json),
[MIL pointer](../models/archive/direct_mil_string112_20261007.json) and
[Hopfield pointer](../models/asymmetric_hopfield.json) bind these results to
checkpoint hashes and saved selections. Checkpoints and TUNE/HOLD predictions
have local copies under the experiment's `artifacts/` directory. Small training
and selection records are tracked under `records/`.

Full numerical inputs remain on the persistent disk of `rico-source-l4-uswest4c`
in `us-west4-c`, under `/home/machina/rico-treated-qc-20261006/experiments/`.
MIL uses `string_interactions_20261006/artifacts/string112/`. Hopfield's current
prepared inputs also reside under
`/home/machina/rico-hopfield-cert-20261007/experiments/hopfield_certification_20261007/prepared/`.
The [MIL artifact index](../experiments/mil_string112_certification_20261006/artifact_index.json)
and [Hopfield artifact index](../experiments/hopfield_certification_20261007/artifact_index.json)
record hashes and remote locations. The
[control-input comparison](../experiments/control_target_repair_20261006/input_comparison.json)
confirms identical shared response targets, frames, main Family64, FIT cell pool,
cluster targets and decoder. The
[original OT comparison](../experiments/treated_qc_ablation_20261006/input_comparison.json)
records unchanged evaluation truth, perturbation order and FIT cell identities.

The control-target repair refit control conditioning and MIL while reusing OT
matches and dictionary tensors. That repair left Hopfield weights unchanged;
the current release subsequently trained and independently confirmed all three
Hopfield seeds using the same prepared inputs. STRING112 is the
frozen MIL choice. Its native Viper counterpart passed
independent full-pipeline confirmation: TUNE **0.6628920543**, HOLD
**0.6245667841**, with exact model and HOLD-prediction agreement between native
executions. The independently confirmed native checkpoint was the October MIL
release. The earlier direct checkpoint is
[archived](../models/archive/direct_mil_string112_direct_20261006.json); exact
reproduction of that earlier checkpoint has not been established.
The [benchmark summary](STRING112_CERTIFICATION.md) links the official result
and comparison. This confirmation covers prepared-input downloads and model
execution, using the completed original-source representation fits. All three
Hopfield seeds also passed native independent confirmation. Separate TUNE/HOLD
inference reproduces their saved predictions exactly. The
[Hopfield benchmark summary](HOPFIELD_CERTIFICATION.md) links each official
result, selected checkpoint and verified cloud publication. The
[complete run archive](../experiments/hopfield_certification_20261007/snapshot_archive.json)
preserves Viper's store and runtime alongside the native experiments.
