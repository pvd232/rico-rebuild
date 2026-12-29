# Global-control centering

This comparison replaces each cell's OT-matched control expression with the
same mean expression of 10,576 QC-selected non-targeting cells. Perturbation
responses use all original treated cells minus that global control mean.
The control population, global response target and 1,703 FIT / 82 TUNE /
272 HOLD split stay the same as the adopted
[all-treated OT baseline](../treated_qc_ablation_20261006/README.md).

The separate control Family64, fitted control predictor, control-program bank
and zero expression correction are retained. This isolates response centering;
it does not remove control-state conditioning from the networks. The response
basis, main Family64, response dictionary and MIL cell pool are fitted again
using global-control differences. MIL's biological priors are reused.

The [direct driver](https://github.com/pvd232/rico-rebuild/blob/9c6005a6ad5e0b29338f0511b8af085a5677dc14/tools/run_global_control_ablation.py) reads original
FIT cell counts once, normalizes each cell to CP10K followed by log1p, and
subtracts the global mean. Cached treated means from the
[full-control experiment](../full_control_ablation_20261006/README.md) supply
the unchanged QC-treated population means without another population rebuild.
No OT matching is performed. The baseline's global-control response targets
are reused directly for FIT/TUNE and benchmark scoring.

MIL uses seed 123464; Hopfield uses seeds 123457–123459. Checkpoints are
selected on TUNE. No Viper execution, independent verification, tests or
checkpoint replay are run. Baseline model and benchmark pointers stay unchanged.

The experiment runs on one NVIDIA L4 on `rico-source-l4-uswest4c`,
`us-west4-c`, under
`/home/machina/rico-treated-qc-20261006/experiments/global_control_ablation_20261006/`.
Prepared inputs, selected checkpoints and predictions stay on its preserved
disk under `artifacts/<model>/<seed>/`. Small comparison and training records
are collected locally; this pass avoids duplicating the numerical datasets.

## Results

HOLD Pearson delta against the same original benchmark target:

| Model | Seed | OT baseline | Global control | Change |
|---|---:|---:|---:|---:|
| MIL | 123464 | 0.624489 | 0.618303 | −0.006186 |
| Hopfield | 123457 | 0.602931 | 0.606620 | +0.003689 |
| Hopfield | 123458 | 0.603771 | 0.605152 | +0.001381 |
| Hopfield | 123459 | 0.607799 | 0.603876 | −0.003922 |
| Hopfield mean | 3 seeds | 0.604834 | 0.605216 | +0.000383 |

Global centering reduced MIL HOLD in this seed. Hopfield had mixed seed
results and a small increase in its mean. These results favor retaining OT
for the shared baseline; no model or benchmark pointer was changed.

MIL selected pass 3 with TUNE 0.661497, then stopped after pass 6 on the
existing TUNE-plateau rule. Its training and scoring took 166.8 seconds.
Hopfield selected epochs 50, 40 and 40, respectively, with the existing
TUNE-selected `fixed_070` readout and top-k 1,600. Its three runs took 4.6,
4.0 and 3.9 seconds. Building the global reference and all 239,844 FIT cell
differences took 312.7 seconds. These timings exclude the response geometry,
main Family64 and dictionary fits and dataset assembly.

Full scores are in [comparison.json](comparison.json), training and
selection records in [records/](records/), and exact checkpoint and prediction
locations in [artifact_index.json](artifact_index.json). The VM is stopped
after collection, with its disks preserved. No forward passes were repeated
for collection or reporting.

## Source checks

[Full reports and file lists](../../archive/quality/global-control-ablation-20261006/summary.json)
cover 273 active and 48 archived Python files. Active Ruff and Pyrefly exited
0 with no findings. Archived Ruff exited 1 with 629 existing findings;
archived Pyrefly exited 1 with 528 existing findings. The driver passed
Pyright and Ruff formatting. These checks concern source quality; the
experiment has no scientific verification or replay.
