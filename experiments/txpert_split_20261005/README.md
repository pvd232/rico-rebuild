# RICO on the TxPert split

Both frozen RICO recipes completed on the released TxPert K562 membership:
**733 FIT / 82 TUNE / 272 HOLD genes**, with 5,000 response genes.
The [exact gene lists](../../configs/inputs/txpert_partition.json) preserve the
released order. TUNE and HOLD match the frozen RICO split; FIT excludes its
970 additional training genes.

## Results

Scores are mean Pearson correlation across perturbation response profiles,
computed with the existing benchmark implementation.

| Model | Seed | Selected pass/epoch | TUNE | HOLD | Model time |
|---|---:|---:|---:|---:|---:|
| MIL | 123464 | 9 | 0.656518 | 0.613827 | 96.19 s |
| Hopfield | 123457 | 30 | 0.639218 | 0.591459 | 3.05 s |
| Hopfield | 123458 | 40 | 0.636536 | 0.591072 | 2.68 s |
| Hopfield | 123459 | 40 | 0.636030 | 0.590139 | 2.65 s |

Hopfield mean HOLD: **0.590890**. MIL completed 12 predictor passes and stopped
on its existing TUNE plateau rule. Each Hopfield seed completed 180 epochs.
Model time includes loading, fitting and evaluation; upstream input refits are
excluded. Exact values are in [results.json](results.json).

| Model | Frozen 1,703-gene FIT | TxPert 733-gene FIT | HOLD difference |
|---|---:|---:|---:|
| MIL, seed 123464 | 0.624142 | 0.613827 | −0.010314 |
| Hopfield, three-seed mean | 0.603902 | 0.590890 | −0.013012 |

The comparator is the [current frozen benchmark](../../benchmarks/current.json).
Both comparisons use the same 272 HOLD genes. These remain development scores;
HOLD has informed prior model development.

## Inputs and settings

The rerun retains the original treated-cell responses, QC-selected controls,
biological source data, 5,000-gene output panel, architectures, seeds, training
budgets, stopping rules and zero expression correction. It refits the response
geometry, Family64, control conditioning, response dictionary, GenePT/PPI
coordinates and FIT-dependent process/regulatory transforms on the 733 FIT genes.

The 970 omitted genes remain in the biological graph as prior-only query
context. Their response means and cells are excluded from model fitting, and
their predictions are excluded from HOLD scoring. The internal query pool
therefore contains 1,242 rows: 272 scored HOLD genes followed by 970 context genes.

This experiment matches TxPert's split membership and retains RICO's response
definition and priors. It used the [TxPert checkout](https://github.com/valence-labs/TxPert/tree/08d82eea86746b044cf7531f4ec8c5f60e1cb73f)
and the previously extracted released membership, whose SHA256 is
`6490a6658cbd407c28bf7a781904a21f5b3ebf5a41b7a44e0621ce4441e7224b`.

## Saved files

[run.json](run.json) records runtime versions, checkpoint hashes and the GPU
location. [sources.json](sources.json) identifies the reused source files and
unchanged training configurations. Local `artifacts/` contains all four selected
checkpoints, TUNE/HOLD prediction arrays and training/selection records.
The complete rebuilt inputs and training snapshots remain on the persistent
disk of `rico-source-l4-uswest4c`, under the directory recorded in `run.json`.

The [direct runner](../../tools/run_txpert_split.py) calls the existing numerical
functions and reuses completed outputs. Viper verification, checkpoint replay
and publication were skipped. The frozen model and SOTA pointers retain their
previous values.

The [final source checks](../../archive/quality/txpert-split-20261005/final/summary.json)
passed for all 271 active Python files: Ruff and Pyrefly each exited 0 with zero
findings. Pyright and both split tests passed. Separate archive scans failed
with the existing 629 Ruff and 528 Pyrefly findings across 48 files.
