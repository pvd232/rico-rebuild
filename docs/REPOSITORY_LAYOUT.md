# Repository layout

RICO keeps authored inputs and configuration separate from the files produced
by an experiment. Viper records each run's source, runtime, inputs, stages,
measurements, and artifacts.

| Directory | Contents |
| --- | --- |
| `src/rico/` | Numerical models, Viper stages, plans, and commands. |
| `tests/` | Tests of the models and their file and stage boundaries. |
| `tools/` | Migration, inspection, and research utilities. |
| `configs/` | Authored model parameters and prior-source catalogs. |
| `inputs/` | External data and restored input files. |
| `benchmarks/` | Evaluation specifications and benchmark records. |
| `experiments/` | Experiment declarations and Viper runs. |
| `models/` | Model pointers linking configuration, checkpoints, and verification. |
| `docs/` | Explanations, research reports, and presentation files. |
| `archive/` | Historical records, exported runs, and superseded implementations. |
| `.viper/` | Viper's object store, execution workspaces, pointers, and catalog. |

## Experiment outputs

Viper stages write through their declared `context.outputs`. A named stage
output belongs to its producing run:

```text
experiments/<experiment_id>/runs/<variant_id>/<run_id>/
├── resolved.yaml
├── stages/<stage_id>/
├── artifacts/<stage_id>/<output_name>/<relative_path>
└── attempts/<attempt_id>/
```

Checkpoints, prepared arrays, evaluation reports, and diagnostic reports follow
this layout. Later stages consume declared artifact references. An external
file in `inputs/` enters a run as an external input; a verified earlier output
enters through a stored input reference.

Benchmark execution writes its result beside the candidate's `resolved.yaml`
and retains the benchmark index under `benchmarks/<benchmark_id>/runs/`.
Model pointers and prose link to these records rather than copying them into
another result directory.

## Historical records

`archive/exports/` holds exported Viper runs intact. `archive/evidence/`,
`archive/provenance/`, `archive/references/`, and `archive/reports/` retain
historical files with their original bytes. Their embedded paths describe the
source revision or storage revision in which the files were produced. Historical
utilities address their relocated local files directly.

Cloud references preserve the exact paths and hashes sealed by their storage
revision. Relocating a local historical copy does not change that remote
reference or establish a new Viper run.

The root migration's file destinations and hashes are recorded in
[the migration inventory](../archive/migrations/root-layout-20261004.json).
The retired root directories have no redirects or compatibility aliases.

## Documentation

[MIL methods](FAMILY64_NO_CORUM_METHODS.md), [MIL code map](MIL_CODE_MAP.md), and
[Hopfield release](FROZEN_MODEL.md) describe the current models.
[Source archive map](../archive/migrations/ARCHIVE_MAP.json) and
[prior and domain layout](../archive/migrations/PRIORS_DOMAIN_LAYOUT.json)
retain the source cleanup records.

[Research reports](results/) contain explanatory Markdown.
[Presentation files](presentations/) contain the methods notes and PDF exports.
Authored prior-source definitions live in [configs/priors/](../configs/priors/).
