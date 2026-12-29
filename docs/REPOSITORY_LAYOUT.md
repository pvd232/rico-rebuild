# Repository layout

RICO keeps authored inputs and configuration separate from the files produced
by an experiment. Viper records each run's source, runtime, inputs, stages,
measurements, and artifacts.

| Directory | Contents |
| --- | --- |
| `src/rico/` | Numerical models, Viper stages, plans, and commands. |
| [`src/rico/experiments/`](../src/rico/experiments/README.md) | Scientific designs for the shared VIPER runner and existing study launchers. |
| `tests/` | Tests of the models and their file and stage boundaries. |
| `tools/` | Migration, inspection, and research utilities. |
| `configs/` | Authored model parameters and prior-source catalogs. |
| `inputs/` | External data and restored input files. |
| `benchmarks/` | Current model index and active evaluation specifications. Historical declarations live under `archive/benchmarks/`. |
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

The [historical GitHub Actions workflows](https://github.com/pvd232/rico-rebuild/tree/ae5d50654e1b5ca63369c7b0892a8f9dee72226f/.github/workflows) remain in Git history. Current experiments use Viper.

The [September Viper export](https://github.com/pvd232/rico-rebuild/tree/9c6005a6ad5e0b29338f0511b8af085a5677dc14/archive/exports) remains intact at its pinned Git revision, outside the current checkout. `archive/evidence/`,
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
The [STRING112 cleanup inventory](../archive/migrations/string112-freeze-cleanup-20261006.json)
records byte-identical moves of retired model configurations and benchmark
declarations. Superseded model implementations remain under `archive/source/`;
completed experiment source snapshots and execution records retain their locations.

## Documentation

[Current methods](ORIGINAL_SOURCE_MODELS.md) and the
[input inventory](MODEL_INPUT_INVENTORY.md) describe the frozen models. Earlier
MIL methods, code maps and Hopfield releases remain historical documentation.
[Source archive map](../archive/migrations/ARCHIVE_MAP.json) and
[prior and domain layout](../archive/migrations/PRIORS_DOMAIN_LAYOUT.json)
retain the source cleanup records.

[Research reports](results/) contain explanatory Markdown.
[Presentation files](presentations/) contain the methods notes and PDF exports.
Authored prior-source definitions live in [configs/priors/](../configs/priors/).
