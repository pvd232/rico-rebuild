# Current MIL model

The selected recipe is [`configs/shared_program_modern_baseline.json`](../configs/shared_program_modern_baseline.json).
Its selected result is HOLD Pearson Δ **0.6230215662**, seed 123464, with
TUNE **0.6643030115**. Main Family64 is a FIT-only ridge representation of
6,757 HGNC/GO/UniProt annotation columns. Teacher, student, and canonical
proxies share its 64-dimensional output. The complete control-state branch
retains its previous Family64, predictor weights, probabilities, and shifts.
See [methods](FAMILY64_NO_CORUM_METHODS.md), [model pointer](../models/direct_mil.json),
and [publication evidence](../archive/reports/family64_no_corum_publication/verification.json).

## Read the model in this order

All paths below are under `src/rico/domain/mil/`, following the
Hopfield package's separation of model, inference, loading, and training.

| File | Responsibility |
|---|---|
| `config.py` | Serializable architecture choices; historical options remain explicit |
| `inputs.py` | Validate prepared input hashes and axes; assemble training/inference environments |
| `model.py` | Construct and calibrate the predictor |
| `query.py` | Project the 176D student identity to retrieval queries |
| `graph.py, graph_encoder.py, graph_neighborhoods.py, context.py` | Response graph encoding, query neighborhoods, and gene context |
| `retrieval.py` | Donor similarity and biological-prior weighting |
| `spectral_constraints.py` | Regulatory projection bounds and diagnostics |
| `proxies.py` | Refresh canonical donor proxies without changing graph topology |
| `programs.py`, `decoder.py` | Process activities and fixed-response-basis decoding |
| `inference.py` | Query preparation, coefficient retrieval, split predictions |
| `teacher.py` | Cell-bag teacher and teacher losses |
| `objective.py`, `reconstruction.py` | Predictor loss terms and variable-projection reconstruction |
| `optimization.py` | Optimizer groups, parameter coverage, model constraints |
| `training.py`, `stopping.py` | Alternating training, TUNE selection, stopping |
| `serialization.py` | Deterministic tensor serialization and hashes |
| `runtime.py` | Prepared environment; lazy dispatch only for explicitly selected archived encoders |
| `archive/` | Rejected biological encoders, annotation branches, and process ablations |

The MIL package owns donor retrieval, graph neighborhoods, relation attention,
and spectral constraints. The shared graph definitions remain under
src/rico/domain in typed_regulatory_response_graph.py, regulatory_response_graph.py,
joint_response_graph.py, and ag_context_route.py. Matched-control response targets
are defined in src/rico/domain/matched_control_residuals.py.

## Viper boundaries

| Layer | Code | Owns |
|---|---|---|
| Annotation preparation | `src/rico/priors/modern_annotations.py`, `supervised_family.py`; `tools/prepare_family64_no_corum.py` | Canonical identities, annotation incidence, FIT-only projections, prepared data |
| Numerical domain | `src/rico/domain/mil/` | Tensor operations; training accepts score/save callbacks |
| Component stages | `src/rico/stages/mil/` | Declared input/output files, configs, checkpoint/resume serialization, metric reporting |
| Metrics | `src/rico/metrics/pearson_delta.py`, `mil_objective.py` | Canonical scores and objective reporting |
| Experiment declaration | `src/rico/plans/mil.py` | Viper plan, data roles, runtime, exact benchmark comparator |
| MIL certification and publication | `src/rico/commands/certify_mil.py`, `src/rico/commands/publish_mil_benchmark.py` | Recompute scores from saved predictions and publish the benchmark. |

The numerical model does not import Viper or an experiment runner. Training sees
FIT and TUNE; the evaluation stage owns HOLD. Cloud upload and retention belong
to orchestration, not model forward passes or optimizer steps.

## Run the current recipe

With the declared CUDA environment and authenticated prepared inputs available:

```bash
python -m rico.commands.publish_mil_benchmark \
  --sources configs/inputs/mil.json \
  --config configs/shared_program_modern_baseline.json \
  --experiment-id family64_no_corum_publication
```

This runs training and Viper confirmation. Use a new experiment ID for a new
source commit; historical verification receipts remain tied to their original
source, inputs, and checkpoints.

## Archives and compatibility

[`ARCHIVE_MAP.json`](../archive/migrations/ARCHIVE_MAP.json) lists each old file and its new location.
Superseded MIL source lives in `archive/` next to its former directory. Imports
and executable workflow references follow the moves. Hopfield and shared input
infrastructure keep their existing public paths.

The established `mil.model` import surface still re-exports inference
and optimization helpers. State-dict keys, tensor shapes, recipe fields, stage
names, and numerical equations are unchanged. Historical branch constructors
are loaded only when their architecture is selected. Frozen historical drivers
with source-hash guards must be reproduced at their recorded Git commit; those
guards and historical provenance records are not rewritten to bless new bytes.

Legacy unrotated/cluster64 and graph-experiment source, tools, tests, and workflows
are retained in adjacent `archive/` directories. Current test discovery excludes
archived tests; GitHub Actions reads active workflows from its top-level directory.

Top-level stage ownership is recorded in [STAGE_LAYOUT.json](../STAGE_LAYOUT.json): atlas, response-panel,
identifier, and current MIL stages remain active. Historical control/response
reconstruction and Core83/Response40 Hopfield stages are in `stages/archive/`.

Prior and domain ownership is recorded in [PRIORS_DOMAIN_LAYOUT.json](../archive/migrations/PRIORS_DOMAIN_LAYOUT.json), including
the retained modules' direct callers. The unused Family64 MLP, graph-diffusion
and curated-GRN builders, cluster64 descriptor, and response-coordinate fitter
live in adjacent archives with their historical execution chains. Modern
annotation fitting, the control predictor, shared source readers, and the
Hopfield target-loading dependencies retain their existing paths.

The complete MIL and selected Hopfield artifact graphs, stage ownership, data roles,
and execution commands are documented in [Viper model pipelines](VIPER_MODEL_PIPELINES.md).
