# MIL package layout

The active model source is in `src/rico/domain/mil/`. Component stages are in
`src/rico/stages/mil/`; `src/rico/plans/mil.py` declares the artifact graph.
The publication command is `python -m rico.commands.publish_mil_benchmark`.
The objective metric is implemented in `src/rico/metrics/mil_objective.py`.

The public training configuration is `MILTrainConfig`, the training stage is
`train_mil`, and the complete plan constructor is `declare_mil`.
Model components remain separated into teacher, query, graph, programs,
decoder, objectives, optimization, training and inference modules.

Stored stage IDs, metric IDs, tensor keys and published receipt paths remain
stable. Historical run source is pinned by its recorded Git revision.

## Component names

The following names are implemented in the current source tree.

| Previous module | Current module | Entity |
|---|---|---|
| balanced_identity_metric.py, direct_identity_metric.py | [mil/retrieval.py](../src/rico/domain/mil/retrieval.py) | DonorRetrieval retrieves response values using shared query/donor similarity; PriorWeightedDonorRetrieval learns the Family64/Interaction112 weighting. |
| regulatory_gain_control.py | [mil/spectral_constraints.py](../src/rico/domain/mil/spectral_constraints.py) | Projection functions bound the singular values of the graph's regulatory evidence maps. |
| resident_regulatory_graph.py | [mil/graph_neighborhoods.py](../src/rico/domain/mil/graph_neighborhoods.py) | RegulatoryNeighborhoods assembles gene-centered neighborhoods, relation edges, and donor seeds from an explicit constructor. |
| resident_regulatory_graph.py | [mil/graph_encoder.py](../src/rico/domain/mil/graph_encoder.py) | RegulatoryGraphEncoder encodes regulatory evidence and applies relation attention to query neighborhoods. |
| transport_residuals.py | [matched_control_residuals.py](../src/rico/domain/matched_control_residuals.py) | MatchedControlResiduals contains treated expression minus transport-matched control expression. |

Example from model construction:

    from rico.domain.mil.retrieval import PriorWeightedDonorRetrieval

    model = PriorWeightedDonorRetrieval(base, mode="pre", gram_coefficient=0.1)

The previous metric names concealed donor retrieval and could be mistaken for
evaluation scores. The previous graph name described device placement. Gain
control omitted the enforced spectral bound. Transport residuals omitted the
treated-cell/control relationship.

## Propagation and compatibility

Imports, constructors, method calls, active tools, tests, and model guides use
the new names. The [path map](../archive/migrations/mil-package-paths-20261004.json)
records each move and public symbol rename. The earlier
[ownership inventory](../archive/migrations/PRIORS_DOMAIN_LAYOUT.json) is a
snapshot at its recorded basis commit.

Python module and class names have changed. Tensor names, architecture fields,
graph dictionary keys, stored stage IDs, metric IDs, recipe values, and model
pointers retain their existing meanings and values. Schema-3 MIL checkpoints
contain tensors and data; restoration constructs the model and strictly loads
its state dictionary in [evaluation.py](../src/rico/stages/mil/evaluation.py).
Historical source and receipts remain associated with their recorded revisions.

## Model settings and Hopfield ownership

[ModelConfig](../src/rico/domain/mil/config.py) defines MIL model choices and
validates component compatibility. Its persisted architecture fields retain
their existing names. The previous Architecture symbol and architecture.py
module now map to ModelConfig and config.py.

[hopfield/asymmetric](../src/rico/domain/hopfield/asymmetric/README.md) contains
the query/key architecture, teacher probabilities, retrieval objective, and
training equations. The previous selected directory described a benchmark
selection outcome; asymmetric identifies the model relationship.

## Review evidence

The [structural review](../archive/reports/mil_nomenclature/structural_review.json)
compares executable definitions with the starting commit. The graph constructor
now initializes the source graph fields explicitly. The
[targeted tests](../archive/reports/mil_nomenclature/tests.txt) cover graph outputs,
gradients, donor exclusion, input contracts, objectives, and checkpoint handling:
59 passed.

The [checkpoint replay](../archive/reports/mil_nomenclature/checkpoint_replay.json)
restored the published MIL checkpoint and reproduced all 272 by 5,000 HOLD
prediction values exactly. HOLD Pearson delta remains 0.6230215662130288.
Model pointers and recipe values are unchanged.

Both active static checks fail on existing findings. The complete
[scope and counts](../archive/reports/mil_nomenclature/active_static_checks.json)
and [rename-normalized comparison](../archive/reports/mil_nomenclature/active_regressions.json)
are retained alongside compressed full reports. Across 298 active Python files,
Ruff reports 3,643 findings versus 3,654 at the starting commit; Pyrefly reports
2,989 errors versus 3,008. The normalized diagnostic comparison adds zero findings.

The subsequent [archive checks](../archive/reports/mil_nomenclature/archive_static_checks.json)
cover 420 archived Python files: 14,133 Ruff findings and 5,874 Pyrefly errors.
Together the two scopes cover all 718 repository Python files.
[Source byte hashes](../archive/reports/mil_nomenclature/source_files_sha256.json)
identify the checked files. Archived scripts retain historical import paths;
their reports include unavailable historical dependencies.
