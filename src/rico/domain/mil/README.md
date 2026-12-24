# MIL model

This package implements multiple-instance response prediction. Cell-level bags
supervise the teacher; the student predicts perturbation responses through
donor retrieval, a heterogeneous response graph, and gene-program decoding.

Start with [model.py](model.py), which constructs the predictor, and
[config.py](config.py), which defines ModelConfig and component compatibility.

| Component | Source | Role |
|---|---|---|
| Prepared inputs | [inputs.py](inputs.py) | Validate input hashes and axes; assemble split-specific tensors and graph neighborhoods. |
| Cell teacher | [teacher.py](teacher.py) | Learn response coordinates from cell bags. |
| Query | [query.py](query.py) | Project the family and interaction features into a retrieval query. |
| Donor retrieval | [retrieval.py](retrieval.py) | Learn query/donor similarity and relative prior weighting; retrieve donor response values. |
| Graph neighborhoods | [graph_neighborhoods.py](graph_neighborhoods.py) | Assemble gene-centered relation edges and response seeds with query and hidden-donor exclusion. |
| Graph encoding | [graph_encoder.py](graph_encoder.py), [graph.py](graph.py), [context.py](context.py) | Encode regulatory evidence, apply relation attention, and project graph context into the query network. |
| Projection constraints | [spectral_constraints.py](spectral_constraints.py) | Bound singular values of regulatory evidence projections. |
| Donor proxies | [inputs.py](inputs.py) | Build and validate Family-derived graph donor proxies. |
| Gene programs | [programs.py](programs.py), [decoder.py](decoder.py) | Predict program activities and decode responses through the fixed response basis. |
| Objective | [objective.py](../../loss/mil/objective.py), [reconstruction.py](../../loss/mil/reconstruction.py) | Compute predictor and reconstruction losses. |
| Optimization | [optimization.py](optimization.py) | Define optimizer groups and apply parameter constraints. |
| Training | [training.py](training.py), [stopping.py](stopping.py) | Alternate teacher/student updates and select checkpoints using TUNE. |
| Prediction | [inference.py](inference.py) | Assemble queries, retrieve coefficients, and predict each split. |
| Checkpoints | [serialization.py](serialization.py) | Save tensor/data payloads and compute hashes. |

ModelConfig holds model choices; [MILTrainConfig](../../stages/mil/config.py)
holds training and stage settings. Persisted architecture dictionaries describe the current response graph and
direct pooled program readout. The existing default is one pooled process field
with fixed global gain. Select P7 explicitly with `program_fields=6` in
`MILTrainConfig` or `ModelConfig`. Its six source fields (Reactome, CORUM,
MitoPath, functional, machinery and RNA) each normalize their own pooled
activities and learn independent role effects and rank-32 response factors.
The decoder retains one signed global gain budget. `program_routing="fixed"`
is the default; `"relative"` redistributes that budget per query and starts
at the fixed route. `"historical_sigmoid"` exists for component-level replay
of the old gate, not as a recommended production configuration.

P7 consumes a declared six-source process graph, not an implicit local file.
The existing MIL source assembly uses its `process` artifact, checks HGNC
row identity and binds all input digests in the prepared input manifest.
See [the original prior check-in](../../../../experiments/p7_prior_checkin/README.md)
for the exact P74 graph and its lineage. `process_interventions` in
[process_diagnostics.py](process_diagnostics.py) reports fieldwise zeroing
and the fixed-routing counterfactual without changing model state.

The archived P7 strings also changed an experimental G projection and trainer.
The normal source implementation does not import, mutate or replay that
generator. Its fields, role parameters, rank factors and historical gate
shapes match the six-source components; exact historical *full-model* parity
requires replay with the original frozen G trainer and inputs. The native
P7 configuration uses the current MIL training path. The installed package
imports no archived implementations.

[Viper stages](../../stages/mil/README.md) declare artifacts and metrics.
[The MIL plan](../../plans/mil.py) connects those artifacts.
The numerical package receives tensors and score/save callbacks.
[The objective metric](../../metrics/mil/measurements.py) measures its tensor-level loss.

## Identity and causal process ablation

The fixed P7 configuration can preserve each process identity instead of
pooling equivalent states: `process_representation="identity"`. The six
source blocks, per-block normalization, rank-32 factors and shared global
gain budget are unchanged. The identity baseline has `propagation_depth=0`.

For explicit GO-CAM activity-level state IDs (prefix `v2:functional:gocam:`),
a declared process artifact may provide aligned one-dimensional arrays
`edge_source`, `edge_target`, `edge_relation`, `edge_sign` and
`edge_witness`. Only directly signed RO_0002629 and RO_0002630 are used as
positive/negative edges. Unsigned causal precedence, provides-input and
other relationships are retained as unsigned inventory, not interpreted
as signed regulation. Duplicate directed edges do not multiply influence;
contradictory signed edges are rejected. Incoming absolute weight is
normalized to one. No reverse edges are added. A finite depth-two residual
uses `s + αAs + α²A²s` with fixed `α=0.5`; empty active edges reproduce
the identity baseline exactly.

Run each matched arm using the standard native training and evaluation
declaration:

```sh
python -m rico.experiments.p7_process_ablation grouped --model-inputs MODEL_INPUTS --graph-sha256 GRAPH_SHA256
python -m rico.experiments.p7_process_ablation identity --model-inputs MODEL_INPUTS --graph-sha256 GRAPH_SHA256
python -m rico.experiments.p7_process_ablation causal --model-inputs MODEL_INPUTS --graph-sha256 GRAPH_SHA256
```

Use the exact same prepared input pointer mapping and graph digest for all
three workers; the launcher rejects a mismatched manifest. Seed 123465,
fixed routing, 8 minimum predictor passes, patience 5, 32 maximum, and
TUNE-only checkpoint selection are fixed. HOLD is opened by the separate
native evaluation stage after checkpoint selection. The training TUNE
metric uses its existing raw predictor convention. The selected worker
replay writes only unscored HOLD predictions using the adjusted residual
convention; HOLD outcomes are opened on a separate CPU scorer. No second
training run is launched by this ablation. The grouped arm on an augmented
GO-CAM graph is a matched new reference, not a claim of historical P74 parity.
