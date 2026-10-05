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
| Query | [query.py](query.py) | Project the 176-coordinate Family64/Interaction112 input into a 128-coordinate retrieval query. |
| Donor retrieval | [retrieval.py](retrieval.py) | Learn query/donor similarity and relative prior weighting; retrieve donor response values. |
| Graph neighborhoods | [graph_neighborhoods.py](graph_neighborhoods.py) | Assemble gene-centered relation edges and response seeds with query and hidden-donor exclusion. |
| Graph encoding | [graph_encoder.py](graph_encoder.py), [graph.py](graph.py), [context.py](context.py) | Encode regulatory evidence, apply relation attention, and project graph context into the query network. |
| Projection constraints | [spectral_constraints.py](spectral_constraints.py) | Bound singular values of regulatory evidence projections. |
| Donor proxies | [inputs.py](inputs.py) | Build and validate Family64-derived graph donor proxies. |
| Gene programs | [programs.py](programs.py), [decoder.py](decoder.py) | Predict program activities and decode responses through the fixed response basis. |
| Objective | [objective.py](../../loss/mil/objective.py), [reconstruction.py](../../loss/mil/reconstruction.py) | Compute predictor and reconstruction losses. |
| Optimization | [optimization.py](optimization.py) | Define optimizer groups and apply parameter constraints. |
| Training | [training.py](training.py), [stopping.py](stopping.py) | Alternate teacher/student updates and select checkpoints using TUNE. |
| Prediction | [inference.py](inference.py) | Assemble queries, retrieve coefficients, and predict each split. |
| Checkpoints | [serialization.py](serialization.py) | Save tensor/data payloads and compute hashes. |

ModelConfig holds model choices; [MILTrainConfig](../../stages/mil/config.py)
holds training and stage settings. Persisted architecture dictionaries describe the current response graph and
direct pooled program readout. Alternative historical architectures are rejected;
the installed package imports no archived implementations.

[Viper stages](../../stages/mil/README.md) declare artifacts and metrics.
[The MIL plan](../../plans/mil.py) connects those artifacts.
The numerical package receives tensors and score/save callbacks.
[The objective metric](../../metrics/mil/measurements.py) measures its tensor-level loss.
