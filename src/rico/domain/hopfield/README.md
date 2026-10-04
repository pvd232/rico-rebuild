# Hopfield model

The current benchmark uses the [asymmetric package](asymmetric/README.md).
Its queries and donor keys have separate feature views.

| Source | Role |
|---|---|
| [asymmetric/](asymmetric/README.md) | Response-key geometry, teacher distributions, retrieval, objectives, and training for the asymmetric benchmark. |
| [model.py](model.py) | HopfieldEncoder, reproducible initialization, and checkpoint serialization. |
| [loading.py](loading.py) | Validate response contracts and load perturbation-aligned arrays. |
| [types.py](types.py) | Typed arrays, configuration models, and score callback contracts. |
| [training.py](training.py) | General Hopfield training and device-capacity calculations. |
| [inference.py](inference.py) | General gene-response readout and configured correction rules. |

[Component stages](../../stages/hopfield/README.md) own artifact production.
[The asymmetric plan](../../plans/asymmetric_hopfield.py) declares the benchmark.
The [model pointer](../../../../models/asymmetric_hopfield.json) identifies the
published checkpoint and its evidence.
