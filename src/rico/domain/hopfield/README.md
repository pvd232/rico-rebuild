# Hopfield model

This package implements asymmetric response retrieval. Family64 describes each
query; response-derived keys describe the FIT donors. Their shared encoder
produces normalized embeddings whose similarities weight donor responses.

| Source | Role |
|---|---|
| [model.py](model.py) | Encoder and deterministic initialization. |
| [asymmetric/key_geometry.py](asymmetric/key_geometry.py) | FIT response-key geometry. |
| [asymmetric/teacher.py](asymmetric/teacher.py) | Response teacher and entropy calibration. |
| [asymmetric/objectives.py](asymmetric/objectives.py) | FIT donor KL and matched-response MSE. |
| [asymmetric/retrieval.py](asymmetric/retrieval.py) | Query/donor views and prediction weights. |
| [asymmetric/training.py](asymmetric/training.py) | FIT optimization and TUNE checkpoint/policy selection. |

[Stages](../../stages/hopfield/README.md) own artifacts and file access.
[The plan](../../plans/asymmetric_hopfield.py) connects them.
[Metrics](../../metrics/hopfield/objective.py) report training loss and selection.
[The model pointer](../../../../models/asymmetric_hopfield.json) identifies the
adopted release. Earlier generic implementations are stored outside the installed
package in [archive/source](../../../../archive/source/model_packages_20261004/).
