# MIL Viper stages

Each stage declares its input and output artifacts and delegates tensor
operations to [the MIL model](../../domain/mil/README.md).

| Source | Artifact responsibility |
|---|---|
| [config.py](config.py) | Training and evaluation settings. |
| [data.py](data.py) | Evaluation split membership and scoring truth. |
| [preparation.py](preparation.py) | Annotation memberships, Family64 projection, and canonical proxy geometry. |
| [components.py](components.py) | Validate and merge response/control component artifacts into dependency state. |
| [teacher.py](teacher.py) | Cell-teacher checkpoint and predictions. |
| [response.py](response.py) | Response memory, coordinate targets, anchors, and graph seeds. |
| [control.py](control.py) | Frozen control predictions, shifts, and control Family64. |
| [training.py](training.py) | Complete MIL checkpoint, resume state, selection predictions, and objective measurements. |
| [evaluation.py](evaluation.py) | Strict checkpoint restoration and split-aligned predictions. |

[The MIL plan](../../plans/mil.py) declares dependencies and split roles.
[Objective metrics](../../metrics/mil/measurements.py) and
[Pearson delta](../../metrics/pearson_delta.py) own metric computation.
