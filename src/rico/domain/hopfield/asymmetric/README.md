# Asymmetric Hopfield retrieval

This package defines retrieval with separate query and donor-key feature views.
The package name identifies that architecture.

| Source | Role |
|---|---|
| [key_geometry.py](key_geometry.py) | Construct response-derived donor-key coordinates from FIT observations. |
| [teacher.py](teacher.py) | Form response-neighborhood teacher probabilities and calibrate entropy. |
| [retrieval.py](retrieval.py) | Construct query/key views and calibrated donor weights. |
| [objective.py](../../../loss/hopfield/objective.py) | Define LossWeights, objective terms, and their weighted sum. |
| [training.py](training.py) | Fit the encoder and select retrieval settings using TUNE. |

[HopfieldEncoder](../model.py) owns the trainable projection.
The [preparation stage](../../../stages/hopfield/preparation.py) supplies donor
memory, key geometry, and teacher targets; the
[training stage](../../../stages/hopfield/training.py) applies the split and
optimization settings. Evaluation receives the selected checkpoint through
[the inference stage](../../../stages/hopfield/inference.py).
