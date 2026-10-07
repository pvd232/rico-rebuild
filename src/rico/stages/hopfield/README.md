# Hopfield Viper stages

These stages expose the asymmetric Hopfield model through declared artifacts.

| Source | Artifact responsibility |
|---|---|
| [config.py](config.py) | Model, training, inference, and evaluation settings. |
| [family.py](family.py) | Select perturbation-aligned Family64 inputs using the declared split. |
| [inputs.py](inputs.py) | Validate and assemble model input tensors. |
| [preparation.py](preparation.py) | Build donor memory, response-key geometry, and teacher targets. |
| [training.py](training.py) | Train the encoder and persist the selected checkpoint. |
| [inference.py](inference.py) | Encode queries, retrieve responses, and write evaluation predictions. |

[The plan](../../plans/asymmetric_hopfield.py) connects the stages.
[The numerical model](../../domain/hopfield/asymmetric/README.md) owns retrieval
and training equations. Historical adapters reside in
[historical conversions](../../../../archive/source/historical_model_inputs_20261006/tools/migrations).
