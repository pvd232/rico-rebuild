# MIL source layout

The model is implemented in [src/rico/domain/mil](../src/rico/domain/mil/README.md).
[Viper stages](../src/rico/stages/mil/README.md) declare its artifacts, and
[the MIL plan](../src/rico/plans/mil.py) connects the stages. The publication
command is `python -m rico.commands.publish_mil_benchmark`.

## Numerical ownership

| Package | Responsibility |
|---|---|
| [domain/mil](../src/rico/domain/mil/README.md) | Teacher, query, donor retrieval, regulatory graph, gene programs, decoding, training, and prediction. |
| [loss/mil](../src/rico/loss/mil/objective.py) | Differentiable student, teacher, and reconstruction losses. |
| [metrics/mil](../src/rico/metrics/mil/measurements.py) | Viper's recorded training-objective metric. |
| [metrics/pearson.py](../src/rico/metrics/pearson.py) | Split-level Pearson delta evaluation. |
| [metrics/correlation.py](../src/rico/metrics/correlation.py) | Row-correlation reductions with their model-specific numerical conventions. |

[ModelConfig](../src/rico/domain/mil/config.py) describes the model;
[MILTrainConfig](../src/rico/stages/mil/config.py) describes training.
`train_mil` runs the training stage, and `declare_mil` constructs the complete
plan. The current donor retrieval learns Family64/Interaction112 weighting
before constructing query and donor projections. The response graph uses the
current pooled program readout.

## Inputs and checkpoints

Main Family64 compresses 6,757 annotation columns into 64 coordinates, shared
by teacher, student, and donor proxies. The complete control-state predictor
retains its separate Family64 and CORUM inputs.

Schema-3 checkpoints contain tensors and input data. Restoration constructs
the current model and strictly loads its state dictionary in
[evaluation.py](../src/rico/stages/mil/evaluation.py). Model pointers identify
the adopted checkpoint and its independent confirmation. Historical receipts
remain associated with the source revisions that produced them.

## Hopfield

[domain/hopfield/asymmetric](../src/rico/domain/hopfield/asymmetric/README.md)
owns query/key geometry, teacher probabilities, retrieval, and training.
[loss/hopfield](../src/rico/loss/hopfield/objective.py) owns the differentiable
KL and matched-response MSE objective; [metrics/hopfield](../src/rico/metrics/hopfield/measurements.py)
records that objective for Viper.
