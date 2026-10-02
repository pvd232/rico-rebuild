"""VIPER stages for fresh frozen-128/32 training from prepared external inputs."""
from pathlib import Path
import json
import numpy as np
import torch
from viper.config import BuildConfig, TrainConfig, EvalConfig, MetricConfig
from viper.stages import StageContext, build, train, eval
from viper.metrics import MetricContext, metric
from rico.domain.frozen128_runtime import train_recipe, infer_recipe, legacy


class Frozen128TrainConfig(TrainConfig):
    seed: int = 123460
    predictor_passes: int = 8
    teacher_initial_epochs: int = 25


def load_file(path: Path) -> Path:
    with path.open('rb') as f:
        f.read(1)
    return path


@build(config=BuildConfig)
def publish_truth(context: StageContext[BuildConfig]) -> None:
    context.outputs['truth'].write_bytes(context.inputs['source'].read_bytes())


@metric(metric_id='frozen128_tune_pd', mode='stateless')
def tune_pd(context: MetricContext[MetricConfig], value: float) -> float:
    return float(value)


@train(config=Frozen128TrainConfig)
def train_frozen128(context: StageContext[Frozen128TrainConfig]) -> None:
    assert context.config.predictor_passes == 8 and context.config.teacher_initial_epochs == 25
    train_recipe(context.inputs, context.outputs, seed=context.config.seed,
        record=lambda value, epoch: context.metrics['frozen128_tune_pd'].record(value=value, epoch=epoch, step=epoch))


@eval(config=EvalConfig)
def evaluate_frozen128(context: StageContext[EvalConfig]) -> None:
    pred, perts, genes = infer_recipe(context.inputs)
    # Consume both independently declared benchmark aliases and check equality.
    assert context.inputs['test'].read_bytes() == context.inputs['scoring_truth'].read_bytes()
    with np.load(context.inputs['scoring_truth']) as truth:
        np.testing.assert_array_equal(perts, truth['perts'].astype(str))
        assert pred.shape == truth['historical'].shape
        for key in ('genes', 'response_gene_ids'):
            if key in truth:
                np.testing.assert_array_equal(genes, truth[key].astype(str))
        np.savez_compressed(context.outputs['predictions'], prediction=pred,
            target=truth['historical'], perts=perts, genes=genes)


@metric(metric_id='frozen128_hold_pd', mode='stateless')
def hold_pd(context: MetricContext[MetricConfig]) -> float:
    with np.load(context.artifacts['predictions']) as z:
        return float(legacy.f.j.r.row_pd(torch.as_tensor(z['prediction']), torch.as_tensor(z['target'])).mean())
