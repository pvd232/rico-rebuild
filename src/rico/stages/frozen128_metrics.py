"""Standalone metric implementations for isolated VIPER recomputation workers."""
import numpy as np
import torch
from viper.config import MetricConfig
from viper.metrics import MetricContext, metric


@metric(metric_id='frozen128_tune_pd', mode='stateless')
def tune_pd(context: MetricContext[MetricConfig], value: float) -> float:
    return float(value)


@metric(metric_id='frozen128_hold_pd', mode='stateless')
def hold_pd(context: MetricContext[MetricConfig]) -> float:
    with np.load(context.artifacts['predictions']) as z:
        p, y = torch.as_tensor(z['prediction']), torch.as_tensor(z['target'])
        p = p-p.mean(1, keepdim=True)
        y = y-y.mean(1, keepdim=True)
        return float(((p*y).sum(1)/(p.norm(dim=1)*y.norm(dim=1)+1e-8)).mean())
