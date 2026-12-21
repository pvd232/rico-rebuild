"""Score the initial MIL teacher on the FIT response coordinates it reconstructs."""

import numpy as np
from viper.metrics import metric


@metric(metric_id="reconstruction_mse")
def reconstruction_mse(prediction: np.ndarray, target: np.ndarray) -> float:
    """Average squared error over FIT perturbations and standardized coordinates."""
    if prediction.shape != target.shape or prediction.ndim != 2 or not prediction.size:
        raise ValueError("Expected aligned, nonempty reconstruction matrices")
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("Reconstruction values must be finite")
    return float(
        np.square(prediction.astype(np.float64) - target.astype(np.float64)).mean()
    )
