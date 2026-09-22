from __future__ import annotations

import numpy as np

from rico.domain.ctrl19_holdout import Ctrl19HoldoutConfig, _cluster_targets


def test_cluster_targets_fit_kmeans_on_fit_cells_only() -> None:
    fit = np.asarray(
        [
            [0.0, 0.0],
            [0.1, 0.1],
            [10.0, 10.0],
            [10.1, 10.1],
        ],
        dtype=np.float32,
    )
    tune = np.asarray(
        [
            [100.0, 100.0],
            [101.0, 101.0],
        ],
        dtype=np.float32,
    )
    config = Ctrl19HoldoutConfig(
        clusters=2,
        cluster_whitening=False,
        target_smoothing=0.0,
        seed=0,
    )

    _target_fit, target_tune, decoder, fitted = _cluster_targets(fit, tune, config)

    assert float(decoder.max()) < 11.0
    high_fit_cluster = int(np.argmax(decoder.mean(axis=1)))
    np.testing.assert_array_equal(
        fitted["cluster_labels_tune"],
        np.full(tune.shape[0], high_fit_cluster, dtype=np.int64),
    )
    np.testing.assert_array_equal(
        target_tune.argmax(axis=1),
        np.full(tune.shape[0], high_fit_cluster, dtype=np.int64),
    )
