from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rico.domain.control import (
    ControlPredictorConfig,
    _cluster_targets,
    build_control_prediction,
)
from rico.domain.control_programs import write_deterministic_npz
from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.response_targets import _load_descriptors
from rico.hashing import typed_array_sha256
from tests.stage_inputs import LocalInput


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
    config = ControlPredictorConfig(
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


def test_interleaved_cells_follow_split_order_and_predict_hold(tmp_path: Path) -> None:
    """HOLD has gene features but no measured cells. Decode its predicted mixture."""
    state = tmp_path / "state.npz"
    np.savez(
        state,
        coefficients=np.array([[2, 0], [9, 1], [4, 0], [6, 2]], np.float32),
        perturbation_labels=["A", "B", "A", "C"],
        split_labels=["fit", "tune", "fit", "fit"],
    )
    splits = PerturbationSplitOrder(fit=("C", "A"), tune=("B",), hold=("H",))
    order = tmp_path / "splits.json"
    order.write_text(splits.model_dump_json())
    family = tmp_path / "family.npz"
    np.savez(
        family,
        perts_fit=splits.fit,
        perts_tune=splits.tune,
        perts_hold=splits.hold,
        family_fit=np.eye(2, 64, dtype=np.float32),
        family_tune=np.ones((1, 64), np.float32),
        family_hold_proxy=np.zeros((1, 64), np.float32),
    )
    result = build_control_prediction(
        control_state=LocalInput(state),
        perturbation_splits=LocalInput(order),
        family=LocalInput(family),
        config=ControlPredictorConfig(clusters=2, epochs=2, hidden_width=8),
    )
    assert result.metadata.method == "fit_only_distribution_mlp"
    assert result.metadata.clusters == 2
    rows = result.arrays
    np.testing.assert_array_equal(rows["control_fit"], [[6, 2], [3, 0]])
    np.testing.assert_array_equal(rows["control_tune"], [[9, 1]])
    np.testing.assert_allclose(
        rows["control_hold"], rows["cluster_probability_hold"] @ rows["cluster_decoder"]
    )

    # A saved run names the three coefficient matrices after the original bank.
    saved = dict(rows)
    for split in ("fit", "tune", "hold"):
        saved[f"ctrl19_{split}"] = saved.pop(f"control_{split}")
    write_deterministic_npz(tmp_path / "old.npz", **saved)
    metadata = result.metadata.model_dump(mode="json")
    metadata.update(
        method="fit_only_k64_distribution_mlp",
        query_source="family64",
        array_sha256={name: typed_array_sha256(value) for name, value in saved.items()},
    )
    (tmp_path / "old.json").write_text(json.dumps(metadata))
    recovered = _load_descriptors(tmp_path / "old.npz", tmp_path / "old.json", splits)
    np.testing.assert_array_equal(recovered.hold, rows["control_hold"])
