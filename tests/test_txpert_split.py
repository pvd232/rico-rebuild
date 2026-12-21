"""Check that the split-only rerun excludes omitted responses and retains graph context."""

from pathlib import Path

import numpy as np

from rico.domain.control_state import PerturbationSplitOrder
from tools.run_txpert_split import (
    query_partition,
    restrict_control,
    restrict_populations,
)


def test_txpert_partition_keeps_only_released_training_genes() -> None:
    """Retain exact validation/test order and expose extra genes only as unscored queries."""
    root = Path(__file__).resolve().parents[1]
    released = PerturbationSplitOrder.model_validate_json(
        (root / "configs/inputs/txpert_partition.json").read_bytes()
    )
    current = PerturbationSplitOrder.model_validate_json(
        (root / "configs/inputs/model_partition.json").read_bytes()
    )
    queries, omitted = query_partition(released, current)
    assert (len(released.fit), len(released.tune), len(released.hold)) == (733, 82, 272)
    assert queries.fit == released.fit
    assert queries.tune == released.tune == current.tune
    assert queries.hold[:272] == released.hold == current.hold
    assert len(omitted) == 970
    assert set(omitted).isdisjoint(released.fit + released.tune + released.hold)
    assert set(queries.fit + queries.tune + queries.hold) == set(
        current.fit + current.tune + current.hold
    )


def test_split_reuses_values_but_excludes_omitted_cells_from_fit(
    tmp_path: Path,
) -> None:
    """Select requested mean rows and mark every omitted cell as context."""
    partitions = PerturbationSplitOrder(fit=("B", "A"), tune=("T",), hold=("H",))
    source = tmp_path / "source.npz"
    values = np.arange(12, dtype=np.float32).reshape(4, 3)
    np.savez(
        source,
        perturbation_labels=np.asarray(["A", "B", "X", "T"]),
        residuals=values,
        global_control_truth=values + 2,
        split_labels=np.asarray(["fit", "fit", "fit", "tune"]),
        residual_cell_perturbation_labels=np.asarray(["A", "B", "X", "A"]),
        residual_cell_split_labels=np.full(4, "fit"),
        response_gene_ids=np.asarray(["g1", "g2", "g3"]),
    )
    destination = tmp_path / "restricted.npz"
    restrict_populations(source, destination, partitions)
    with np.load(destination) as observed:
        np.testing.assert_array_equal(observed["residuals"], values[[1, 0, 3]])
        np.testing.assert_array_equal(
            observed["global_control_truth"], (values + 2)[[1, 0, 3]]
        )
        assert observed["residual_cell_perturbation_labels"].tolist() == [
            "A",
            "B",
            "X",
            "A",
        ]
        assert observed["residual_cell_split_labels"].tolist() == [
            "fit",
            "fit",
            "context",
            "fit",
        ]
    control = tmp_path / "control.npz"
    np.savez(
        control,
        perturbation_labels=np.asarray(["A", "X", "T", "ctrl"]),
        split_labels=np.asarray(["fit", "fit", "tune", "control"]),
        coefficients=values,
    )
    restricted = tmp_path / "control_restricted.npz"
    restrict_control(control, restricted, partitions.fit)
    with np.load(restricted) as observed:
        np.testing.assert_array_equal(observed["coefficients"], values)
        assert observed["split_labels"].tolist() == [
            "fit",
            "context",
            "tune",
            "control",
        ]


def test_direct_training_uses_mil_update_settings() -> None:
    """The direct fit and the VIPER stage share the paper's training recipe."""
    from rico.stages.mil.config import MILTrainConfig
    from rico.stages.mil.training import training_recipe

    config = MILTrainConfig.model_validate(
        {"teacher_refresh_epochs": 2, "predictor": {"learning_rate": 0.002}}
    )
    recipe = training_recipe(config)
    assert recipe.teacher_refresh_epochs == 2
    assert recipe.predictor.learning_rate == 0.002
