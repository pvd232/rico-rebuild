"""Verify response-source ancestry and the adopted perturbation partition."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from viper.artifacts import StageArtifactRef
from viper.authoring import BuildSpecDraft, run_artifact
from viper.references import GcsFileRef, ResolvedRunRef
from viper.stages import StageContext

from rico.config import ControlStateProjectionConfig
from rico.domain.control_state import PerturbationSplitOrder
from rico.plans.response_sources import declare_response_source_pipeline
from rico.stages.response_sources import ResponseSplitConfig, perturbation_splits


def test_response_sources_keep_bank_and_raw_atlas_ancestry() -> None:
    """Reuse the original control measurement while rebuilding the selected cell responses."""
    producer = ResolvedRunRef(
        sha256="a" * 64,
        bytes=1000,
        stored_at=GcsFileRef(
            bucket="source-test",
            prefix="viper",
            owner="owner",
            workspace="rico",
            revision="b" * 64,
            path="experiments/source/runs/canonical/measurement/resolved.yaml",
        ),
    )
    sources = {
        name: run_artifact(
            producer,
            StageArtifactRef(stage_id="source_measurement", artifact_name=name),
            path=f"inputs/source/{name}",
            data_role="training",
        )
        for name in (
            "raw_atlas",
            "slim_atlas",
            "control_program_bank",
            "control_program_bank_metadata",
            "response_program_panel",
        )
    }
    partitions = PerturbationSplitOrder(fit=("A",), tune=("B",), hold=("C",))
    stages = declare_response_source_pipeline(**sources, partitions=partitions)
    assert tuple(stages) == (
        "build_perturbation_splits",
        "build_control_state_projection",
        "build_response_populations",
        "fit_response_geometry",
    )
    for producer in stages.values():
        assert isinstance(producer.spec, BuildSpecDraft)
        assert producer.spec.input_roots == "download"
        assert producer.spec.reuse == "verified"
    projection = stages["build_control_state_projection"]
    assert isinstance(projection.spec, BuildSpecDraft)
    assert isinstance(projection.spec.config, ControlStateProjectionConfig)
    assert projection.spec.config.max_iterations == 1500
    assert (
        projection.spec.inputs["control_program_bank"]
        == sources["control_program_bank"]
    )
    assert (
        projection.spec.inputs["control_program_bank_metadata"]
        == sources["control_program_bank_metadata"]
    )
    assert (
        projection.spec.inputs["perturbation_splits"]
        == stages["build_perturbation_splits"].outputs["perturbation_splits"]
    )
    responses = stages["build_response_populations"]
    assert responses.spec.inputs["control_state"] == projection.outputs["control_state"]
    assert responses.spec.outputs["mil_cell_residuals"].data_role == "validation"
    assert "hold_truth" not in responses.spec.inputs
    assert (
        responses.spec.inputs["response_program_panel"]
        == sources["response_program_panel"]
    )
    assert "matched_control_residuals" not in responses.spec.inputs
    for stage_id in (
        "build_response_populations",
        "fit_response_geometry",
    ):
        assert all(
            output.data_role == "validation"
            for output in stages[stage_id].spec.outputs.values()
        )


@pytest.mark.parametrize("missing", (False, True))
def test_partition_materialization_checks_atlas_membership(
    tmp_path: Path, missing: bool
) -> None:
    """Preserve row order and reject a declared perturbation absent from source cells."""
    atlas_path = tmp_path / "atlas.h5ad"
    atlas = ad.AnnData(
        X=np.ones((4, 2), dtype=np.float32),
        obs=pd.DataFrame(
            {"gene": ["non-targeting", "A", "B", "C"]},
            index=pd.Index(["ctrl", "fit", "tune", "hold"]),
        ),
    )
    atlas.write_h5ad(atlas_path)
    partitions = PerturbationSplitOrder(
        fit=("A",), tune=("B",), hold=("absent" if missing else "C",)
    )
    destination = tmp_path / "partition.json"
    context = cast(
        StageContext[ResponseSplitConfig],
        SimpleNamespace(
            inputs={"slim_atlas": atlas_path},
            outputs={"perturbation_splits": destination},
            config=ResponseSplitConfig(partitions=partitions),
        ),
    )
    if missing:
        with pytest.raises(ValueError, match="absent from atlas"):
            perturbation_splits(context)
        assert not destination.exists()
    else:
        perturbation_splits(context)
        assert (
            PerturbationSplitOrder.model_validate_json(destination.read_bytes())
            == partitions
        )
