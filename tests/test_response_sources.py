"""Verify response-source ancestry and the adopted perturbation partition."""

from pathlib import Path
from unittest.mock import Mock, patch

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from viper.artifact_values import ArtifactPointer, StageArtifactRef
from viper.authoring import ComputationDraft, input
from viper.roles import DataRole
from viper.stages import StageContext

from rico.commands import (
    rebuild_models,
    reconstruct,
)
from rico.config import ControlStateProjectionConfig
from rico.data.fast_h5ad import FastH5ADLoader
from rico.domain.control_state import PerturbationSplitOrder, _select_cells
from rico.hashing import ordered_strings_sha256
from rico.plans.model_inputs import read_references, write_references
from rico.plans.response_sources import (
    declare_response_population_pipeline,
    declare_response_source_pipeline,
)
from rico.stages.response_sources import ResponseSplitConfig, perturbation_splits
from tests.stage_inputs import LocalInput


def test_response_sources_keep_bank_and_raw_atlas_ancestry() -> None:
    """Reuse the original control measurement while rebuilding the selected cell responses."""
    sources = {
        name: input(name, path=f"inputs/source/{name}", data_role=DataRole.TRAIN)
        for name in (
            "raw_atlas",
            "slim_atlas",
            "control_program_bank",
            "control_program_bank_metadata",
            "response_program_panel",
        )
    }
    partitions = PerturbationSplitOrder(fit=("A",), tune=("B",), hold=("C",))
    stages = declare_response_source_pipeline(
        raw_atlas=sources["raw_atlas"],
        slim_atlas=sources["slim_atlas"],
        control_program_bank=sources["control_program_bank"],
        control_program_bank_metadata=sources["control_program_bank_metadata"],
        response_program_panel=sources["response_program_panel"],
        partitions=partitions,
    )
    assert tuple(stages) == (
        "build_perturbation_splits",
        "build_control_state_projection",
        "build_response_populations",
        "fit_response_geometry",
        "build_benchmark_truth",
    )
    assert all(
        item.data_role == DataRole.BENCHMARK
        for item in stages["build_benchmark_truth"].spec.outputs.values()
    )
    for producer in stages.values():
        assert isinstance(producer.spec, ComputationDraft)
        assert producer.spec.input_roots == "download"
        assert producer.spec.reuse == "verified"
    projection = stages["build_control_state_projection"]
    assert isinstance(projection.spec, ComputationDraft)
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
    assert responses.spec.outputs["mil_cell_residuals"].data_role == DataRole.TUNE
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
            output.data_role == DataRole.TUNE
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
    context = StageContext(
        inputs={"slim_atlas": LocalInput(atlas_path)},
        outputs={"perturbation_splits": destination},
        config=ResponseSplitConfig(partitions=partitions),
        metrics={},
        numpy_generators={},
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

    if not missing:
        with FastH5ADLoader(atlas_path) as reader:
            with pytest.raises(ValueError, match="Control cells differ"):
                _select_cells(
                    reader,
                    partitions,
                    control_label="non-targeting",
                    control_cell_ids_sha256=ordered_strings_sha256(("other",)),
                )
            selected = _select_cells(
                reader,
                partitions,
                control_label="non-targeting",
                control_cell_ids_sha256=ordered_strings_sha256(("ctrl",)),
            )
        assert selected.cell_ids.tolist() == ["ctrl", "fit", "tune"]
        assert selected.split_labels.tolist() == ["control", "fit", "tune"]


def test_reconstruction_refuses_unbound_or_changed_settings(tmp_path: Path) -> None:
    directory = tmp_path / "records"
    lock = tmp_path / "uv.lock"
    lock.write_text("first")
    with patch.object(
        rebuild_models, "read_source", return_value=Mock(commit="a" * 40)
    ) as source:
        rebuild_models.bind_reconstruction(tmp_path, directory, False)
        rebuild_models.bind_reconstruction(tmp_path, directory, False)
        with pytest.raises(ValueError, match="settings changed"):
            rebuild_models.bind_reconstruction(tmp_path, directory, True)
        with pytest.raises(ValueError, match="settings changed"):
            rebuild_models.bind_reconstruction(
                tmp_path,
                directory,
                False,
                rebuild_models.ReconstructionConfig(subtraction="global"),
            )
        with pytest.raises(ValueError, match="zero correction"):
            rebuild_models.ReconstructionConfig(
                subtraction="global", correction="direct_ridge"
            )
        source.return_value.commit = "b" * 40
        with pytest.raises(ValueError, match="settings changed"):
            rebuild_models.bind_reconstruction(tmp_path, directory, False)
        source.return_value.commit = "a" * 40
        lock.write_text("second")
        with pytest.raises(ValueError, match="settings changed"):
            rebuild_models.bind_reconstruction(tmp_path, directory, False)
        write_references(directory / "foundation" / "outputs.json", {})
        (directory / "configuration.json").unlink()
        with pytest.raises(ValueError, match="Missing configuration"):
            rebuild_models.bind_reconstruction(tmp_path, directory, False)


def _saved_output(stage: str, name: str) -> ArtifactPointer:
    return ArtifactPointer.model_validate(
        {
            "run": {
                "sha256": "a" * 64,
                "bytes": 1000,
                "stored_at": {
                    "snapshot": {
                        "kind": "gcs",
                        "bucket": "source-test",
                        "prefix": "viper",
                        "owner": "owner",
                        "workspace": "rico",
                        "revision": "b" * 64,
                    },
                    "path": "experiments/source/runs/canonical/measurement/resolved.yaml",
                },
            },
            "artifact": StageArtifactRef(stage_id=stage, artifact_name=name),
        }
    )


@pytest.mark.parametrize("source", ("recovered", "controls", "refit"))
def test_response_commands_accept_a_recovered_or_refitted_bank(
    tmp_path: Path, source: str
) -> None:
    """A completed controls run can supply the fitted bank without repeating NMF."""
    refit = source == "refit"
    root = Path(__file__).resolve().parents[1]
    raw = _saved_output("download_k562_gwps", "raw_atlas")
    slim = _saved_output("build_slim_atlas", "slim_atlas")
    panel = _saved_output("build_gene_panels", "control_program_panel")
    response = _saved_output("build_gene_panels", "response_program_panel")
    foundation = tmp_path / "foundation.json"
    write_references(
        foundation,
        {
            "download_k562_gwps/raw_atlas": raw,
            "build_slim_atlas/slim_atlas": slim,
            "build_gene_panels/response_program_panel": response,
            "build_gene_panels/control_program_panel": panel,
        },
    )
    bank = tmp_path / "bank.json"
    names = ("control_program_bank", "control_program_bank_metadata")
    if source == "controls":
        bank = foundation
        write_references(
            bank,
            {
                **read_references(foundation),
                **{
                    f"build_control_program_bank/{name}": _saved_output(
                        "build_control_program_bank", name
                    )
                    for name in names
                },
            },
        )
    elif not refit:
        write_references(
            bank, {name: _saved_output("recover_rico_sources", name) for name in names}
        )
    with (
        patch.object(
            reconstruct,
            "artifact",
            side_effect=[
                input(name, path=f"inputs/{name}", data_role=DataRole.TRAIN)
                for name in (
                    "raw_atlas",
                    "slim_atlas",
                    "response_program_panel",
                    *(("panel",) if refit else names),
                )
            ],
        ) as resolve,
        patch(
            "viper.execution.run",
            return_value=Mock(
                status="succeeded",
                path=tmp_path / "response" / "resolved.yaml",
                reference=raw.run,
            ),
        ) as run,
    ):
        destination = reconstruct.build_responses(
            root,
            source_inputs=foundation,
            source_artifacts=None if refit else bank,
            partitions=Path("configs/inputs/model_partition.json"),
        )
    assert resolve.call_args_list[0].args == (raw,)
    outputs = read_references(destination)
    assert "build_control_state_projection/control_state" in outputs
    assert "fit_response_geometry/response_geometry" in outputs
    run.assert_called_once()
    stages = run.call_args.args[0].experiment.variants["canonical"].stages
    assert ("build_control_program_bank" in stages) == refit
    if refit:
        assert set(stages["build_control_residuals"].spec.inputs) == {
            "slim_atlas",
            "panel",
        }
        for name in names:
            assert (
                stages["build_control_state_projection"].spec.inputs[name]
                == stages["build_control_program_bank"].outputs[name]
            )
    assert len(outputs) == (13 if refit else 9)
    assert not (tmp_path / "control_program_inputs.json").exists()


def test_recovered_axis_population_pipeline_reuses_existing_projection() -> None:
    sources = {
        name: input(name, path=f"inputs/source/{name}", data_role=DataRole.TRAIN)
        for name in (
            "raw_atlas",
            "slim_atlas",
            "control_state",
            "control_state_metadata",
            "control_program_bank",
            "control_program_bank_metadata",
            "response_program_panel",
        )
    }
    stages = declare_response_population_pipeline(
        raw_atlas=sources["raw_atlas"],
        slim_atlas=sources["slim_atlas"],
        control_state=sources["control_state"],
        control_state_metadata=sources["control_state_metadata"],
        control_program_bank=sources["control_program_bank"],
        control_program_bank_metadata=sources["control_program_bank_metadata"],
        response_program_panel=sources["response_program_panel"],
        partitions=PerturbationSplitOrder(fit=("A",), tune=("B",), hold=("C",)),
        recovered_axis=True,
    )
    assert tuple(stages) == ("build_response_populations", "fit_response_geometry")
    pop = stages["build_response_populations"].spec
    geom = stages["fit_response_geometry"].spec
    assert isinstance(pop, ComputationDraft)
    assert isinstance(geom, ComputationDraft)
    assert pop.inputs["control_state"] == sources["control_state"]
    assert pop.inputs["response_program_panel"] == sources["response_program_panel"]
    assert pop.input_roots == geom.input_roots == "any"
