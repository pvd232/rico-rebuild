"""Observe model row alignment, saved loss scale and withheld donor exclusion."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.inputs import (
    load_response_data,
    load_tensor_input,
    proxy_geometry,
    read_manifest,
)
from rico.domain.mil.serialization import file_sha256, save_tensor_file
from rico.domain.mil.source_inputs import assemble_mil_inputs
from rico.domain.mil.teacher import CellResponseTeacher, ResidentCellPool
from rico.identifiers import GeneCatalog, GeneIdentity
from rico.plans.mil_sources import SOURCE_FILES
from rico.plans.model_inputs import DATASET_FILES

SourceFixture = tuple[dict[str, Path], dict[str, Path], torch.Tensor]


@pytest.fixture
def sources(tmp_path: Path) -> SourceFixture:
    """Use reversed catalog ordering and distinct FIT/TUNE responses to expose axis mistakes."""
    random = torch.Generator().manual_seed(7)
    names = [f"P{i}" for i in range(24)]
    ids = [f"HGNC:{i + 1}" for i in range(24)]
    catalog = GeneCatalog(
        genes=tuple(
            GeneIdentity(hgnc_id=h, symbol=n, biotype="protein")
            for h, n in zip(ids[::-1], names[::-1], strict=True)
        )
    )
    partitions = PerturbationSplitOrder(
        fit=tuple(names[:20]), tune=tuple(names[20:22]), hold=tuple(names[22:])
    )
    inputs = {name: tmp_path / name for name in SOURCE_FILES}
    inputs["catalog"].write_text(catalog.model_dump_json())
    inputs["partitions"].write_text(partitions.model_dump_json())
    outputs = {name: tmp_path / (name + ".output") for name in DATASET_FILES["mil"]}
    genes = [f"G{i}" for i in range(6)]
    response = torch.randn(22, 6, generator=random)
    with inputs["population_responses"].open("wb") as stream:
        np.savez(
            stream,
            perturbation_labels=np.asarray(names[:22]),
            response_gene_ids=np.asarray(genes),
            residuals=response.numpy(),
            global_control_truth=(response + 0.05).numpy(),
        )
    save_tensor_file(
        inputs["response_geometry"],
        {
            "perturbations": names[:20],
            "gene_ids": genes,
            "state": {
                "basis": torch.randn(6, 128, generator=random),
                "memory": torch.randn(20, 128, generator=random),
                "graph_values": torch.randn(20, 64, generator=random),
            },
        },
    )
    perts = {s: list(getattr(partitions, s)) for s in ("fit", "tune", "hold")}
    save_tensor_file(
        inputs["control_components"],
        {
            "perturbations": perts,
            "control_family": torch.randn(24, 64, generator=random),
            "control_model": {"mlp.weight": torch.ones(64, 64)},
            "control": {
                s: torch.randn(len(v), 64, generator=random) for s, v in perts.items()
            },
            "shift": {
                s: torch.randn(len(v), 6, generator=random) for s, v in perts.items()
            },
        },
    )
    save_tensor_file(
        inputs["dictionary"],
        {
            "perturbations": names[:20],
            "gene_ids": genes,
            "population_sha256": file_sha256(inputs["population_responses"]),
            "coefficient_fit": torch.randn(20, 210, generator=random),
        },
    )
    for name, width, field in (
        ("family", 64, "family"),
        ("genept", 64, "features"),
        ("interaction_features", 112, "features"),
    ):
        save_tensor_file(
            inputs[name],
            {
                field: torch.randn(24, width, generator=random),
                "hgnc_ids": ids,
                "fit_hgnc_ids": ids[:20],
            },
        )
    for name in ("signed_edges", "unsigned_edges"):
        inputs[name].write_text(json.dumps({"edges": []}))
    with inputs["depmap"].open("wb") as stream:
        np.savez(
            stream, hgnc_ids=np.asarray(ids), relation_depmap=np.array([[0, 1], [1, 0]])
        )
    with inputs["regulatory"].open("wb") as stream:
        np.savez(
            stream,
            hgnc_ids=np.asarray(ids[::-1]),
            profiles=np.ones((1, 2), np.float32),
            element_profiles=np.ones((1, 2), np.float32),
            measured=np.ones((1, 4), np.float32),
            availability=np.ones(1, bool),
            occupancy_profiles=np.empty((0, 2), np.float32),
            context_occupancy_profiles=np.empty((0, 2), np.float32),
            occupancy_region=np.array([], np.int64),
            occupancy_gene=np.array([], np.int64),
            edge_regions=np.array([], np.int64),
            edge_genes=np.array([], np.int64),
            edge_features=np.empty((0, 6), np.float32),
            region_log_length=np.zeros(1, np.float32),
        )
    with inputs["process"].open("wb") as stream:
        np.savez(
            stream,
            hgnc_ids=np.asarray(ids),
            state_ids=np.asarray(["CORUM:1"]),
            process_ids=np.asarray(["CORUM:1"]),
            process_group=np.zeros(1, np.int64),
            seed_query=np.arange(24),
            seed_node=np.zeros(24, np.int64),
            seed_role=np.full(24, 5, np.int64),
            seed_value=np.ones(24, np.float32),
        )
    save_tensor_file(
        inputs["cell_pool"],
        {
            "values": torch.ones(20, 64),
            "offsets": torch.arange(21),
            "farthest": {i: torch.tensor([i]) for i in range(20)},
        },
    )
    return inputs, outputs, response


def test_mil_assembly_aligns_priors_and_hides_query_response(
    sources: SourceFixture,
) -> None:
    """Poison the query donor and verify unchanged graph seeds and exact retained families."""
    inputs, outputs, response = sources
    assemble_mil_inputs(inputs, outputs, device="cpu")
    manifest = read_manifest(outputs["manifest"])
    data = load_response_data(outputs["response_data"], manifest, device="cpu")
    state = load_tensor_input(
        "dependency", outputs["dependency"], manifest, device="cpu"
    )
    family = torch.load(inputs["family"], weights_only=True)["family"]
    assert "student_family" in state and "proxy_family" in state
    assert torch.equal(state["family"], family)
    assert torch.equal(state["family"], state["student_family"])
    assert torch.equal(state["family"], state["proxy_family"])
    assert data.episodes.roots["fit"].tolist() == list(range(23, 3, -1))
    assert torch.equal(data.response_deltas, response[:20])
    dictionary = torch.load(inputs["dictionary"], weights_only=True)
    expected = (
        dictionary["coefficient_fit"].square().mean() / response[:20].square().mean()
    )
    torch.testing.assert_close(data.gene_mse_scale, expected, rtol=0, atol=0)
    hidden = torch.zeros(20, dtype=torch.bool)
    hidden[0] = True
    roots = data.episodes.roots["fit"][:1]
    before = data.episodes.prepare(roots, hidden)
    poisoned = data.episodes.values.clone()
    poisoned[0] += 1000
    after = data.episodes.prepare(roots, hidden, poisoned)
    torch.testing.assert_close(before["seed"], after["seed"], rtol=0, atol=0)
    for name in ("cell_pool", "catalog"):
        assert file_sha256(inputs[name]) == file_sha256(outputs[name])
    with np.load(outputs["tune_truth"]) as truth:
        np.testing.assert_array_equal(
            truth["historical"], (response[20:] + 0.05).numpy()
        )


def test_mil_assembly_rejects_an_old_prior_fit(sources: SourceFixture) -> None:
    """Reject a 19-gene GenePT fit even when its full query feature matrix is present."""
    inputs, outputs, _ = sources
    text = torch.load(inputs["genept"], weights_only=True)
    text["fit_hgnc_ids"] = text["fit_hgnc_ids"][:-1]
    save_tensor_file(inputs["genept"], text)
    with pytest.raises(ValueError, match="GenePT fitting population"):
        assemble_mil_inputs(inputs, outputs, device="cpu")


def test_independent_family_blocks_and_teacher_dimensions(
    sources: SourceFixture,
) -> None:
    """Keep graph, student and teacher features separate after HGNC reordering."""
    inputs, outputs, _ = sources
    main = torch.load(inputs["family"], weights_only=True)
    family = main["family"].repeat(1, 2)
    main.update(
        hgnc_ids=main["hgnc_ids"][::-1],
        family=family.flip(0),
        student_family=torch.zeros_like(family),
        proxy_family=family,
    )
    save_tensor_file(inputs["family"], main)
    assemble_mil_inputs(inputs, outputs, device="cpu")
    manifest = read_manifest(outputs["manifest"])
    data = load_response_data(outputs["response_data"], manifest, device="cpu")
    state = load_tensor_input(
        "dependency", outputs["dependency"], manifest, device="cpu"
    )
    assert torch.equal(state["family"], family)
    assert "proxy_family" in state and torch.equal(
        state["proxy_family"], family.flip(0)
    )
    geometry = proxy_geometry(data.episodes, data.split_rows, state)
    torch.testing.assert_close(geometry["similarity"], data.episodes.similarity)

    state["memory_mean"] = state["memory"].mean(0)
    state["memory_std"] = state["memory"].std(0)
    state["reliability"] = state["reliability_raw"] = torch.ones(20)
    state["keys"] = state["anchors"] = torch.zeros(20, 96)
    state["control"] = {
        s: torch.ones(len(rows), 3) for s, rows in data.split_rows.items()
    }
    env = data.environment(state)
    student = env.context["student_features"]["fit"]
    assert torch.count_nonzero(student[:, :128]) == 0
    assert torch.equal(student[:, 128:], data.identity[:20, 128:])
    assert torch.equal(env.fit["identity"][:, :128], family[:20])
    pool = ResidentCellPool(torch.ones(20, 7), torch.arange(21), {})
    teacher = CellResponseTeacher.from_inputs(data, state, pool, seed=17)
    key, coefficients = teacher(
        env.fit["identity"], pool.values[:, None], torch.ones(20, 1, dtype=torch.bool)
    )
    assert key.shape == state["anchors"].shape
    assert coefficients.shape == state["memory"].shape
    state["memory"] = state["memory"][:, :-1]
    with pytest.raises(ValueError, match="response basis"):
        CellResponseTeacher.from_inputs(data, state, pool, seed=17)
