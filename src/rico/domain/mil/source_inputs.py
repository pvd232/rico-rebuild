"""Assemble MIL tensors from independently retained original-source builds."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch.nn import functional as F

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.config import ResponseProxy
from rico.domain.mil.graph_neighborhoods import RegulatoryNeighborhoods
from rico.domain.mil.inputs import EPISODE_FIELDS, PreparedResponseData
from rico.domain.mil.response64 import initialize, residual_inputs, scaled
from rico.domain.mil.serialization import (
    file_sha256,
    load_tensor_file,
    save_tensor_file,
)
from rico.domain.mil.tensors import ArrayEdge, PreparedResponsePayload, RegulatoryAssets
from rico.domain.regulatory_response_graph import RegulatoryEpisodes
from rico.files import BinaryInput, open_binary
from rico.identifiers import GeneCatalog, load_gene_catalog


def _rows(source: list[str], target: list[str]) -> list[int]:
    """Require a unique complete gene axis before aligning a prior."""
    if len(source) != len(set(source)) or set(source) != set(target):
        raise ValueError("Source gene identities differ from the model catalog")
    lookup = {identity: row for row, identity in enumerate(source)}
    return [lookup[identity] for identity in target]


def _regulatory_relations(
    inputs: Mapping[str, Path | BinaryInput],
    labels: Mapping[str, str],
    ids: list[str],
) -> list[set[tuple[int, int]]]:
    """Resolve consensus regulation and DepMap edges onto the catalog gene axis."""
    axis = {identity: row for row, identity in enumerate(ids)}
    claims: dict[tuple[int, int], set[int]] = {}
    for name in ("signed_edges", "unsigned_edges"):
        for edge in json.loads(inputs[name].read_bytes())["edges"]:
            a = labels.get(edge["source_gene"].casefold())
            b = labels.get(edge["target_gene"].casefold())
            if a not in axis or b not in axis or a == b:
                continue
            signs = claims.setdefault((axis[a], axis[b]), set())
            if "sign" in edge:
                signs.add(int(edge["sign"]))
    relations: list[set[tuple[int, int]]] = [set() for _ in range(7)]
    for pair, signs in claims.items():
        relation = 0 if signs == {1} else 2 if signs == {-1} else 4
        relations[relation].add(pair)
        relations[relation + 1].add((pair[1], pair[0]))
    with (
        open_binary(inputs["depmap"]) as stream,
        np.load(stream, allow_pickle=False) as source,
    ):
        order = _rows(ids, source["hgnc_ids"].astype(str).tolist())
        for a, b in source["relation_depmap"].T:
            relations[6].add((order[int(a)], order[int(b)]))
    return relations


def _adjacency(
    interaction: torch.Tensor,
    relations: list[set[tuple[int, int]]],
) -> list[list[ArrayEdge]]:
    """Combine protein interaction cosine top-four neighbors with untruncated regulatory edges."""
    normalized = F.normalize(interaction, dim=1)
    similarity = normalized @ normalized.T
    similarity.fill_diagonal_(-torch.inf)
    cosine, neighbors = similarity.topk(4, dim=1)
    weights = cosine.clamp_min(0).pow(0.35)
    weights /= weights.sum(1, keepdim=True).clamp_min(1e-8)
    nbr, weight = neighbors.cpu().numpy(), weights.cpu().numpy()
    incoming: list[list[list[int]]] = [[[] for _ in range(7)] for _ in interaction]
    for relation, edges in enumerate(relations):
        for src, dst in sorted(edges):
            incoming[dst][relation].append(src)
    result = []
    for node in range(len(interaction)):
        valid = weight[node] > 0
        current: list[ArrayEdge] = [
            (nbr[node, valid], weight[node, valid], np.full(valid.sum(), -1, np.int64))
        ]
        for sources in incoming[node]:
            count = len(sources)
            current.append(
                (
                    np.asarray(sources, np.int64),
                    np.full(count, 1 / max(count, 1), np.float32),
                    np.full(count, -1, np.int64),
                )
            )
        result.append(current)
    return result


@dataclass
class _GeneGraph:
    """Carry the gene relations and FIT-only response library into the region compiler."""

    n: int
    row: torch.Tensor
    values: torch.Tensor
    similarity: torch.Tensor
    roots: dict[str, torch.Tensor]
    text: torch.Tensor
    ordinary_top: torch.return_types.topk
    adjacency: list[list[ArrayEdge]]


def _assets(path: Path | BinaryInput, ids: list[str], device: str) -> RegulatoryAssets:
    """Load rebuilt assay values and require their canonical gene identities."""
    with open_binary(path) as stream, np.load(stream, allow_pickle=False) as source:
        if source["hgnc_ids"].astype(str).tolist() != ids:
            raise ValueError("Regulatory evidence gene order differs from the catalog")
        fields = {
            name: torch.as_tensor(source[name].copy(), device=device)
            for name in RegulatoryAssets.__annotations__
            if name != "hgnc_ids"
        }
    return cast(RegulatoryAssets, {**fields, "hgnc_ids": ids})


def _graph(
    inputs: Mapping[str, Path | BinaryInput],
    ids: list[str],
    labels: Mapping[str, str],
    roots: dict[str, torch.Tensor],
    family: torch.Tensor,
    values: torch.Tensor,
    device: str,
) -> RegulatoryNeighborhoods:
    """Compile query-specific neighborhoods using only FIT donor responses."""
    text = load_tensor_file(inputs["genept"], device=device)
    ppi = load_tensor_file(inputs["interaction_features"], device=device)
    if text["fit_hgnc_ids"] != [ids[int(row)] for row in roots["fit"]]:
        raise ValueError("GenePT fitting population differs")
    text_values = text["features"][_rows(text["hgnc_ids"], ids)]
    ppi_values = ppi["features"][_rows(ppi["hgnc_ids"], ids)]
    support = family[roots["fit"]]
    normalized = F.normalize(
        (family - support.mean(0)) / support.std(0, unbiased=False).clamp_min(1e-6),
        dim=1,
    )
    similarity = normalized @ normalized[roots["fit"]].T
    row = torch.full((len(ids),), -1, dtype=torch.long, device=device)
    row[roots["fit"]] = torch.arange(len(roots["fit"]), device=device)
    original = _GeneGraph(
        len(values),
        row,
        values,
        similarity,
        roots,
        text_values,
        similarity.topk(ResponseProxy().candidates, dim=-1),
        _adjacency(ppi_values, _regulatory_relations(inputs, labels, ids)),
    )
    return RegulatoryNeighborhoods(
        RegulatoryEpisodes(original, _assets(inputs["regulatory"], ids, device)), 64
    )


def _family_features(
    main: Mapping[str, Any], flat_ids: list[str]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align teacher, student and graph coordinates to the same perturbation order."""
    family_rows = _rows(main["hgnc_ids"], flat_ids)
    family = main["family"]
    if family.ndim != 2 or len(family) != len(flat_ids) or not family.shape[1]:
        raise ValueError("Expected one nonempty Family vector per catalog gene")
    # Optional ablations share the artifact's HGNC axis. Index each separately
    # so changing the student's features cannot change the graph or teacher.
    student = main.get("student_family", family)
    proxy = main.get("proxy_family", family)
    for block in (family, student, proxy):
        if block.shape != family.shape or not torch.isfinite(block).all():
            raise ValueError(
                "Family variants must share axes and contain finite values"
            )
    return family[family_rows], student[family_rows], proxy[family_rows]


def _interaction_features(
    ppi: Mapping[str, Any], flat_ids: list[str], fit_rows: torch.Tensor
) -> tuple[torch.Tensor, float]:
    """Normalize STRING scores with an RMS scale estimated on FIT genes."""
    features = ppi["features"]
    if (
        features.ndim != 2
        or len(features) != len(flat_ids)
        or not features.shape[1]
        or not torch.isfinite(features).all()
    ):
        raise ValueError("Expected one finite STRING feature vector per catalog gene")
    interaction = features[_rows(ppi["hgnc_ids"], flat_ids)]
    scalar = float(interaction[fit_rows].double().square().mean().rsqrt())
    if not np.isfinite(scalar):
        raise ValueError("FIT interaction features must have nonzero scale")
    return interaction, scalar


def _supervised_design(
    inputs: Mapping[str, Path | BinaryInput],
    digest: str,
    flat_ids: list[str],
    device: str,
) -> torch.Tensor:
    source_path = inputs["supervised_annotations"]
    if file_sha256(source_path) != digest:
        raise ValueError("Two-step map requires matching annotation evidence")
    with (
        open_binary(source_path) as stream,
        np.load(stream, allow_pickle=False) as a,
    ):
        order = _rows(a["hgnc_ids"].astype(str).tolist(), flat_ids)
        design = torch.as_tensor(a["matrix"][order], device=device)
    return design


def _model_axis(
    catalog: GeneCatalog, partitions: PerturbationSplitOrder, ids: list[str]
) -> tuple[dict[str, str], list[str]]:
    labels = {
        name.casefold(): gene.hgnc_id
        for gene in catalog.genes
        for name in (gene.symbol, *gene.aliases, gene.hgnc_id, gene.ensembl_gene_id)
        if name
    }
    flat_ids = [
        labels[name.casefold()]
        for name in partitions.fit + partitions.tune + partitions.hold
    ]
    if len(set(flat_ids)) != len(flat_ids) or set(flat_ids) != set(ids):
        raise ValueError("Model partition does not cover unique catalog genes")
    return labels, flat_ids


@torch.no_grad()
def assemble_mil_inputs(
    inputs: Mapping[str, Path | BinaryInput],
    outputs: Mapping[str, Path],
    *,
    device: str,
) -> None:
    """Write complete MIL inputs while keeping HOLD outcomes in a separate stage.

    FIT defines response transforms and every prior normalization. The separate
    control predictor uses separate annotation, PPI and CORUM priors. The saved signed dictionary
    defines the adopted coefficient-to-gene MSE scaling without another fit.
    """
    partitions = PerturbationSplitOrder.model_validate_json(
        inputs["partitions"].read_bytes()
    )
    perts = {s: list(getattr(partitions, s)) for s in ("fit", "tune", "hold")}
    catalog = load_gene_catalog(inputs["catalog"])
    ids = [gene.hgnc_id for gene in catalog.genes]
    labels, flat_ids = _model_axis(catalog, partitions, ids)
    axis = {identity: row for row, identity in enumerate(ids)}
    roots = {
        s: torch.tensor([axis[labels[p.casefold()]] for p in names], device=device)
        for s, names in perts.items()
    }
    offsets = {
        "fit": 0,
        "tune": len(partitions.fit),
        "hold": len(partitions.fit + partitions.tune),
    }
    split_rows = {
        s: torch.arange(offsets[s], offsets[s] + len(names), device=device)
        for s, names in perts.items()
    }
    geometry = load_tensor_file(inputs["response_geometry"], device=device)
    control = load_tensor_file(inputs["control_components"], device=device)
    dictionary = load_tensor_file(inputs["dictionary"], device=device)
    main = load_tensor_file(inputs["family"], device=device)
    if (
        list(geometry["perturbations"]) != perts["fit"]
        or control["perturbations"] != perts
    ):
        raise ValueError("Response geometry or control partitions differ")
    if main["fit_hgnc_ids"] != flat_ids[: len(partitions.fit)]:
        raise ValueError("Shared Family fitting population differs")
    family, student, proxy = _family_features(main, flat_ids)
    state = geometry["state"].copy()
    state.update(
        family=family,
        student_family=student,
        proxy_family=proxy,
        **{
            name: control[name]
            for name in ("control", "shift", "control_family", "control_model")
        },
    )
    with (
        open_binary(inputs["population_responses"]) as stream,
        np.load(stream, allow_pickle=False) as source,
    ):
        if (
            source["perturbation_labels"].astype(str).tolist()
            != perts["fit"] + perts["tune"]
        ):
            raise ValueError("Observed response populations differ from FIT and TUNE")
        genes = source["response_gene_ids"].astype(str).tolist()
        responses = torch.as_tensor(
            source["residuals"][: len(partitions.fit)].copy(), device=device
        )
        truth = torch.as_tensor(source["global_control_truth"].copy(), device=device)
    if geometry["gene_ids"] != genes or dictionary["gene_ids"] != genes:
        raise ValueError("Response output gene identities differ")
    _check_dictionary(dictionary, perts["fit"], inputs["population_responses"])
    if "supervised_annotations" in inputs:
        design = _supervised_design(
            inputs, main["memberships_sha256"], flat_ids, device
        )
        n = len(partitions.fit)
        x, w = initialize(design, state["family_target"])
        family = student = proxy = scaled(x @ w, n)
        bank, reliability = residual_inputs(
            inputs["supervised_atlas"], perts["fit"], genes, truth[:n], state["basis"]
        )
        state.update(
            family=family,
            student_family=student,
            proxy_family=proxy,
            supervised_response64=dict(
                annotations=x, weight=w, bank=bank, reliability=reliability
            ),
        )
    gene_family = torch.empty_like(proxy)
    for s in perts:
        gene_family[roots[s]] = proxy[split_rows[s]]
    graph = _graph(
        inputs, ids, labels, roots, gene_family, state["graph_values"], device
    )
    ppi = load_tensor_file(inputs["interaction_features"], device=device)
    if ppi["fit_hgnc_ids"] != flat_ids[: len(partitions.fit)]:
        raise ValueError("PPI identity fitting population differs")
    interaction, scalar = _interaction_features(ppi, flat_ids, split_rows["fit"])
    centered = responses - responses.mean(0, keepdim=True)
    normalized = centered / centered.square().mean().sqrt().clamp_min(1e-8)
    with (
        open_binary(inputs["process"]) as stream,
        np.load(stream, allow_pickle=False) as source,
    ):
        mechanism = {name: source[name].copy() for name in source.files}
    if mechanism["hgnc_ids"].astype(str).tolist() != flat_ids:
        raise ValueError("Process intervention query order differs")
    payload = cast(
        PreparedResponsePayload,
        {
            "schema_version": 2,
            "data": {
                "response_deltas": responses,
                "fit_truth": truth[: len(partitions.fit)],
                "fit_loss_targets": truth[: len(partitions.fit)].float(),
                "identity": torch.cat((family, interaction * scalar), 1),
                "split_rows": split_rows,
                "perturbations": perts,
                "gene_ids": genes,
                "episodes": {name: getattr(graph, name) for name in EPISODE_FIELDS},
                "templates": graph.fixed_descriptors,
                "mechanism_graph": mechanism,
                "normalized_responses": normalized,
                "gene_mse_scale": dictionary["coefficient_fit"].square().mean()
                / responses.square().mean().clamp_min(1e-12),
                "interaction_scalar": scalar,
                "offsets": offsets,
            },
        },
    )
    PreparedResponseData.from_payload(payload)
    save_tensor_file(outputs["response_data"], payload)
    save_tensor_file(outputs["dependency"], state)
    for name in ("cell_pool", "catalog"):
        with (
            open_binary(inputs[name]) as source_stream,
            outputs[name].open("wb") as output,
        ):
            shutil.copyfileobj(source_stream, output)
    with outputs["tune_truth"].open("wb") as stream:
        np.savez_compressed(
            stream,
            perts=np.asarray(partitions.tune),
            historical=truth[len(partitions.fit) :].cpu().numpy(),
        )
    manifest = {
        "schema_version": 2,
        "files": {
            name: {
                "sha256": file_sha256(outputs[name]),
                "bytes": outputs[name].stat().st_size,
            }
            for name in ("response_data", "dependency", "cell_pool", "tune_truth")
        },
        "scope": {
            "fit": len(partitions.fit),
            "tune": len(partitions.tune),
            "hold": len(partitions.hold),
            "original_treated_cells": True,
            "joung_used": False,
            "hold_outcomes_in_training_inputs": False,
        },
        "source_sha256": {name: file_sha256(path) for name, path in inputs.items()},
    }
    outputs["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")


def _check_dictionary(
    dictionary: dict[str, Any], fit: list[str], population: Path | BinaryInput
) -> None:
    """Bind the saved signed-program loss scale to this exact FIT population."""
    if dictionary["perturbations"] != fit or dictionary[
        "population_sha256"
    ] != file_sha256(population):
        raise ValueError("Signed response dictionary belongs to a different population")
