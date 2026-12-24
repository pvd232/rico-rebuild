"""Refit the same learned-G response geometry on published FIT membership."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, cast

import numpy as np
import torch
from pydantic import Field
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.inputs import PreparedRegulatoryEpisodes, PreparedResponseData
from rico.domain.mil.learned_identity import (
    PUBLISHED_FIT_SHA,
    PUBLISHED_HOLD_SHA,
    PUBLISHED_TUNE_SHA,
    published_fit,
)
from rico.domain.mil.response64 import residual_inputs
from rico.domain.mil.serialization import file_sha256, load_tensor_file, tensor_tree
from rico.domain.mil.tensors import PreparedResponsePayload
from rico.domain.response_geometry import build_response_geometry
from rico.files import FileSource, open_binary
from rico.hashing import ordered_strings_sha256

PARTITION_SHA = "ae6046d75b2552d3395432f5391e07b22c61fcc9c504f8d4304512055bcffa94"
POPULATION_SHA = "f745b57fbd92f93527261a76538e0955d8ec9158b84d03c62b7d658cbaf159c2"
ATLAS_SHA = "33c19fad7d9348260cebb1c852c0a5e28cb050e63a82b2230157198e3324b680"
PARENT_MANIFEST = "a559ab98998eade81de9e7180dfb0b3d6392944f3421e73c6ed1905781016bf8"
CELL_RESIDUAL_SHA = "2ae8ba5a28f9938450cbd967f4f42bd6e5075341735c3d7eb24437f03ce44175"
PARENT_BANK = "98183eb810769c3db433ce7ec647b76b3e211ee14c8462c35c7b462bad6d4e96"


class PublishedFitConfig(BuildConfig):
    """The exact cell residual artifact identity is fixed in the plan."""

    cell_residual_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def read_partition(raw: bytes) -> PerturbationSplitOrder:
    if hashlib.sha256(raw).hexdigest() != PARTITION_SHA:
        raise ValueError("Published membership file differs")
    partition = PerturbationSplitOrder.model_validate_json(raw)
    if tuple(map(len, (partition.fit, partition.tune, partition.hold))) != (
        733,
        82,
        272,
    ):
        raise ValueError("Published membership size differs")
    if tuple(
        map(ordered_strings_sha256, (partition.fit, partition.tune, partition.hold))
    ) != (PUBLISHED_FIT_SHA, PUBLISHED_TUNE_SHA, PUBLISHED_HOLD_SHA):
        raise ValueError("Published membership identities differ")
    return partition


def partition_rows(
    old: Mapping[str, list[str]], partition: PerturbationSplitOrder
) -> tuple[dict[str, list[str]], np.ndarray]:
    """Keep prior-only genes observable but never as response donors."""
    old_axis = [p for s in ("fit", "tune", "hold") for p in old[s]]
    if (
        len(old_axis) != 2057
        or len(set(old_axis)) != 2057
        or len(old["fit"]) != 1703
        or old["tune"] != list(partition.tune)
        or old["hold"] != list(partition.hold)
    ):
        raise ValueError("Parent prepared bank membership differs")
    if not set(partition.fit) <= set(old["fit"]):
        raise ValueError("Published FIT is not contained in the parent FIT")
    fit = set(partition.fit)
    extra = [p for p in old["fit"] if p not in fit]
    perts = dict(
        fit=list(partition.fit),
        tune=list(partition.tune),
        hold=list(partition.hold) + extra,
    )
    lookup = {name: i for i, name in enumerate(old_axis)}
    return perts, np.asarray(
        [lookup[p] for s in ("fit", "tune", "hold") for p in perts[s]], dtype=np.int64
    )


@torch.no_grad()
def prepare_bank(
    inputs: Mapping[str, FileSource],
    outputs: Mapping[str, Path],
    residual_sha256: str,
    *,
    device: str,
) -> None:
    """Recompute response-derived inputs while preserving targets and priors."""
    if residual_sha256 != CELL_RESIDUAL_SHA:
        raise ValueError("Original cell residual identity differs")
    expected = {
        "manifest": PARENT_MANIFEST,
        "population_responses": POPULATION_SHA,
        "residual_atlas": ATLAS_SHA,
        "cell_residuals": residual_sha256,
    }
    for name, digest in expected.items():
        if file_sha256(inputs[name]) != digest:
            raise ValueError("Published-FIT source differs: " + name)
    with open_binary(inputs["manifest"]) as stream:
        manifest = json.load(stream)
    if (
        manifest["scope"]["hold_outcomes_in_training_inputs"] is not False
        or manifest["files"]["response_data"]["sha256"] != PARENT_BANK
    ):
        raise ValueError("Parent input scope differs")
    with open_binary(inputs["partitions"]) as stream:
        membership = read_partition(stream.read())
    source = load_tensor_file(
        inputs["response_data"], device=device, expected_sha256=PARENT_BANK
    )
    fields = source["data"]
    perts, order = partition_rows(fields["perturbations"], membership)
    perm = torch.as_tensor(order, device=device)
    fit_idx = perm[:733]
    responses = fields["response_deltas"][fit_idx].clone()
    fit_truth = fields["fit_truth"][fit_idx].clone()
    loss_targets = fields["fit_loss_targets"][fit_idx].clone()
    genes = fields["gene_ids"]
    with (
        open_binary(inputs["population_responses"]) as stream,
        np.load(stream, allow_pickle=False) as pop,
    ):
        np.testing.assert_array_equal(pop["response_gene_ids"].astype(str), genes)
        lookup = {
            name: i for i, name in enumerate(pop["perturbation_labels"].astype(str))
        }
        observed = np.asarray([lookup[name] for name in membership.fit])
        if not np.all(pop["split_labels"][observed].astype(str) == "fit"):
            raise ValueError("Original population does not contain FIT member")
        torch.testing.assert_close(
            torch.as_tensor(pop["residuals"][observed], device=device),
            responses,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            torch.as_tensor(pop["global_control_truth"][observed], device=device),
            fit_truth,
            rtol=0,
            atol=0,
        )
    fields["templates"] = {}
    geometry = build_response_geometry(
        inputs["population_responses"],
        inputs["cell_residuals"],
        membership,
        device=device,
    )
    if (
        geometry.perturbations != membership.fit
        or geometry.gene_ids.astype(str).tolist() != genes
    ):
        raise ValueError("Refit response geometry axis differs")
    state = cast(dict[str, Any], geometry.state)
    basis = state["basis"]
    bank, reliability = residual_inputs(
        inputs["residual_atlas"], perts["fit"], genes, fit_truth, basis
    )
    state["off_basis"] = dict(bank=bank, reliability=reliability)
    # Old Family/control are not consumed by learned G. The new annotation
    # teacher and student are fitted separately by the existing native stage.
    state["family"] = responses.new_zeros(2057, 64)
    state["control"] = {"fit": responses.new_empty(733, 0)}
    state["shift"] = {
        s: responses.new_zeros(len(names), len(genes)) for s, names in perts.items()
    }
    old_fields = fields["episodes"]
    original_roots = torch.cat(
        [old_fields["roots"][s] for s in ("fit", "tune", "hold")]
    )
    flat_roots = original_roots[perm]
    offsets = {"fit": 0, "tune": 733, "hold": 815}
    split_rows = {
        s: torch.arange(offsets[s], offsets[s] + len(names), device=device)
        for s, names in perts.items()
    }
    roots = {s: flat_roots[rows] for s, rows in split_rows.items()}
    row = torch.full_like(old_fields["row"], -1)
    row[roots["fit"]] = torch.arange(733, device=device)
    old_fields.update(
        n=733,
        row=row,
        roots=roots,
        values=state["graph_values"],
        similarity=responses.new_zeros((len(row), 733)),
    )
    # Recompile donor seeds on unchanged prior-only topology; discard all
    # old templates containing observations from the augmented FIT.
    graph = PreparedRegulatoryEpisodes(old_fields)
    templates = {
        s: dict(
            roots=q,
            hidden=None,
            values=None,
            pack_chunk=64,
            packs=[graph.prepare_dynamic(block) for block in q.split(64)],
        )
        for s, q in roots.items()
    }
    mechanism = fields["mechanism_graph"]
    original_ids = np.asarray(mechanism["hgnc_ids"])
    mechanism["hgnc_ids"] = original_ids[order].tolist()
    inverse = torch.as_tensor(np.argsort(order), device=device)
    mechanism["seed_query"] = inverse[mechanism["seed_query"]]
    centered = responses - responses.mean(0)
    fields.update(
        response_deltas=responses,
        fit_truth=fit_truth,
        fit_loss_targets=loss_targets,
        identity=torch.cat((state["family"], fields["identity"][perm, 64:]), dim=1),
        split_rows=split_rows,
        perturbations=perts,
        offsets=offsets,
        episodes=old_fields,
        templates=templates,
        mechanism_graph=mechanism,
        normalized_responses=centered / centered.square().mean().sqrt().clamp_min(1e-8),
    )
    if not published_fit(
        PreparedResponseData.from_payload(cast(PreparedResponsePayload, source))
    ):
        raise ValueError("Refitted bank is not published FIT")
    torch.save(tensor_tree(source), outputs["response_data"])
    torch.save(tensor_tree(state), outputs["dependency"])
    torch.save(
        tensor_tree(
            dict(
                values=geometry.cell_values,
                offsets=geometry.cell_offsets,
                farthest=geometry.farthest,
            )
        ),
        outputs["cell_pool"],
    )
    with open_binary(inputs["tune_truth"]) as stream:
        outputs["tune_truth"].write_bytes(stream.read())
    if file_sha256(outputs["tune_truth"]) != manifest["files"]["tune_truth"]["sha256"]:
        raise ValueError("TUNE truth changed")
    manifest["scope"].update(
        fit=733,
        tune=82,
        hold=1242,
        scored_hold=272,
        context_only=970,
        published_fit_membership_sha256=PARTITION_SHA,
    )
    manifest["source_sha256"].update(
        parent_manifest=PARENT_MANIFEST,
        parent_response_data=PARENT_BANK,
        partitions=PARTITION_SHA,
        cell_residuals=residual_sha256,
    )
    manifest["files"] = {
        k: dict(sha256=file_sha256(outputs[k]), bytes=outputs[k].stat().st_size)
        for k in ("response_data", "dependency", "cell_pool", "tune_truth")
    }
    outputs["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")


@build(config=PublishedFitConfig)
def prepare_published_fit(context: StageContext[PublishedFitConfig]) -> None:
    prepare_bank(
        {k: context.input_file(k) for k in context.inputs},
        context.outputs,
        context.config.cell_residual_sha256,
        device="cuda",
    )
