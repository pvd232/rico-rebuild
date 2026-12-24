"""Replace one declared process graph without refitting or mutating prepared responses."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rico.files import FileSource, open_binary

from .process_propagation import direct_edges
from .programs import process_sources, validate_process_graph
from .serialization import file_sha256, load_tensor_file, tensor_tree
from .tensors import PreparedDataFields

BANK_FILES = ("response_data", "dependency", "cell_pool", "tune_truth")


def _fingerprint(value: object) -> str:
    """Hash typed tensor contents and nested primitive records, not serialization offsets."""
    digest = hashlib.sha256()

    def visit(item: object) -> None:
        tag = type(item).__name__.encode()
        digest.update(len(tag).to_bytes(4, "little"))
        digest.update(tag)
        if isinstance(item, torch.Tensor):
            meta = json.dumps([str(item.dtype), list(item.shape)]).encode()
            digest.update(len(meta).to_bytes(4, "little"))
            digest.update(meta)
            flat = item.detach().cpu().contiguous().reshape(-1)
            # Singleton/empty expanded views may be contiguous with stride zero.
            if flat.stride(0) != 1:
                flat = flat.clone(memory_format=torch.contiguous_format)
            raw = flat.view(torch.uint8).numpy()
            digest.update(memoryview(raw))
        elif isinstance(item, dict):
            digest.update(len(item).to_bytes(8, "little"))
            for key, val in sorted(
                item.items(), key=lambda pair: (type(pair[0]).__name__, str(pair[0]))
            ):
                visit(key)
                visit(val)
        elif isinstance(item, (tuple, list)):
            digest.update(len(item).to_bytes(8, "little"))
            for val in item:
                visit(val)
        elif item is None or isinstance(item, (bool, int, float, str, bytes)):
            data = item if isinstance(item, bytes) else repr(item).encode()
            digest.update(len(data).to_bytes(8, "little"))
            digest.update(data)
        else:
            raise ValueError(
                "Unsupported prepared-input content type: " + type(item).__name__
            )

    visit(value)
    return digest.hexdigest()


def _without_process(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        **payload,
        "data": {k: v for k, v in payload["data"].items() if k != "mechanism_graph"},
    }


def _check_extension(old: Mapping[str, Any], graph: Mapping[str, np.ndarray]) -> None:
    """Preserve every existing state, group, seed and ordered HGNC identity."""
    for key, value in old.items():
        old_array = (
            value.cpu().numpy()
            if isinstance(value, torch.Tensor)
            else np.asarray(value)
        )
        if key not in graph or graph[key].ndim != old_array.ndim:
            raise ValueError("Missing original process field: " + key)
        if key == "hgnc_ids" and graph[key].shape != old_array.shape:
            raise ValueError("Process perturbation axis changed")
        np.testing.assert_array_equal(graph[key][: len(old_array)], old_array)


def _validate_native_bank(
    payload: dict[str, Any], dependency: FileSource, manifest: dict[str, Any]
) -> None:
    """Reject mismatched Family features, partitions, and unexpected response fields."""
    state = load_tensor_file(
        dependency,
        device="cpu",
        expected_sha256=manifest["files"]["dependency"]["sha256"],
    )
    data = payload["data"]
    family, identity = state["family"], data["identity"]
    if (
        identity.shape[0] != len(family)
        or identity.shape[1] <= family.shape[1]
        or not torch.equal(identity[:, : family.shape[1]], family)
    ):
        raise ValueError(
            "Native MIL input must begin with its exact Family coordinates"
        )
    del state, family, identity
    if (
        payload.get("schema_version") != 2
        or set(data) != set(PreparedDataFields.__required_keys__)
        or set(data["split_rows"]) != {"fit", "tune", "hold"}
        or any(
            len(data[name]) != len(data["split_rows"]["fit"])
            for name in (
                "fit_truth",
                "fit_loss_targets",
                "response_deltas",
                "normalized_responses",
            )
        )
    ):
        raise ValueError("Unexpected FIT/TUNE response bank schema")
    offset = 0
    for split in ("fit", "tune", "hold"):
        rows = data["split_rows"][split]
        if (
            len(rows) != manifest["scope"][split]
            or len(rows) != len(data["perturbations"][split])
            or data["offsets"][split] != offset
            or not torch.equal(rows, torch.arange(offset, offset + len(rows)))
        ):
            raise ValueError("Prepared perturbation partition differs")
        offset += len(rows)
    if offset != len(data["identity"]):
        raise ValueError("Prepared identity axis differs")


def replace_process_inputs(
    inputs: Mapping[str, FileSource], outputs: Mapping[str, Path]
) -> None:
    """Verify old bank bytes, replace only process evidence, reverify changed payload.

    The original dependency, cell pool and TUNE truth remain exact objects
    from the old manifest. HOLD truth is never an input to this build.
    """
    with open_binary(inputs["manifest"]) as stream:
        manifest = json.load(stream)
    if (
        manifest.get("schema_version") != 2
        or manifest["scope"]["hold_outcomes_in_training_inputs"] is not False
    ):
        raise ValueError("Expected prepared FIT/TUNE bank without HOLD outcomes")
    if set(inputs) != {*BANK_FILES, "manifest", "process"}:
        raise ValueError("Unexpected process prior preparation input")
    old_sha = manifest["files"]["response_data"]["sha256"]
    for name in BANK_FILES[1:]:
        if file_sha256(inputs[name]) != manifest["files"][name]["sha256"]:
            raise ValueError("Prepared bank member differs: " + name)
    payload = load_tensor_file(
        inputs["response_data"], device="cpu", expected_sha256=old_sha
    )
    _validate_native_bank(payload, inputs["dependency"], manifest)
    data = payload["data"]
    with (
        open_binary(inputs["process"]) as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
        graph = dict(archive)
    validate_process_graph(graph)
    process_sources(graph)
    source, target, _ = direct_edges(graph)
    _check_extension(data["mechanism_graph"], graph)
    content = _fingerprint(_without_process(payload))
    graph_sha = file_sha256(inputs["process"])
    old_process_sha = manifest["source_sha256"]["process"]
    data["mechanism_graph"] = tensor_tree(graph)
    # Do not clone the multi-GB unchanged response bank merely to serialize it.
    torch.save(payload, outputs["response_data"])
    del data, payload
    new_sha = file_sha256(outputs["response_data"])
    readback = load_tensor_file(
        outputs["response_data"], device="cpu", expected_sha256=new_sha
    )
    if _fingerprint(_without_process(readback)) != content:
        raise ValueError("Unrelated response data changed")
    for key, array in graph.items():
        saved = readback["data"]["mechanism_graph"][key]
        np.testing.assert_array_equal(
            saved.cpu().numpy()
            if isinstance(saved, torch.Tensor)
            else np.asarray(saved),
            array,
        )
    manifest["files"]["response_data"] = {
        "sha256": new_sha,
        "bytes": outputs["response_data"].stat().st_size,
    }
    manifest["source_sha256"]["process"] = graph_sha
    outputs["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")
    outputs["receipt"].write_text(
        json.dumps(
            {
                "original_response_data": old_sha,
                "response_data": new_sha,
                "unchanged_content_sha256": content,
                "original_process_sha256": old_process_sha,
                "process_sha256": graph_sha,
                "states": len(graph["state_ids"]),
                "active_direct_edges": len(source),
                "active_direct_targets": len(np.unique(target)),
                "unchanged_bank": {
                    name: manifest["files"][name]["sha256"] for name in BANK_FILES[1:]
                },
                "HOLD_outcome_access": False,
            },
            indent=2,
        )
        + "\n"
    )
