"""Adopt byte-verified historical frozen queries as native transfer inputs."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile

import numpy as np
import torch
from viper.config import BuildConfig
from viper.runs import ExternalRun
from viper.stages import StageContext, build

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import (
    file_sha256,
    load_tensor_file,
    save_tensor_file,
)
from rico.domain.response_geometry import fit_projection
from rico.identifiers import load_gene_catalog
from rico.priors.supervised_family import fit_grouped


@build(config=BuildConfig)
def adopt_frozen_graph_queries(context: StageContext[BuildConfig]) -> None:
    """Validate the external readout capture and bind its query axis to HGNC."""
    record = ExternalRun.model_validate_json(context.input_file("record").read_bytes())
    record.verify_files(
        {member.path: context.input_file(member.path) for member in record.evidence}
    )
    report = json.loads(record.model_dump_json())["config"]
    if file_sha256(context.input_file("archive")) != report["source_archive_sha256"]:
        raise ValueError("Frozen graph archive differs from the independent report")
    lock = json.loads(context.input_file("lock").read_bytes())
    catalog = load_gene_catalog(context.input_file("catalog"))
    labels = {
        label.casefold(): gene.hgnc_id
        for gene in catalog.genes
        for label in (gene.symbol, *gene.aliases)
    }
    catalog_sha = file_sha256(context.input_file("catalog"))
    seeds = (123464, 123465, 123466)
    expected = {"record", "catalog"} | {
        f"graph_{mode}_{seed}" for mode in ("on", "off") for seed in seeds
    }
    if set(context.outputs) != expected:
        raise ValueError("Frozen query capture outputs differ")
    with (
        context.input_file("archive").open() as stream,
        tarfile.open(fileobj=stream, mode="r:gz") as archive,
    ):
        paths = {
            f"run_original_G/b_{seed}/graph_readout.{extension}"
            for seed in seeds
            for extension in ("npz", "sha")
        }
        members = archive.getmembers()
        if (
            len(members) != len(paths)
            or {member.name for member in members} != paths
            or not all(member.isfile() for member in members)
        ):
            raise ValueError("Unexpected frozen graph archive members")
        for seed in seeds:
            prefix = f"run_original_G/b_{seed}/graph_readout"
            payload_stream = archive.extractfile(prefix + ".npz")
            digest_stream = archive.extractfile(prefix + ".sha")
            if payload_stream is None or digest_stream is None:
                raise ValueError("Missing frozen query evidence")
            payload, digest = (
                payload_stream.read(),
                digest_stream.read().decode().split()[0],
            )
            if (
                hashlib.sha256(payload).hexdigest() != digest
                or digest != report["feature_sha256"][str(seed)]
            ):
                raise ValueError(f"Frozen feature bytes differ for seed {seed}")
            with np.load(io.BytesIO(payload), allow_pickle=False) as values:
                splits = ("fit", "tune", "hold")
                ids = {
                    s: [labels[str(name).casefold()] for name in values[f"{s}_ids"]]
                    for s in splits
                }
                ordered = [h for s in splits for h in ids[s]]
                if [len(ids[s]) for s in splits] != [1703, 82, 272] or len(
                    set(ordered)
                ) != 2057:
                    raise ValueError(
                        "Source graph split axes differ from the locked K562 partitions"
                    )
                for mode, field in (("on", "graph"), ("off", "off")):
                    features = np.concatenate([values[f"{s}_{field}"] for s in splits])
                    if (
                        features.shape != (2057, 128)
                        or features.dtype != np.float32
                        or not np.isfinite(features).all()
                    ):
                        raise ValueError(
                            "Frozen graph query shape, type or finiteness differs"
                        )
                    save_tensor_file(
                        context.outputs[f"graph_{mode}_{seed}"],
                        {
                            "family": torch.from_numpy(features),
                            "hgnc_ids": ordered,
                            "fit_hgnc_ids": ids["fit"],
                            "catalog_file_sha256": catalog_sha,
                            "source_cell_line": "k562",
                            "representation": f"graph_{mode}",
                            "source_checkpoint_sha256": lock["files"][f"G{seed}"][
                                "model.pt"
                            ],
                            "external_feature_sha256": digest,
                        },
                    )
    context.outputs["catalog"].write_bytes(context.input_file("catalog").read_bytes())
    context.outputs["record"].write_text(record.model_dump_json(indent=2) + "\n")


@build(config=BuildConfig)
def recover_source_family(context: StageContext[BuildConfig]) -> None:
    """Recover the historical ridge comparator from exact K562 FIT inputs."""
    source = load_tensor_file(context.input_file("reference"), device="cpu")
    catalog = load_gene_catalog(context.input_file("catalog"))
    catalog_sha = file_sha256(context.input_file("catalog"))
    if source["catalog_file_sha256"] != catalog_sha:
        raise ValueError("Source graph and ridge catalog differ")
    record = ExternalRun.model_validate_json(context.input_file("record").read_bytes())
    record.verify_files(
        {member.path: context.input_file(member.path) for member in record.evidence}
    )
    axes = load_tensor_file(context.input_file("axes"), device="cpu")
    labels = {
        label.casefold(): gene.hgnc_id
        for gene in catalog.genes
        for label in (gene.symbol, *gene.aliases)
    }
    ordered = [
        labels[str(name).casefold()]
        for split in ("fit", "tune", "hold")
        for name in axes["perturbations"][split]
    ]
    if ordered != source["hgnc_ids"] or ordered[:1703] != source["fit_hgnc_ids"]:
        raise ValueError("Original ridge and graph axes differ")
    with (
        context.input_file("priors").open() as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
        annotations = torch.from_numpy(archive["modern_annotations"].copy())
    memory = load_tensor_file(context.input_file("dependency"), device="cpu")["memory"]
    if annotations.shape != (2057, 6766) or memory.shape != (1703, 128):
        raise ValueError("Historical ridge inputs have changed")
    family_target, _ = fit_projection(memory, 64, center=True, whiten=True)
    family, _, _ = fit_grouped(
        {"annotations": annotations},
        torch.arange(1703),
        family_target,
        {"annotations": 1.0},
        base_ridge=100_000.0,
    )
    common = {
        "hgnc_ids": ordered,
        "fit_hgnc_ids": ordered[:1703],
        "catalog_file_sha256": catalog_sha,
        "source_cell_line": "k562",
    }
    save_tensor_file(
        context.outputs["family"],
        {**common, "family": family, "representation": "family64"},
    )
    save_tensor_file(
        context.outputs["annotations"], {**common, "annotations": annotations}
    )
    context.outputs["record"].write_text(record.model_dump_json(indent=2) + "\n")


@build(config=BuildConfig)
def fit_target_family(context: StageContext[BuildConfig]) -> None:
    """Fit target-native Family64 against target FIT geometry and shared annotations."""
    prior = load_tensor_file(context.input_file("annotations"), device="cuda")
    geometry = load_tensor_file(context.input_file("geometry"), device="cuda")
    partition = PerturbationSplitOrder.model_validate_json(
        context.input_file("partitions").read_bytes()
    )
    catalog = load_gene_catalog(context.input_file("catalog"))
    catalog_sha = file_sha256(context.input_file("catalog"))
    if (
        prior["catalog_file_sha256"] != catalog_sha
        or tuple(geometry["perturbations"]) != partition.fit
    ):
        raise ValueError("Target ridge catalog or FIT geometry differs")
    labels = {
        label.casefold(): gene.hgnc_id
        for gene in catalog.genes
        for label in (gene.symbol, *gene.aliases)
    }
    target_fit = [labels[name.casefold()] for name in partition.fit]
    lookup = {h: i for i, h in enumerate(prior["hgnc_ids"])}
    if len(lookup) != len(prior["hgnc_ids"]) or len(set(target_fit)) != len(target_fit):
        raise ValueError("Target ridge identity axes overlap")
    rows = torch.tensor(
        [lookup[h] for h in target_fit], dtype=torch.long, device="cuda"
    )
    targets = geometry["state"]["family_target"]
    if targets.shape != (len(target_fit), 64):
        raise ValueError("Target FIT Family geometry must have 64 coordinates")
    values, _, _ = fit_grouped(
        {"annotations": prior["annotations"]},
        rows,
        targets,
        {"annotations": 1.0},
        base_ridge=100_000.0,
    )
    save_tensor_file(
        context.outputs["family"],
        {
            "family": values.cpu(),
            "hgnc_ids": prior["hgnc_ids"],
            "fit_hgnc_ids": target_fit,
            "catalog_file_sha256": catalog_sha,
            "source_cell_line": "rpe1",
            "representation": "family64",
        },
    )
