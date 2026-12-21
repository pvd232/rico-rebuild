"""Compile the direct process exposures consumed by the MIL process readout."""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO
from xml.etree import ElementTree

import numpy as np

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import file_sha256
from rico.files import BinaryInput, open_binary
from rico.identifiers import load_gene_catalog
from rico.priors.interactions import complex_members
from tools.build_process_activity_graph import (
    CONTROLS,
    PHYSICAL,
    REACTIONS,
    _compile_biopax_processes,
    _compile_mitochondrial_memberships,
    _disease_reactions,
    _index_reaction_controls,
    _index_source_identities,
    _map_sequence_references,
    _physical_gene_lookup,
    _reactome_labels,
    parse_biopax,
)
from tools.compile_directed_process_graph import (
    _compile_dependency_witnesses,
    _compile_reaction_roles,
    _index_reaction_controllers,
    _share_supported_process_states,
)
from tools.compile_process_interventions import CHANNELS, PhysicalLoss


def corum_memberships(
    source: Path | BinaryInput, uniprot: Mapping[str, set[str]], catalog_genes: set[str]
) -> dict[str, set[str]]:
    """Keep complexes with at least two uniquely resolved genes in the model catalog."""
    with open_binary(source) as raw, gzip.open(raw, "rb") as stream:
        root = ElementTree.parse(stream).getroot()
    rdf = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
    elements = {
        identifier.removeprefix("#"): element
        for element in root.iter()
        if (identifier := element.get(rdf + "ID") or element.get(rdf + "about"))
    }
    pattern = re.compile(r"(?<![A-Z0-9])([A-Z0-9]{6,10})(?![A-Z0-9])")
    direct: dict[str, set[str]] = {}
    references: dict[str, set[str]] = {}
    for key, element in elements.items():
        direct[key] = {
            next(iter(uniprot[accession]))
            for accession in pattern.findall(
                ElementTree.tostring(element, encoding="unicode")
            )
            if accession in uniprot and len(uniprot[accession]) == 1
        }
        references[key] = {
            target.removeprefix("#")
            for child in element.iter()
            if (target := child.get(rdf + "resource")) is not None
        }

    complexes = {
        key: complex_members(key, direct, references) & catalog_genes
        for key, element in elements.items()
        if element.tag.rsplit("}", 1)[-1] == "Complex"
    }
    return {key: genes for key, genes in complexes.items() if 2 <= len(genes) <= 200}


def _record_membership(
    assignments: dict[tuple[str, str, str], list[str]],
    symbols: Mapping[str, str],
    gene: str,
    process: str,
    role: str,
    witness: list[str],
) -> None:
    """Keep the first source record that supports each gene's role in a process."""
    if gene in symbols:
        assignments.setdefault((gene, process, role), witness)


def _count_relation(
    edges: Counter[str], a: str, b: str, role: str, sign: int = 0, known: bool = False
) -> None:
    """Count the physical relationships reported by the BioPAX parser by role."""
    edges[role] += 1


def _read_mitocarta(raw: BinaryIO) -> list[list[str]]:
    """Leave the borrowed stream open so VIPER can verify the source bytes."""
    stream = io.TextIOWrapper(raw, encoding="utf-8")
    try:
        return list(csv.reader(stream, delimiter="\t"))
    finally:
        stream.detach()


def _compile_processes(
    inputs: Mapping[str, Path | BinaryInput], catalog_genes: set[str]
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, set[str]],
    dict[tuple[str, str, str], list[str]],
    dict[str, object],
]:
    """Keep reaction roles, complete complex membership, and mitochondrial membership."""
    _, ensembl, exact, resolve, symbols, uniprot = _index_source_identities(
        inputs["hgnc"]
    )
    with open_binary(inputs["reactome"]) as raw, zipfile.ZipFile(raw) as archive:
        with archive.open("Homo_sapiens.owl") as stream:
            records = parse_biopax(stream)
    transcripts = json.loads(inputs["transcripts"].read_bytes())["records"]
    _, _, references, _ = _map_sequence_references(
        ensembl, records, symbols, transcripts, uniprot
    )
    _, genes = _physical_gene_lookup(records, references)
    stable, title = _reactome_labels(records)
    controls = _index_reaction_controls(records)
    processes: dict[str, dict[str, Any]] = {}
    assignments: dict[tuple[str, str, str], list[str]] = {}
    exclusions: Counter[str] = Counter()
    edges: Counter[str] = Counter()

    assign = partial(_record_membership, assignments, symbols)
    edge = partial(_count_relation, edges)
    keys = sorted(
        key
        for key, row in records.items()
        if row["type"] in PHYSICAL | REACTIONS | CONTROLS
    )
    _compile_biopax_processes(
        assign,
        controls,
        _disease_reactions(records, stable),
        edge,
        exclusions,
        genes,
        keys,
        set(),
        processes,
        records,
        stable,
        title,
        exact["TP53"],
    )
    for key, members in corum_memberships(
        inputs["corum"], uniprot, catalog_genes
    ).items():
        pid = "CORUM:" + key
        processes[pid] = {"id": pid, "kind": "complex_activity_uncharacterized"}
        for gene in members:
            assign(gene, pid, "complex_membership", [key])
    with open_binary(inputs["mitocarta"]) as raw:
        matrix = _read_mitocarta(raw)
    broad = {
        "Mitochondrial_central_dogma",
        "Protein_import_sorting_and_homeostasis",
        "Protein_homeostasis",
        "OXPHOS",
        "Metabolism",
        "Signaling",
    }
    _compile_mitochondrial_memberships(assign, broad, matrix, processes, resolve)
    return (
        records,
        processes,
        references,
        assignments,
        {
            "reaction_exclusions": dict(exclusions),
            "source_physical_edge_counts": dict(edges),
        },
    )


def _seed_entity(
    seeds: dict[tuple[int, int, int], float],
    loss: PhysicalLoss,
    gene_axis: Mapping[str, int],
    axis: Mapping[str, int],
    entity: str,
    pid: str,
    channel: str,
) -> None:
    """Keep the largest predicted loss for each gene, process and reaction role."""
    for gene, value in loss(entity).items():
        key = gene_axis[gene], axis[pid], CHANNELS.index(channel)
        seeds[key] = max(seeds.get(key, 0.0), value)


def build_process_exposures(
    inputs: Mapping[str, Path | BinaryInput],
    partitions: PerturbationSplitOrder,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Fit process sharing on FIT interventions while retaining all query exposures."""
    catalog = load_gene_catalog(inputs["catalog"])
    labels = {
        name.casefold(): gene.hgnc_id
        for gene in catalog.genes
        for name in (gene.symbol, *gene.aliases)
    }
    names = partitions.fit + partitions.tune + partitions.hold
    identifiers = [labels[name.casefold()] for name in names]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Process query HGNC identities repeat")
    gene_axis = {identity: row for row, identity in enumerate(identifiers)}
    records, processes, references, assignments, compilation = _compile_processes(
        inputs, {gene.hgnc_id for gene in catalog.genes}
    )
    process_ids = sorted(processes)
    axis = {pid: row for row, pid in enumerate(process_ids)}
    loss = PhysicalLoss(
        records, {key: sorted(value) for key, value in references.items()}, identifiers
    )
    seeds: dict[tuple[int, int, int], float] = {}

    producers: dict[str, set[str]] = defaultdict(set)
    consumers: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    _compile_reaction_roles(
        {row["biopax_id"]: pid for pid, row in processes.items() if "biopax_id" in row},
        consumers,
        _index_reaction_controllers(records),
        Counter(),
        producers,
        records,
        partial(_seed_entity, seeds, loss, gene_axis, axis),
    )
    for gene, pid, role in assignments:
        if (
            role in ("complex_membership", "mitochondrial_process_membership")
            and gene in gene_axis
        ):
            seeds[gene_axis[gene], axis[pid], CHANNELS.index(role)] = 1.0
    edges, _ = _compile_dependency_witnesses(axis, consumers, producers)
    source, target, relation = [
        np.asarray([key[k] for key in edges], np.int64) for k in range(3)
    ]
    keys = sorted(seeds)
    query, node, role = [
        np.asarray([key[k] for key in keys], np.int64) for k in range(3)
    ]
    value = np.asarray([seeds[key] for key in keys], np.float32)
    fit_mask = np.arange(len(identifiers)) < len(partitions.fit)
    group, group_axis, _, supported = _share_supported_process_states(
        fit_mask,
        identifiers,
        len(process_ids),
        node,
        process_ids,
        processes,
        query,
        relation,
        role,
        source,
        target,
        value,
    )
    arrays = {
        "state_ids": np.asarray(process_ids),
        "process_ids": np.asarray(process_ids),
        "process_group": group,
        "hgnc_ids": np.asarray(identifiers),
        "seed_query": query,
        "seed_node": node,
        "seed_role": role,
        "seed_value": value,
    }
    metadata: dict[str, object] = {
        "source_sha256": {name: file_sha256(path) for name, path in inputs.items()},
        "fit_only": True,
        "fit_perturbations": list(partitions.fit),
        "processes": len(process_ids),
        "supported_processes": int(supported.sum()),
        "process_groups": len(group_axis),
        "exposures": len(seeds),
        **compilation,
        "joung_used": False,
        "semantics": "Direct physical-role exposures with FIT-supported process sharing; required components use maximum loss and alternatives use mean loss.",
    }
    return arrays, metadata
