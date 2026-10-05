"""Build a response-free, typed process prior and audit intervention coverage.

This is an evidence compiler, not a trained predictor. Complex composition,
alternative entities, reaction participation and control are separate relations.
Only explicitly mapped RNA products supply new candidate terminal targets;
other process-to-expression maps remain unlearned. No dense gene cross-product.
"""

import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/home/machina/rico-controlstate-stopping-experiment")
HGNC_SHA = "54b5b60ab82d1640a66e98fb4eec2f30ba5807c2d5c684150f17f72554cd39aa"
REACTOME_SHA = "efedb0f6bd9fb788056d9f8ac1d5916b5efc25fbcd03606c618a051c46e7a4d7"
MITO_SHA = "fef0f6e4bc9231ec4a33fa02f6f1ae998e438735e5ece94e3efbdc7728b92dff"
CORUM_SHA = "b2648183c4f515c05c986ee80d749b7f9dae39fb7d4538f6cac5c0d20c4d45f1"
CATALOG_SHA = "5b7aa2c922f5bb46eceb9dafc02621d0c4170b1f2dc16d0ad5c57a62dd4786c2"
IDENTITY_MAP_SHA = "4f463824e3c71637a763d497e736622cd1760464742712f93858118c3020319c"
TRANSCRIPT_MAP_SHA = "105df5d7371e7613895c2ae79abb1f222fc35811ae7f438e114ed8e2734d2950"
RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
PHYSICAL = {
    "Protein",
    "Complex",
    "PhysicalEntity",
    "Rna",
    "Dna",
    "SmallMolecule",
    "RnaRegion",
    "DnaRegion",
}
REACTIONS = {
    "BiochemicalReaction",
    "Transport",
    "TransportWithBiochemicalReaction",
    "ComplexAssembly",
    "Degradation",
    "TemplateReaction",
    "Conversion",
}
CONTROLS = {"Catalysis", "Control", "Modulation", "TemplateReactionRegulation"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def write_jsonl(path, rows):
    # Deterministic gzip headers support reproducible content hashes.
    with (
        Path(path).open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f,
    ):
        for row in rows:
            f.write(
                (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
            )


def parse_biopax(stream):
    records = {}
    depth = 0
    for event, e in ET.iterparse(stream, events=("start", "end")):
        if event == "start":
            depth += 1
            if depth == 1:
                root = e
            continue
        if depth == 2:
            key = e.get(RDF + "ID") or e.get(RDF + "about", "").split("#")[-1]
            if key:
                row = {
                    "id": key,
                    "type": e.tag.split("}")[-1],
                    "refs": {},
                    "values": {},
                }
                for child in e:
                    prop = child.tag.split("}")[-1]
                    ref = child.get(RDF + "resource")
                    if ref is not None:
                        row["refs"].setdefault(prop, []).append(ref.split("#")[-1])
                    elif child.text is not None:
                        row["values"].setdefault(prop, []).append(child.text)
                records[key] = row
            root.clear()
        depth -= 1
    return records


def closure(records, key, predicate):
    seen, stack = set(), [key]
    while stack:
        item = stack.pop()
        if item in seen:
            continue
        seen.add(item)
        stack.extend(records.get(item, {}).get("refs", {}).get(predicate, []))
    return seen


def control_sign(row):
    value = row["values"].get("controlType", [""])[0]
    if value == "ACTIVATION":
        return 1, True
    if value == "INHIBITION":
        return -1, True
    return 0, False


def reaction_sides(row):
    refs = row["refs"]
    direction = row["values"].get("conversionDirection", ["LEFT-TO-RIGHT"])[0]
    left, right = refs.get("left", []), refs.get("right", [])
    if direction == "RIGHT-TO-LEFT":
        left, right = right, left
    return left, right + refs.get("product", []), direction == "REVERSIBLE"


def fit_support(members, fit_ids, excluded):
    return sorted((set(members) & fit_ids) - {excluded})


def main():
    # Use the repository's identity contract. The remote invocation pins its
    # source tree through PYTHONPATH; local execution uses this checkout.
    local_src = Path(__file__).resolve().parents[1] / "src"
    if local_src.is_dir():
        sys.path.insert(0, str(local_src))
    from rico.domain.identifiers import (
        K562PerturbationIdentityMap,
        _index_hgnc_records,
        _resolve_hgnc_record,
    )
    from rico.identifiers import GeneCatalog, GeneIdentity, load_gene_catalog

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.out / "raw"
    sources = {}

    def authenticate(path, expected):
        actual = sha(path)
        assert actual == expected, (str(path), actual, expected)
        sources[str(path)] = actual

    base_path = args.base / "activity_graph.npz"
    receipt = json.loads((args.base / "graph_receipt.json").read_text())
    authenticate(base_path, receipt["graph_sha256"])
    base = np.load(base_path, allow_pickle=False)
    # NPZ access decompresses on every indexing operation. Materialize these
    # identifier/coverage arrays once; never reopen an archive per gene.
    graph_hgnc = base["hgnc_ids"].astype(str)
    output_nodes = base["output_nodes"]
    has_path = base["has_usable_path"]
    split_nodes = {s: base["nodes_" + s] for s in ("fit", "tune", "hold")}
    hgnc = (
        args.root
        / f"graph_context_prior_recovery/36095850817/payloads/{HGNC_SHA}/hgnc_complete_set.json"
    )
    corum = args.root / "direct_mil_identity/sources_v1/corum_memberships.json"
    authenticate(hgnc, HGNC_SHA)
    recovered = args.root / "graph_context_prior_recovery/36095850817/payloads"
    catalog_path = recovered / CATALOG_SHA / "gene_catalog.json"
    identity_path = recovered / IDENTITY_MAP_SHA / "perturbation_identity_map.json"
    authenticate(catalog_path, CATALOG_SHA)
    authenticate(identity_path, IDENTITY_MAP_SHA)
    catalog = load_gene_catalog(catalog_path)
    identity_map = K562PerturbationIdentityMap.model_validate_json(
        identity_path.read_bytes()
    )
    catalog_by_id = {g.hgnc_id: g for g in catalog.genes}
    labels = {
        label.casefold(): g.hgnc_id
        for g in catalog.genes
        for label in (g.symbol, *g.aliases)
    }
    for row in identity_map.records:
        assert row.hgnc_id in catalog_by_id
        assert labels[row.source_label.casefold()] == row.hgnc_id
    split_identity_matches = 0
    for split, nodes in split_nodes.items():
        for label, gene in zip(base["perts_" + split].astype(str), graph_hgnc[nodes]):
            assert labels[label.casefold()] == gene, (
                "canonical identity mismatch",
                label,
                gene,
            )
            split_identity_matches += 1
    assert split_identity_matches == len(catalog.genes) == 2057
    authenticate(corum, CORUM_SHA)
    authenticate(raw / "reactome97_biopax.zip", REACTOME_SHA)
    authenticate(raw / "Human.MitoPathways3.0.gmx", MITO_SHA)
    transcript_receipt = json.loads(
        (raw / "ensembl_transcript_parents.receipt.json").read_text()
    )
    assert transcript_receipt["sha256"] == TRANSCRIPT_MAP_SHA
    authenticate(raw / "ensembl_transcript_parents.json", TRANSCRIPT_MAP_SHA)
    transcripts = json.loads((raw / "ensembl_transcript_parents.json").read_text())[
        "records"
    ]
    docs = json.loads(hgnc.read_text())["response"]["docs"]
    symbol = {d["hgnc_id"]: d["symbol"] for d in docs}
    exact = {v: k for k, v in symbol.items()}
    approved, previous, alias_index, _ = _index_hgnc_records(docs)
    uniprot, ensembl = defaultdict(set), defaultdict(set)
    for d in docs:
        for u in d.get("uniprot_ids", []):
            uniprot[u].add(d["hgnc_id"])
        if d.get("ensembl_gene_id"):
            ensembl[d["ensembl_gene_id"]].add(d["hgnc_id"])

    def resolve(name):
        try:
            record, _ = _resolve_hgnc_record(
                name, "", approved=approved, previous=previous, aliases=alias_index
            )
            return record["hgnc_id"]
        except ValueError:
            return None

    with zipfile.ZipFile(raw / "reactome97_biopax.zip") as z:
        with z.open("Homo_sapiens.owl") as f:
            records = parse_biopax(f)
    print(f"Parsed {len(records)} BioPAX records", flush=True)
    write_jsonl(
        args.out / "biopax_records.jsonl.gz", (records[k] for k in sorted(records))
    )

    def title(key):
        r = records.get(key, {})
        return r.get("values", {}).get("displayName", [key])[0]

    def stable(key):
        for x in records.get(key, {}).get("refs", {}).get("xref", []):
            v = records.get(x, {}).get("values", {})
            for value in v.get("id", []):
                if value.startswith("R-HSA-"):
                    return value.split(".")[0]
        return "REACTOME97:" + key

    # Map sequence references, never map a complex name as a single protein.
    refgenes, unmapped_refs, ambiguous_refs, reference_mapping_method = {}, [], [], {}

    def human_reference(row):
        for organism in row["refs"].get("organism", []):
            org = records.get(organism, {})
            if "Homo sapiens" in org.get("values", {}).get("name", []):
                return True
            for x in org.get("refs", {}).get("xref", []):
                if "9606" in records.get(x, {}).get("values", {}).get("id", []):
                    return True
        return False

    for key, row in records.items():
        if row["type"] not in {"ProteinReference", "RnaReference", "DnaReference"}:
            continue
        matches = set()
        method = "reference_accession"
        for x in row["refs"].get("xref", []):
            v = records.get(x, {}).get("values", {})
            db = " ".join(v.get("db", [])).lower()
            for value in v.get("id", []):
                if db == "uniprot":
                    matches.update(uniprot[value.split("-")[0]])
                elif value.startswith("ENSG"):
                    matches.update(ensembl[value.split(".")[0]])
                elif value.startswith("ENST") and human_reference(row):
                    record = transcripts.get(value.split(".")[0])
                    if (
                        record
                        and record.get("species") == "homo_sapiens"
                        and record.get("object_type") == "Transcript"
                    ):
                        matches.update(ensembl[record.get("Parent", "")])
                        method = "ensembl_transcript_parent_accession"
                elif value.startswith("HGNC:") and value in symbol:
                    matches.add(value)
        if not matches:
            # ENST references often carry their ENSG identity in the source name.
            method = "explicit_ensembl_gene_in_reference_name"
            for value in row["values"].get("name", []):
                for gene in re.findall(r"ENSG\d+", value):
                    matches.update(ensembl[gene])
        # No display-name fallback. Retired/unmapped ENSTs stay unresolved.
        # No name fallback for nonhuman proteins in the human pathway export.
        if len(matches) == 1:
            refgenes[key] = matches
            reference_mapping_method[key] = method
        elif matches:
            ambiguous_refs.append(key)
        else:
            unmapped_refs.append(key)

    cache, cycles = {}, set()

    def genes(key, visiting=frozenset()):
        if key in cache:
            return cache[key]
        if key in visiting:
            cycles.add(key)
            return frozenset()
        row = records.get(key, {})
        result = set(refgenes.get(key, set()))
        for relation in (
            "entityReference",
            "component",
            "memberPhysicalEntity",
            "memberEntityReference",
        ):
            for child in row.get("refs", {}).get(relation, []):
                result.update(genes(child, visiting | {key}))
        cache[key] = frozenset(result)
        return cache[key]

    # Disease reactions and TP53-dependent processes require separate K562 review.
    disease = set()
    for key, row in records.items():
        if row["type"] == "Pathway" and stable(key) == "R-HSA-1643685":
            disease.update(closure(records, key, "pathwayComponent"))
    tp53 = exact["TP53"]
    controls = defaultdict(list)
    for key, row in records.items():
        if row["type"] in CONTROLS:
            for target in row["refs"].get("controlled", []):
                controls[target].append(key)

    processes, assignments, exclusions = {}, {}, Counter()

    def assign(gene, process, role, witness):
        if gene in symbol:
            assignments.setdefault((gene, process, role), witness)

    output_ids = set(graph_hgnc[output_nodes])
    physical_keys = {k for k, r in records.items() if r["type"] in PHYSICAL}
    graph_keys = sorted(
        physical_keys
        | {k for k, r in records.items() if r["type"] in REACTIONS | CONTROLS}
    )
    node_axis = {k: i for i, k in enumerate(graph_keys)}
    typed_edges = []

    def edge(a, b, role, sign=0, known=False):
        if a in node_axis and b in node_axis:
            typed_edges.append((node_axis[a], node_axis[b], role, sign, known))

    for key in graph_keys:
        row = records[key]
        for child in row["refs"].get("component", []):
            edge(child, key, "complex_component")
        for child in row["refs"].get("memberPhysicalEntity", []):
            edge(child, key, "entity_set_member")
        if row["type"] in CONTROLS:
            sign, known = control_sign(row)
            for controller in row["refs"].get("controller", []):
                edge(controller, key, "controller")
            for target in row["refs"].get("controlled", []):
                edge(key, target, "controls_reaction_or_control", sign, known)
            for comment in row["values"].get("comment", []):
                for unit in re.findall(r"activeUnit: #([A-Za-z0-9]+)", comment):
                    edge(unit, key, "catalytic_active_unit")
        if row["type"] not in REACTIONS:
            continue
        left, right, reversible = reaction_sides(row)
        for child in left:
            edge(child, key, "reaction_input")
        for child in right:
            edge(key, child, "reaction_output")
        if reversible:
            for child in right:
                edge(child, key, "reversible_input")
            for child in left:
                edge(key, child, "reversible_output")
        candidates = []
        for control in controls[key]:
            c = records[control]
            role = (
                "catalyst_component"
                if c["type"] == "Catalysis"
                else "regulator_component"
            )
            for entity in c["refs"].get("controller", []):
                for gene in genes(entity):
                    candidates.append((gene, role, [entity, control, key]))
        # Inputs carry a participation assertion, not a catalytic assertion.
        for entity in left + (right if reversible else []):
            for gene in genes(entity):
                candidates.append((gene, "reaction_input_component", [entity, key]))
        if key in disease:
            exclusions["disease_reactions"] += 1
            continue
        if any(g == tp53 for g, _, _ in candidates):
            exclusions["tp53_involved_reactions"] += 1
            continue
        if not candidates:
            continue
        # Products must themselves be RNA (or RNA sets). A protein product or
        # RNA-containing complex is not automatically a transcript-abundance edge.
        rna_targets = sorted(
            {
                g
                for e in right
                if records[e]["type"] in {"Rna", "RnaRegion"}
                for g in genes(e)
                if g in output_ids
            }
        )
        pid = "REACTOME:" + key
        processes[pid] = {
            "id": pid,
            "source": "reactome97",
            "source_id": stable(key),
            "label": title(key),
            "kind": "reaction_activity",
            "candidate_rna_targets": rna_targets,
            "output_effect": "unknown",
            "k562_specificity": "unverified",
            "biopax_id": key,
        }
        for gene, role, witness in candidates:
            assign(gene, pid, role, witness)

    # CORUM composition is retained as composition. No AND, sign, or activity
    # name is fabricated from this archived membership-only export.
    for row in json.loads(corum.read_text()):
        pid = "CORUM:" + row["complex"]
        processes[pid] = {
            "id": pid,
            "source": "corum",
            "source_id": row["complex"],
            "label": row["complex"],
            "kind": "complex_activity_uncharacterized",
            "composition_logic": "not_encoded_in_archive",
            "candidate_rna_targets": [],
            "output_effect": "unknown",
        }
        for gene in row["global_members"]:
            assign(gene, pid, "complex_membership", [row["complex"]])

    with (raw / "Human.MitoPathways3.0.gmx").open() as f:
        matrix = list(csv.reader(f, delimiter="\t"))
    # GMX columns: name, description, then genes. Keep all source columns in
    # metadata; exclude broad parents from the trainable incidence below.
    broad = {
        "Mitochondrial_central_dogma",
        "Protein_import_sorting_and_homeostasis",
        "Protein_homeostasis",
        "OXPHOS",
        "Metabolism",
        "Signaling",
    }
    for i, name in enumerate(matrix[0]):
        pid = "MITOPATH:" + name
        members = {resolve(row[i]) for row in matrix[2:] if len(row) > i and row[i]}
        members.discard(None)
        processes[pid] = {
            "id": pid,
            "source": "mitocarta3",
            "source_id": name,
            "label": name.replace("_", " "),
            "kind": "process_assignment",
            "broad_parent_excluded": name in broad,
            "candidate_rna_targets": [],
            "output_effect": "unknown",
        }
        if name not in broad:
            for gene in members:
                assign(gene, pid, "mitochondrial_process_membership", [name])

    process_members, gene_processes = defaultdict(set), defaultdict(set)
    gene_roles = defaultdict(lambda: defaultdict(set))
    for gene, pid, role in assignments:
        process_members[pid].add(gene)
        gene_processes[gene].add(pid)
        gene_roles[gene][pid].add(role)
    perts = {s: list(base["perts_" + s].astype(str)) for s in ("fit", "tune", "hold")}
    ids = {s: graph_hgnc[split_nodes[s]].tolist() for s in perts}
    assert [len(ids[s]) for s in perts] == [1703, 82, 272]
    assert len(set(sum(ids.values(), []))) == 2057
    fit_ids = set(ids["fit"])
    for pid, p in processes.items():
        p["mapped_members"] = sorted(process_members[pid])
        p["fit_members"] = sorted(process_members[pid] & fit_ids)
        p["fit_member_count"] = len(p["fit_members"])

    ledger, summary = [], {}
    for split, names in perts.items():
        rows = []
        for name, gene, node in zip(names, ids[split], split_nodes[split]):
            choices = sorted(gene_processes[gene])
            support = {
                p: fit_support(process_members[p], fit_ids, gene) for p in choices
            }
            shared = [p for p in choices if len(support[p]) >= 2]
            # A substrate's own RNA product is not regulator-to-expression evidence.
            terminal = [
                p
                for p in choices
                if processes[p]["candidate_rna_targets"]
                and gene_roles[gene][p] & {"catalyst_component", "regulator_component"}
            ]
            old = bool(has_path[node])
            controller = [
                p
                for p in choices
                if gene_roles[gene][p] & {"catalyst_component", "regulator_component"}
            ]
            best = sorted(
                shared or choices,
                key=lambda p: (
                    not bool(
                        gene_roles[gene][p]
                        & {"catalyst_component", "regulator_component"}
                    ),
                    processes[p]["source"] == "corum",
                    len(process_members[p]),
                    p,
                ),
            )[:3]
            witnesses = []
            for p in best:
                role = sorted(gene_roles[gene][p])[0]
                witnesses.append(
                    {
                        "process_id": p,
                        "source_id": processes[p]["source_id"],
                        "label": processes[p]["label"],
                        "role": role,
                        "source_entities": assignments[gene, p, role],
                        "other_fit_count": len(support[p]),
                        "other_fit_examples": [symbol[g] for g in support[p][:5]],
                    }
                )
            row = {
                "split": split,
                "perturbation": name,
                "hgnc_id": gene,
                "existing_candidate_route": old,
                "process_assignment": bool(choices),
                "reactome_controller_assignment": bool(controller),
                "shared_process_ge2_other_fit": bool(shared),
                "candidate_direct_rna_product_route": bool(terminal),
                "new_candidate_direct_rna_product_route": bool(terminal) and not old,
                "sources": sorted({processes[p]["source"] for p in choices}),
                "process_ids": choices,
                "fit_supported_process_ids": shared,
                "candidate_rna_process_ids": terminal,
                "witnesses": witnesses,
                "missing_step": (
                    "process_assignment"
                    if not choices
                    else "validate_net_expression_effect"
                    if terminal
                    else "downstream_effect_to_be_learned_from_FIT"
                    if shared
                    else "downstream_effect_and_additional_FIT_support"
                ),
            }
            rows.append(row)
        ledger.extend(rows)
        disconnected = [r for r in rows if not r["existing_candidate_route"]]
        keys = [
            "process_assignment",
            "reactome_controller_assignment",
            "shared_process_ge2_other_fit",
            "candidate_direct_rna_product_route",
            "new_candidate_direct_rna_product_route",
        ]
        summary[split] = {
            "total": len(rows),
            "previously_disconnected": len(disconnected),
            "all": {k: sum(r[k] for r in rows) for k in keys},
            "previously_disconnected_subset": {
                k: sum(r[k] for r in disconnected) for k in keys
            },
            "still_without_process_assignment": [
                r["perturbation"] for r in disconnected if not r["process_assignment"]
            ],
        }

    write_jsonl(
        args.out / "processes.jsonl.gz", (processes[p] for p in sorted(processes))
    )
    write_jsonl(
        args.out / "gene_process_assignments.jsonl.gz",
        (
            {"gene": g, "process": p, "role": role, "witness": assignments[g, p, role]}
            for g, p, role in sorted(assignments)
        ),
    )
    (args.out / "coverage_ledger.json").write_text(json.dumps(ledger, indent=2) + "\n")
    with (args.out / "coverage_ledger.tsv").open("w") as f:
        columns = [
            "split",
            "perturbation",
            "hgnc_id",
            "existing_candidate_route",
            "process_assignment",
            "reactome_controller_assignment",
            "shared_process_ge2_other_fit",
            "candidate_direct_rna_product_route",
            "missing_step",
        ]
        writer = csv.DictWriter(f, columns, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ledger)

    # COO arrays are ready for one device transfer and vectorized gather/scatter.
    # They encode assertions, not default message weights or expression signs.
    gene_axis = {g: i for i, g in enumerate(sorted(gene_processes))}
    proc_axis = {p: i for i, p in enumerate(sorted(processes))}
    roles = sorted({r for _, _, r in assignments})
    role_axis = {r: i for i, r in enumerate(roles)}
    # Extend the same GeneCatalog schema for intermediate genes while preserving
    # every authoritative target record byte-for-field. Ambiguous secondary
    # accessions remain unknown, rather than selecting one of their gene owners.
    documents = {d["hgnc_id"]: d for d in docs}
    all_gene_ids = (
        set(gene_axis) | set(catalog_by_id) | (set(graph_hgnc) & set(documents))
    )
    ensembl_counts = Counter(documents[g].get("ensembl_gene_id") for g in all_gene_ids)
    entrez_counts = Counter(documents[g].get("entrez_id") for g in all_gene_ids)
    extended, secondary_ambiguities = [], []
    for gene in sorted(all_gene_ids):
        if gene in catalog_by_id:
            extended.append(catalog_by_id[gene])
            continue
        d = documents[gene]
        ens, entrez = d.get("ensembl_gene_id"), d.get("entrez_id")
        if ens and ensembl_counts[ens] > 1:
            secondary_ambiguities.append(
                {"hgnc_id": gene, "field": "ensembl_gene_id", "value": ens}
            )
            ens = None
        if entrez and entrez_counts[entrez] > 1:
            secondary_ambiguities.append(
                {"hgnc_id": gene, "field": "entrez_gene_id", "value": entrez}
            )
            entrez = None
        extended.append(
            GeneIdentity(
                hgnc_id=gene,
                symbol=d["symbol"],
                ensembl_gene_id=ens,
                entrez_gene_id=entrez,
                biotype=d["locus_type"],
            )
        )
    extended_catalog = GeneCatalog(genes=tuple(extended))
    (args.out / "gene_catalog_extended.json").write_text(
        extended_catalog.model_dump_json(indent=2) + "\n"
    )
    ordered = sorted(assignments)
    edge_roles = sorted({e[2] for e in typed_edges})
    edge_role_axis = {r: i for i, r in enumerate(edge_roles)}
    np.savez_compressed(
        args.out / "process_activity_graph.npz",
        gene_ids=np.array(list(gene_axis)),
        process_ids=np.array(list(proc_axis)),
        assignment_gene=np.array([gene_axis[g] for g, _, _ in ordered], dtype=np.int32),
        assignment_process=np.array(
            [proc_axis[p] for _, p, _ in ordered], dtype=np.int32
        ),
        assignment_role=np.array([role_axis[r] for _, _, r in ordered], dtype=np.int8),
        assignment_role_names=np.array(roles),
        node_ids=np.array(graph_keys),
        node_types=np.array([records[k]["type"] for k in graph_keys]),
        edge_source=np.array([e[0] for e in typed_edges], dtype=np.int32),
        edge_target=np.array([e[1] for e in typed_edges], dtype=np.int32),
        edge_role=np.array([edge_role_axis[e[2]] for e in typed_edges], dtype=np.int8),
        edge_role_names=np.array(edge_roles),
        edge_local_sign=np.array([e[3] for e in typed_edges], dtype=np.int8),
        edge_local_sign_known=np.array([e[4] for e in typed_edges], dtype=bool),
        node_in_disease_pathway=np.array([k in disease for k in graph_keys]),
        node_tp53_involved=np.array([tp53 in genes(k) for k in graph_keys]),
    )
    write_jsonl(
        args.out / "reference_gene_mapping.jsonl.gz",
        (
            {
                "reference": k,
                "hgnc_id": next(iter(refgenes[k])),
                "method": reference_mapping_method[k],
            }
            for k in sorted(refgenes)
        ),
    )
    artifacts = [
        "process_activity_graph.npz",
        "biopax_records.jsonl.gz",
        "processes.jsonl.gz",
        "gene_catalog_extended.json",
        "reference_gene_mapping.jsonl.gz",
        "gene_process_assignments.jsonl.gz",
        "coverage_ledger.json",
        "coverage_ledger.tsv",
    ]
    result = {
        "schema": "rico.process_activity.v1",
        "script_sha256": sha(__file__),
        "source_sha256": sources,
        "artifact_sha256": {p: sha(args.out / p) for p in artifacts},
        "source_releases": {
            "reactome": 97,
            "mitocarta": "3.0",
            "corum": "existing_pinned_archive",
        },
        "coverage": summary,
        "process_counts": dict(Counter(p["source"] for p in processes.values())),
        "biopax_type_counts": dict(Counter(r["type"] for r in records.values())),
        "typed_nodes": len(graph_keys),
        "typed_edges": len(typed_edges),
        "assignments": len(assignments),
        "mapped_sequence_references": len(refgenes),
        "reference_mapping_methods": dict(Counter(reference_mapping_method.values())),
        "canonical_identity_audit": {
            "gene_catalog_sha256": CATALOG_SHA,
            "perturbation_identity_map_sha256": IDENTITY_MAP_SHA,
            "split_identity_matches": split_identity_matches,
            "extended_catalog_gene_count": len(extended_catalog.genes),
            "target_records_preserved": True,
            "display_name_fallback_enabled": False,
            "shared_identifier_code_sha256": {
                "rico.identifiers": sha(sys.modules["rico.identifiers"].__file__),
                "rico.domain.identifiers": sha(
                    sys.modules["rico.domain.identifiers"].__file__
                ),
            },
            "secondary_accession_ambiguities": secondary_ambiguities,
            "transcript_lookup": transcript_receipt,
        },
        "unmapped_sequence_references": len(unmapped_refs),
        "ambiguous_sequence_references": ambiguous_refs,
        "composition_cycles": sorted(cycles),
        "context_exclusions": dict(exclusions),
        "settings": {
            "A": "curated_or_baseline_only",
            "B": "curated_or_baseline_only",
            "identical_this_build": True,
            "external_response_records_imported": 0,
        },
        "split_inputs": "Identifier arrays from authenticated existing graph only; no response arrays opened.",
        "semantics": {
            "complex_component": "composition; no equal averaging or universal essentiality",
            "entity_set_member": "alternative/candidate membership; not a required subunit",
            "local_sign": "effect on controlled reaction/control only, never expression sign",
            "shared_process": "at least 2 other FIT identities; learnability opportunity, not demonstrated generalization",
            "rna_product_route": "direct controller to explicitly mapped RNA product; net abundance effect unvalidated",
            "typed_graph": "contains full source assertions including inactive/context-excluded ones; active assignments are filtered",
        },
        "not_yet_added": [
            "Complex Portal (FTP timed out)",
            "GO-CAM causal activities",
            "K562 eCLIP target edges",
            "source-verified machinery-to-stress bridges",
            "external response data",
            "baseline expression/compartment feasibility filtering",
        ],
        "trained": False,
        "elapsed_seconds": time.perf_counter() - start,
    }
    (args.out / "graph_receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "coverage": summary,
                "process_counts": result["process_counts"],
                "seconds": result["elapsed_seconds"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
