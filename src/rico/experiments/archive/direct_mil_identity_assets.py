"""Source-owned identity inputs; numerical execution requires the Actions L4.

Reuse checksum-qualified source records, never a previous learned identity.
Resolve genes globally before subsetting. Preserve typed evidence and masks.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import torch

from rico.experiments.archive import direct_mil_prior_dedup as d

c, R, EXP = d.c, d.R, d.EXP
GLOBAL = EXP / "graph_context_cloud_features/fixed_intrinsics_v1"
PIN = "configs/frozen_direct_mil_ppi_only_source_candidate_2026-09-27.json"
GLOBAL_REV = "e4b07ba4132bb7814f74832cb7fb6596733ae6e598e54746476297b269ca72f4"
MODERN_REV = "d140e59060ccf48b21023bd3315cf7e3d987b0ed9e131de4e2233782319c0018"
GRN_REV = "044dfd263b89289e349c6646279192c8f200a56ad2cc09114708b623aa352b7a"
BUCKET = "mantra-mlfg-prod-uscentral1-8e7a"
COMPARTMENTS = (
    "cytosol",
    "nucleus",
    "mitochondrion",
    "secretory-pathway",
    "membrane",
    "extracellular",
)


def fetch_snapshot_files(out, revision, wanted):
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef

    out.mkdir(parents=True, exist_ok=True)
    provider = GcsProvider(out, BUCKET)
    snap = GcsStageResultSnapshotRef(
        kind="gcs",
        bucket=BUCKET,
        prefix="viper",
        owner="pvd232",
        workspace="rico_rebuild",
        revision=revision,
    )
    files = list(provider.list_files(snap))
    records = []
    for name in wanted:
        matches = [v for v in files if v.path.endswith("/" + name)]
        assert len(matches) == 1, (name, len(matches))
        entry = matches[0]
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            provider.fetch_to_path(provider.file_ref(snap, entry.path), entry, dest)
        assert c.base.sha(dest) == entry.sha256, name
        records.append(
            {
                "local": str(dest),
                "sha256": entry.sha256,
                "path": entry.path,
                "snapshot": snap.model_dump(mode="json"),
            }
        )
    return records


def baseline(out):
    pin = c.panel.read_json(PIN)
    root = EXP / "direct_mil_dedup/36347941028-1"
    data = d.arm_data(root / "descriptors/source_ppi_only")
    folder = root / "arms/source_ppi_only_s123460"
    assert (
        c.base.sha(folder / "model.pt")
        == pin["per_seed"]["123460"]["checkpoint_sha256"]
    )
    assert (
        c.base.sha(folder / "hold.npz")
        == pin["per_seed"]["123460"]["HOLD_prediction_sha256"]
    )
    model = c.a.learning.initialize({"seed": 123460}, data)
    model.load_state_dict(
        torch.load(folder / "model.pt", map_location="cuda", weights_only=False)[
            "state_dict"
        ]
    )
    model.eval()
    predictions, _ = c.pop.predict(model, data)
    for sp in d.SPLITS:
        for key, value in c.load(folder / (sp + ".npz")).items():
            np.testing.assert_array_equal(predictions[sp][key], value)
    c.write(
        out / "baseline_replay.json",
        {
            "verified": True,
            "maximum_absolute_error": 0.0,
            "config": PIN,
            "TUNE_PD": pin["metrics"]["canonical_TUNE"],
            "HOLD_PD": pin["metrics"]["canonical_HOLD"],
            "checkpoint_sha256": c.base.sha(folder / "model.pt"),
        },
    )
    print("IDENTITY_BASELINE_EXACT", pin["metrics"]["canonical_HOLD"], flush=True)


def binary_features(membership, row_count):
    terms = sorted(membership)
    values = np.zeros((row_count, len(terms)), np.float32)
    for j, term in enumerate(terms):
        values[list(membership[term]), j] = 1.0
    return values, np.asarray(terms)


def cap_incoming(pairs, weights, n, k=20):
    """TxPert top-k incoming policy, deterministic canonical-ID tie break."""
    by_dest = defaultdict(list)
    for pair, weight in zip(pairs, weights):
        a, b = map(int, pair)
        if a != b and weight > 0:
            by_dest[b].append((a, float(weight)))
    chosen = []
    for b in range(n):
        chosen.extend(
            (a, b) for a, _ in sorted(by_dest[b], key=lambda v: (-v[1], v[0]))[:k]
        )
    return np.asarray(sorted(set(chosen)), dtype=np.int64).reshape(-1, 2).T


def source_rows(args):
    cloud = c.panel.read_json(GLOBAL / "cloud_snapshot.ref.json")
    assert (
        cloud["all_cloud_files_verified"]
        and cloud["snapshot"]["revision"] == GLOBAL_REV
    )
    cloud_files = {v["relative_path"]: v for v in cloud["files"]}
    records = []

    def global_file(name):
        path = GLOBAL / name
        receipt = cloud_files[name]
        assert c.base.sha(path) == receipt["sha256"], name
        records.append({"local": str(path), **receipt})
        return path

    catalog = c.panel.read_json(global_file("full_catalog.json"))["genes"]
    policy = c.panel.read_json(global_file("identifier_policy.json"))
    assert "globally unique" in policy["policy"]
    # The pinned catalog includes the complete HGNC universe, not just targets.
    assert len(catalog) > 40000
    ids = np.asarray([g["hgnc_id"] for g in catalog])
    symbols = {g["symbol"].upper(): i for i, g in enumerate(catalog)}
    for i, g in enumerate(catalog):
        for alias in g["aliases"]:
            assert alias.upper() not in symbols or symbols[alias.upper()] == i
            symbols[alias.upper()] = i
    x = c.load(d.SOURCE / "source_arrays.npz")
    axis = {str(v): i for i, v in enumerate(x["hgnc_ids"])}
    n = len(axis)
    assert n == 2057
    full_to_target = np.array([axis.get(str(h), -1) for h in ids], dtype=np.int64)
    for name in ("MED1", "MBD4", "NEDD4"):
        assert catalog[symbols[name]]["symbol"] == name

    def resolve_symbol(value):
        i = symbols.get(str(value).strip().upper())
        return None if i is None else catalog[i]["hgnc_id"]

    sources = c.panel.read_json(global_file("source_manifest.json"))
    upstream = c.panel.read_json(global_file("upstream_source_manifest.json"))

    def raw_file(rec):
        path = Path(rec.get("materialized_path") or rec["local"])
        assert path.exists() and c.base.sha(path) == rec["identity"]["sha256"]
        records.append(rec)
        return path

    hgnc_path = raw_file(sources["download_hgnc_complete_set/source"])
    docs = json.loads(hgnc_path.read_text())["response"]["docs"]
    byid = {v["hgnc_id"]: v for v in docs}
    accessions = defaultdict(set)
    for row in docs:
        for u in row.get("uniprot_ids", []):
            accessions[u].add(row["hgnc_id"])
    accession_id = {u: next(iter(h)) for u, h in accessions.items() if len(h) == 1}
    uniprot_to_target = {u: axis[h] for u, h in accession_id.items() if h in axis}
    entrez_to_target = {
        str(byid[h]["entrez_id"]): i
        for h, i in axis.items()
        if byid[h].get("entrez_id")
    }

    features, vocab = {}, {}
    groups = defaultdict(set)
    for h, i in axis.items():
        for term in byid[h].get("gene_group", []):
            groups[term].add(i)
    features["family"], vocab["family"] = binary_features(groups, n)
    go, pfam = defaultdict(set), defaultdict(set)
    for name in sorted(cloud_files):
        if not name.startswith("uniprot_sources/") or not name.endswith(".tsv"):
            continue
        for row in csv.DictReader(global_file(name).open(), delimiter="\t"):
            i = uniprot_to_target.get(row["Entry"])
            if i is None:
                continue
            for field in (
                "Gene Ontology (molecular function)",
                "Gene Ontology (biological process)",
                "Gene Ontology (cellular component)",
            ):
                for term in re.findall(r"GO:\d+", row[field]):
                    go[term].add(i)
            for term in row["Pfam"].split(";"):
                if term.strip():
                    pfam[term.strip()].add(i)
    go_matrix, vocab["go"] = binary_features(go, n)
    features["domain"], vocab["domain"] = binary_features(pfam, n)
    assert go_matrix.shape[1] > 1000 and features["domain"].shape[1] > 100

    raw = args.out / "raw"
    modern = fetch_snapshot_files(
        raw,
        MODERN_REV,
        (
            "NCBI2Reactome_All_Levels.txt",
            "uniprot_reviewed_human_sequences.tsv",
            "sequence_inputs.json",
        ),
    )
    records.extend(modern)
    pathways = defaultdict(set)
    for line in (raw / "NCBI2Reactome_All_Levels.txt").open():
        row = line.rstrip("\n").split("\t")
        if len(row) >= 6 and row[-1] == "Homo sapiens" and row[0] in entrez_to_target:
            pathways[row[1]].add(entrez_to_target[row[0]])
    features["reactome"], vocab["reactome"] = binary_features(pathways, n)

    loc = np.zeros((n, len(COMPARTMENTS)), np.float32)
    source = raw_file(upstream["download_comppi_localizations_localizations/source"])
    with gzip.open(source, "rt") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["TaxID"] != "9606":
                continue
            primary = row["Protein Name"].strip()
            h = accession_id.get(primary) or resolve_symbol(primary)
            if h is None:
                choices = {
                    accession_id.get(t) or resolve_symbol(t)
                    for t in re.split(r"[|;,\s]+", row["Synonyms"])
                }
                choices.discard(None)
                h = next(iter(choices)) if len(choices) == 1 else None
            if h not in axis:
                continue
            for token in row["Major Loc With Loc Score"].split("|"):
                if ":" not in token:
                    continue
                compartment, score = token.split(":", 1)
                if compartment.lower() in COMPARTMENTS:
                    j = COMPARTMENTS.index(compartment.lower())
                    loc[axis[h], j] = max(loc[axis[h], j], float(score))
    features["localization"], vocab["localization"] = loc, np.asarray(COMPARTMENTS)

    # Reuse raw pretrained ESM outputs only when the globally mapped sequence
    # agrees exactly. Changed assignments are recomputed, never relabeled.
    seq_by_acc = {
        r["Entry"]: r["Sequence"]
        for r in csv.DictReader(
            (raw / "uniprot_reviewed_human_sequences.tsv").open(), delimiter="\t"
        )
    }
    chosen_seq, chosen_acc = [], []
    for h in x["hgnc_ids"]:
        candidates = sorted(
            u
            for u in byid[str(h)].get("uniprot_ids", [])
            if accession_id.get(u) == str(h) and u in seq_by_acc
        )
        acc = candidates[0] if candidates else None
        chosen_acc.append(acc)
        chosen_seq.append(seq_by_acc[acc] if acc else None)
    old_seq = c.panel.read_json(raw / "sequence_inputs.json")
    old_emb = c.load(d.SOURCE / "esmc_embeddings.npz")
    assert (
        c.base.sha(d.SOURCE / "esmc_embeddings.npz")
        == c.panel.read_json(d.SOURCE / "esmc_receipt.json")["embedding_sha256"]
    )
    np.testing.assert_array_equal(old_emb["names"], x["names"])
    assert old_seq["names"] == x["names"].tolist()
    esm = old_emb["E"].copy()
    changed = [
        i for i, (a, b) in enumerate(zip(chosen_seq, old_seq["sequences"])) if a != b
    ]
    active = [i for i in changed if chosen_seq[i]]
    for i in changed:
        esm[i] = 0.0
    if active:
        from esm.models.esmc import ESMC
        from esm.sdk.api import ESMProtein, LogitsConfig
        from esm.tokenization import get_esmc_model_tokenizers

        assert c.base.sha(d.m.sources.MODEL) == d.m.sources.MODEL_SHA
        c.base.seed_all(0)
        with torch.device("cuda"):
            model = ESMC(
                d_model=960,
                n_heads=15,
                n_layers=30,
                tokenizer=get_esmc_model_tokenizers(),
                use_flash_attn=False,
            ).eval()
        model.load_state_dict(
            torch.load(d.m.sources.MODEL, map_location="cuda", weights_only=True)
        )
        for i in active:
            sequence = "".join(chosen_seq[i].split()).upper()[:512]
            with torch.no_grad():
                arr = (
                    model.logits(
                        model.encode(ESMProtein(sequence=sequence)),
                        LogitsConfig(return_embeddings=True),
                    )
                    .embeddings.detach()
                    .float()
                    .cpu()
                    .numpy()
                )
            if arr.ndim == 3:
                arr = arr[0]
            esm[i] = arr[1:-1].mean(0)
        del model
        torch.cuda.empty_cache()
    features["sequence"] = esm
    c.write(
        args.out / "sequence_mapping.json",
        {
            "accessions": chosen_acc,
            "changed_rows": changed,
            "recomputed_rows": active,
            "missing_rows": [i for i, s in enumerate(chosen_seq) if not s],
            "policy": "Globally unique HGNC UniProt accession only; lexical reviewed-accession tie break; no target-restricted alias rescue",
            "pretrained_model_sha256": d.m.sources.MODEL_SHA,
            "old_embeddings_sha256": c.base.sha(d.SOURCE / "esmc_embeddings.npz"),
        },
    )

    # Physical sources are merged once; source flags retain provenance, not
    # independent-experiment counts. ComplexPortal gets its own co-complex type.
    pair_sources = defaultdict(set)
    cp_pairs = set()
    provider_names = (
        "biogrid",
        "intact",
        "huri",
        "apid",
        "complex_portal",
        "comppi_interactions",
    )
    for j, provider in enumerate(provider_names):
        z = c.load(global_file(f"edges_{j}.npz"))
        valid = (z["a"] >= 0) & (z["b"] >= 0)
        a, b = full_to_target[z["a"][valid]], full_to_target[z["b"][valid]]
        keep = (a >= 0) & (b >= 0) & (a != b)
        for ia, ib in zip(a[keep], b[keep]):
            pair = tuple(sorted((int(ia), int(ib))))
            if provider == "complex_portal":
                cp_pairs.add(pair)
            else:
                pair_sources[pair].add(provider)
    pairs, weights = [], []
    for (a, b), providers in sorted(pair_sources.items()):
        pairs.extend(((a, b), (b, a)))
        weights.extend((len(providers), len(providers)))
    relations = {
        "ppi": cap_incoming(pairs, weights, n),
        "complex_portal": np.asarray(
            sorted(cp_pairs | {(b, a) for a, b in cp_pairs}), dtype=np.int64
        )
        .reshape(-1, 2)
        .T,
    }
    c.write(
        args.out / "ppi_evidence.json",
        [
            {"source": a, "target": b, "providers": sorted(v)}
            for (a, b), v in sorted(pair_sources.items())
        ],
    )

    # GO is a functional-similarity relation, not a physical edge claim.
    intersection = go_matrix @ go_matrix.T
    count = go_matrix.sum(1)
    jac = intersection / np.maximum(count[:, None] + count[None, :] - intersection, 1)
    np.fill_diagonal(jac, 0.0)
    go_pairs, go_weights = [], []
    for target in range(n):
        selected = np.lexsort((np.arange(n), -jac[:, target]))[:20]
        for source in selected[jac[selected, target] > 0]:
            go_pairs.append((int(source), target))
            go_weights.append(float(jac[source, target]))
    relations["go"] = cap_incoming(go_pairs, go_weights, n)

    source = raw_file(upstream["download_corum_complexes/source"])
    root = ET.fromstring(gzip.open(source, "rb").read())
    rid, about, resource = (
        "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}" + s
        for s in ("ID", "about", "resource")
    )
    elements = {
        (e.attrib.get(rid) or e.attrib.get(about)).removeprefix("#"): e
        for e in root.iter()
        if e.attrib.get(rid) or e.attrib.get(about)
    }
    refs, direct = {}, {}
    for key, element in elements.items():
        refs[key] = {
            t.removeprefix("#")
            for v in element.iter()
            if (t := v.attrib.get(resource)) is not None
        }
        direct[key] = {
            accession_id[u]
            for u in re.findall(
                r"(?<![A-Z0-9])([A-Z0-9]{6,10})(?![A-Z0-9])",
                ET.tostring(element, encoding="unicode"),
            )
            if u in accession_id
        }

    def members(key, active=frozenset()):
        if key in active:
            return set()
        result = set(direct.get(key, ()))
        for ref in refs.get(key, ()):
            result.update(members(ref, active | {key}))
        return result

    complexes, co_pairs = [], set()
    for key, element in sorted(elements.items()):
        if element.tag.rsplit("}", 1)[-1] != "Complex":
            continue
        all_members = members(key)
        if not 2 <= len(all_members) <= 200:
            continue
        target_members = sorted(axis[h] for h in all_members if h in axis)
        if len(target_members) < 2:
            continue
        complexes.append(
            {
                "complex": key,
                "global_members": sorted(all_members),
                "target_rows": target_members,
            }
        )
        co_pairs.update(
            (a, b) for a in target_members for b in target_members if a != b
        )
    relations["corum"] = np.asarray(sorted(co_pairs), dtype=np.int64).reshape(-1, 2).T
    c.write(args.out / "corum_memberships.json", complexes)

    grn_records = fetch_snapshot_files(
        raw / "grn", GRN_REV, ("signed_edges.json", "unsigned_edges.json")
    )
    records.extend(grn_records)
    signs, evidence = defaultdict(set), defaultdict(list)
    for label in ("signed", "unsigned"):
        for row in c.panel.read_json(raw / "grn" / (label + "_edges.json"))["edges"]:
            a, b = (
                resolve_symbol(row["source_gene"]),
                resolve_symbol(row["target_gene"]),
            )
            if a not in axis or b not in axis or a == b:
                continue
            pair = (axis[a], axis[b])
            if label == "signed":
                signs[pair].add(int(row["sign"]))
            evidence[pair].append(row)
    for label, sign in (("grn_activation", 1), ("grn_repression", -1)):
        pairs = [pair for pair in evidence if signs[pair] == {sign}]
        relations[label] = np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2).T
    pairs = [pair for pair in evidence if len(signs[pair]) != 1]
    relations["grn_unsigned"] = (
        np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2).T
    )
    c.write(
        args.out / "grn_evidence.json",
        [
            {
                "source": a,
                "target": b,
                "signs": sorted(signs[a, b]),
                "archive/evidence": rows,
            }
            for (a, b), rows in sorted(evidence.items())
        ],
    )

    assert all(np.isfinite(v).all() and v.shape[1] > 0 for v in features.values())
    assert all(
        e.ndim == 2 and e.shape[0] == 2 and e.shape[1] > 0 for e in relations.values()
    )
    c.save(
        args.out / "features.npz",
        names=x["names"],
        hgnc_ids=x["hgnc_ids"],
        **features,
        **{
            key + "_mask": np.any(value != 0, axis=1) for key, value in features.items()
        },
    )
    c.save(args.out / "relations.npz", **relations)
    c.save(args.out / "vocabulary.npz", **vocab)
    c.write(args.out / "source_receipts.json", records)
    c.write(
        args.out / "source_registry.json",
        {
            "schema_version": 1,
            "global_identifier_repair_applied": True,
            "population_contract": "historical_treated_current_controls_v1",
            "node_count": n,
            "split_sizes": [1427, 357, 273],
            "features": {
                k: {
                    "shape": list(v.shape),
                    "coverage": int(np.any(v != 0, axis=1).sum()),
                }
                for k, v in features.items()
            },
            "relations": {k: {"edges": int(v.shape[1])} for k, v in relations.items()},
            "source_ownership": {
                "sequence": "Reviewed UniProt + externally pretrained ESMC300M",
                "family": "All HGNC gene-group memberships",
                "domain": "UniProt Pfam annotations only; no duplicate InterPro block",
                "localization": "ComPPI compartment annotations",
                "reactome": "All human pathway memberships",
                "ppi": "Globally resolved BioGRID/IntAct/HuRI/APID/ComPPI physical records, merged once",
                "complex_portal": "Globally resolved ComplexPortal co-complex evidence",
                "corum": "Full raw CORUM complexes with 2..200 globally identified members",
                "go": "UniProt GO annotation Jaccard, top20 incoming, graph only",
                "grn": "DoRothEA + CollecTRI merged TF-target evidence; sign conflicts retained as unsigned",
            },
            "excluded": [
                "Joung",
                "PPI PCA append",
                "old Family64",
                "old Family144",
                "AlphaGenome",
                "RNA-only annotation subsets",
            ],
            "ppi_top20_ranking": "Number of distinct providers, then canonical row; not an independent-experiment count",
            "graph_scope": "2057 target nodes; external priors on all nodes, FIT response supervision only",
            "GO_note": "Same top20 incoming policy as TxPert; rebuilt RICO GO annotations, not original author GO bytes",
            "GRN_note": "General regulatory prior, not measured K562-specific regulatory activity",
            "GRN_conflicting_pairs": sum(len(v) > 1 for v in signs.values()),
            "FIT_response_labels_used_for_source_build": False,
            "features_sha256": c.base.sha(args.out / "features.npz"),
            "relations_sha256": c.base.sha(args.out / "relations.npz"),
            "source_commit": os.environ["GITHUB_SHA"],
            "github_run_id": os.environ["GITHUB_RUN_ID"],
        },
    )
    print(
        "IDENTITY_INPUTS_READY",
        {k: list(v.shape) for k, v in features.items()},
        {k: v.shape[1] for k, v in relations.items()},
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    d.b.guard()
    args.out.mkdir(parents=True, exist_ok=True)
    baseline(args.out)
    source_rows(args)
    c.write(
        args.out / "runner_verification.json",
        {
            "verified": True,
            "maximum_absolute_error": 0.0,
            "scope": "Exact baseline replay and verified source construction; no new trained arm",
            "source_commit": os.environ["GITHUB_SHA"],
            "github_run_id": os.environ["GITHUB_RUN_ID"],
        },
    )


if __name__ == "__main__":
    main()
