"""Validate artifact integrity, split support and optional device residency."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from rico.identifiers import load_gene_catalog
from tools.build_process_activity_graph import sha


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    receipt = json.loads((args.out / "graph_receipt.json").read_text())
    for name, expected in receipt["artifact_sha256"].items():
        assert sha(args.out / name) == expected, name
    ledger = json.loads((args.out / "coverage_ledger.json").read_text())
    assert Counter(r["split"] for r in ledger) == {"fit": 1703, "tune": 82, "hold": 272}
    assert len({r["hgnc_id"] for r in ledger}) == 2057
    fit = {r["hgnc_id"] for r in ledger if r["split"] == "fit"}
    with gzip.open(args.out / "processes.jsonl.gz", "rt") as f:
        processes = {r["id"]: r for r in map(json.loads, f)}
    for row in ledger:
        for pid in row["fit_supported_process_ids"]:
            members = set(processes[pid]["fit_members"])
            assert members <= fit
            assert len(members - {row["hgnc_id"]}) >= 2
        assert row["process_assignment"] == bool(row["process_ids"])
    with np.load(args.out / "process_activity_graph.npz", allow_pickle=False) as z:
        graph = {k: z[k] for k in z.files}

    extended = load_gene_catalog(args.out / "gene_catalog_extended.json")
    extended_ids = {g.hgnc_id: g for g in extended.genes}
    assert set(graph["gene_ids"]) <= set(extended_ids)
    catalog_path = next(
        Path(path)
        for path in receipt["source_sha256"]
        if path.endswith("/gene_catalog.json")
    )
    catalog = load_gene_catalog(catalog_path)
    assert all(extended_ids[g.hgnc_id] == g for g in catalog.genes)
    assert receipt["canonical_identity_audit"]["split_identity_matches"] == 2057
    assert receipt["canonical_identity_audit"]["display_name_fallback_enabled"] is False
    for key, axis in [
        ("assignment_gene", "gene_ids"),
        ("assignment_process", "process_ids"),
        ("edge_source", "node_ids"),
        ("edge_target", "node_ids"),
    ]:
        assert graph[key].min() >= 0 and graph[key].max() < len(graph[axis])
    known = graph["edge_local_sign_known"]
    assert set(graph["edge_local_sign"][known]) <= {-1, 1}
    assert not graph["edge_local_sign"][~known].any()
    result: dict[str, object] = {
        "integrity_passed": True,
        "split_support_passed": True,
        "canonical_target_identities_passed": 2057,
        "canonical_catalog_extension_passed": True,
        "sign_mask_passed": True,
        "trained": False,
        "receipt_sha256": sha(args.out / "graph_receipt.json"),
    }
    if args.cuda:
        assert torch.cuda.is_available()
        # One host-to-device upload. This smoke test exercises sparse incidence;
        # it does not define an averaging rule or fit any response parameters.
        tensors = {
            k: torch.as_tensor(v, device="cuda")
            for k, v in graph.items()
            if v.dtype.kind in "bif"
        }
        counts = torch.zeros(len(graph["process_ids"]), device="cuda")
        counts.index_add_(
            0,
            tensors["assignment_process"].long(),
            torch.ones_like(tensors["assignment_process"], dtype=torch.float32),
        )
        expected = torch.as_tensor(
            np.bincount(graph["assignment_process"], minlength=len(counts)),
            device="cuda",
        )
        assert torch.equal(counts, expected)
        torch.cuda.synchronize()
        result["cuda"] = {
            "device": torch.cuda.get_device_name(),
            "resident_numeric_bytes": sum(
                t.numel() * t.element_size() for t in tensors.values()
            ),
            "vectorized_incidence_check_passed": True,
        }
    (args.out / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
