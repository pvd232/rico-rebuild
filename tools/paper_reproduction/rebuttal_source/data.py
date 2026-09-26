"""Build full-STRING/Model3 inputs without altering the pinned native response splits.

The author's rebuttal names GenePertESM; its public PertVCFM loader maps that name
to the GenePT Model3 gene/protein-description archive member. Later paper graph
ablations use full STRING top10 rather than the earlier HVG-only table.
"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tools.paper_reproduction.native_data import ArrayReader, make_deg, save_json, sha
from tools.paper_reproduction.v1_fidelity.data import prepare as prepare_native

MEMBER = "GenePT_emebdding_v2/GenePT_gene_protein_embedding_model_3_text.pickle."


def prepare(root: Path, out: Path) -> dict:
    """Cache source-bound graph and semantic tensors while retaining every native query."""
    path = root / "adapert_rebuttal_source_data_v1.pt"
    if path.exists():
        data = torch.load(path, map_location="cpu", weights_only=False)
        if data["metadata"]["builder_sha256"] != sha(Path(__file__)):
            raise ValueError("Source reconstruction data builder changed")
        raw_sources = dict(data["metadata"]["source_sha256"])
        raw_sources[str(root / "GenePT_emebdding_v2.zip")] = data["metadata"][
            "semantics"
        ]["archive_sha256"]
        for source, expected in raw_sources.items():
            if sha(Path(source)) != expected:
                raise ValueError("Cached input source changed: " + source)
        save_json(out / "data_contract.json", data["metadata"])
        return data
    data = prepare_native(root, out)
    data["metadata"] = dict(data["metadata"])
    archive = root / "GenePT_emebdding_v2.zip"
    digest = hashlib.md5()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != "3f6ce4317e3a0091978ae5cb8fbf05a3":
        raise ValueError("Published GenePT archive bytes changed")
    with zipfile.ZipFile(archive) as z:
        with z.open(MEMBER) as stream:
            values = ArrayReader(stream).load()
    semantic = np.zeros((len(data["names"]), 3072), np.float32)
    missing = []
    for i, name in enumerate(data["names"]):
        if name == "ctrl":
            continue
        vector = values.get(name)
        if vector is None:
            missing.append(name)
            continue
        vector = np.asarray(vector, np.float32).reshape(-1)
        if vector.shape != (3072,) or not np.isfinite(vector).all():
            raise ValueError("Invalid exact-symbol Model3 vector: " + name)
        semantic[i] = vector
    semantic_meta = {
        "archive_sha256": sha(archive),
        "archive_member": MEMBER,
        "entry_count": len(values),
        "width": 3072,
        "missing_query_symbols": missing,
        "exact_case_sensitive_HVG_coverage": sum(
            g in values for g in data["metadata"]["genes"]
        ),
        "source_role": "GenePertESM in author PertVCFM loader; not protein-sequence ESM features",
    }
    from gspp import constants as cs
    from gspp.data.graphmodule import GSPGraph

    raw = cs.DATA_DIR / "graphs/string/v11.5.parquet"
    network = pd.read_parquet(raw)
    first = "regulator" if "regulator" in network else "source"
    names = sorted(
        set(network[first].dropna().astype(str))
        | set(network["target"].dropna().astype(str))
    )
    mapping = {n: i for i, n in enumerate(names)}
    del network
    # Mapping the rebuttal's 9854 covered nodes to the GEARS axis is our explicit
    # interpretation; the caption states the count, not the complete symbol map.
    node_semantic = np.zeros((len(names), 3072), np.float32)
    semantic_nodes = []
    supplied = set(data["names"])
    for node, name in enumerate(names):
        if name not in supplied or name not in values:
            continue
        value = np.asarray(values[name], np.float32).reshape(-1)
        if value.shape != (3072,) or not np.isfinite(value).all():
            raise ValueError("Invalid graph node semantic vector: " + name)
        node_semantic[node] = value
        semantic_nodes.append(name)
    del values
    semantic_meta["node_semantic_coverage"] = len(semantic_nodes)
    semantic_meta["node_semantic_rule"] = (
        "Only exact-symbol GEARS-axis entries projected at every forward; absent nodes retain learned embeddings only"
    )
    graph = GSPGraph(
        pert2id=mapping,
        gene2id=mapping,
        graph_cfg={
            "string": {"graph_type": "string", "mode": "top_10", "reduce2perts": True}
        },
    )
    edge = graph.graph_dict["string"][0].long().cpu()
    candidates = torch.zeros((len(data["names"]), 11), dtype=torch.long)
    mask = torch.zeros_like(candidates, dtype=torch.bool)
    neighbors = [[] for _ in names]
    for a, b in edge.t().tolist():
        neighbors[b].append(a)
    for i, name in enumerate(data["names"]):
        if name not in mapping:
            continue
        index = mapping[name]
        selected = list(dict.fromkeys([index] + neighbors[index]))
        if len(selected) > 11:
            raise ValueError("Top10 plus root candidate bound violated")
        candidates[i, : len(selected)] = torch.tensor(selected)
        mask[i, : len(selected)] = True
    deg, delta, deg_meta = make_deg(data["datasets"]["train"], data["names"])
    metadata = dict(data["metadata"])
    metadata.update(
        {
            "schema": "adapert-rebuttal-source-1",
            "builder_sha256": sha(Path(__file__)),
            "graph_nodes": len(names),
            "graph_genes": names,
            "edges": edge.shape[1],
            "graph_scope": "full source STRING; top10 incoming edges; no response-dependent graph fitting",
            "root_candidate_scope": "root plus top10 incoming neighbors (alternative interpretation only)",
            "author_reported_graph_nodes": 18216,
            "author_reported_semantic_nodes": 9854,
            "exact_author_graph_identity_established": False,
            "semantics": semantic_meta,
            "deg": deg_meta,
            "source_STRING_sha256": sha(raw),
            "source_version": "v2 Appendix B.3/E plus author rebuttal; NOT exact released AdaPert code",
            "RICO_target_eligible": False,
        }
    )
    data.update(
        edge=edge,
        semantics=torch.from_numpy(semantic),
        deg=deg,
        huber_delta=delta,
        candidates=candidates,
        candidate_mask=mask,
        node_semantics=torch.from_numpy(node_semantic),
        metadata=metadata,
    )
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)
    save_json(out / "data_contract.json", metadata)
    print(
        "REBUTTAL_DATA",
        {
            "nodes": len(names),
            "edges": edge.shape[1],
            "semantics": semantic_meta,
            "deg": deg_meta,
        },
        flush=True,
    )
    return data
