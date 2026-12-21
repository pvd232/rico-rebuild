"""Verify official GenePT archive and export exact RICO symbol matches."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pickle
import zipfile
from pathlib import Path
from typing import override

import numpy as np

URL = "https://zenodo.org/records/10030426/files/data_embedding.zip?download=1"
MD5 = "eabb1f71dfb3580f5855ff0d3217c715"
MEMBER = "data_embedding/GPT_3_5_gene_embeddings.pickle"


class ArrayUnpickler(pickle.Unpickler):
    @override
    def find_class(self, module: str, name: str) -> object:
        allowed = {
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy._core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy.core.multiarray", "scalar"): np.core.multiarray.scalar,
            ("numpy._core.multiarray", "scalar"): np.core.multiarray.scalar,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(
                f"Unsupported serialized class: {module}.{name}"
            )
        return allowed[module, name]


def digest(path: str | Path, kind: str = "sha256") -> str:
    h = hashlib.new(kind)
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if digest(args.archive, "md5") != MD5:
        raise ValueError("Official GenePT archive checksum mismatch")
    with zipfile.ZipFile(args.archive) as z:
        gene = ArrayUnpickler(io.BytesIO(z.read(MEMBER))).load()
    if not isinstance(gene, dict):
        raise TypeError("Expected a gene-symbol dictionary")
    with np.load(args.features, allow_pickle=False) as z:
        axes = {s: z[f"perts_{s}"].astype(str) for s in ("fit", "tune", "hold")}
    wanted = {g.upper() for axis in axes.values() for g in axis}
    found: dict[str, np.ndarray] = {}
    for key, value in gene.items():
        symbol = str(key).upper()
        if symbol not in wanted:
            continue
        vector = np.asarray(value, dtype=np.float32).reshape(-1)
        if not np.isfinite(vector).all() or np.linalg.norm(vector) == 0:
            continue
        if symbol in found and not np.array_equal(found[symbol], vector):
            raise ValueError(f"Ambiguous case-insensitive gene symbol: {symbol}")
        found[symbol] = vector
    symbols = sorted(found)
    matrix = np.stack([found[s] for s in symbols])
    if matrix.shape[1] != 1536:
        raise ValueError(
            f"Expected 1536-dimensional ada embeddings, got {matrix.shape}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, gene_symbols=np.asarray(symbols), embeddings=matrix
    )
    coverage = {
        s: {
            "total": len(a),
            "matched": sum(g.upper() in found for g in a),
            "missing": [g for g in a.tolist() if g.upper() not in found],
        }
        for s, a in axes.items()
    }
    meta = {
        "source_url": URL,
        "source_archive_md5": MD5,
        "source_archive_sha256": digest(args.archive),
        "archive_member": MEMBER,
        "feature_axes_sha256": digest(args.features),
        "output_sha256": digest(args.output),
        "shape": list(matrix.shape),
        "coverage": coverage,
        "symbol_policy": "Exact case-insensitive match only; no inferred aliases",
        "encoder": "Published frozen text-embedding-ada-002 of NCBI gene summaries",
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n"
    )
    print("GENEPT_SOURCE", json.dumps(meta, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
