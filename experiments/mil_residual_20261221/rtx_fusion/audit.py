"""Run python audit.py /path/to/RICO to audit the two fixed first-hop graphs."""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

BASE = "string112-1221-2106/"
MASK = "stringmask-1221-2206/"
PINS = {
    BASE
    + "string/work/sensitivity/independent/response_data.pt": "7dab1ba94a31e0e93893df8b750907ad81213156ca7d743eb924b985aa9688d0",
    BASE
    + "frozen/work/priors.npz": "112f962344d880ee80acf1e623aa5c7374a9560956fedda9be207e6536a8ff94",
    BASE
    + "source.npz": "2defcd1ce3869f98a02d62807be205a8f70d4418257c39e71e60f6fed517476d",
    BASE
    + "physical.npz": "85094d32b03228ec3c39e141b420009343f0cd8e76c7ec80d87981c6197105cc",
    MASK
    + "dual.pt": "42a6f6a6a91d4dc6019d4def356f801e3fe95cefe94b40edd367d8f5680651e0",
    MASK
    + "availability.npz": "ff6c1db3f024c9b7b5b0455f46ad739b3f36781090688a9f796d2a37b6d92ea9",
}
SPLITS = ("fit", "tune", "hold")


def verify(root: Path) -> None:
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    for key, digest in PINS.items():
        with (root / key).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(key)


def support(path: Path, ids: list[str]) -> Tensor:
    with np.load(path) as raw:
        axis = {str(g): i for i, g in enumerate(raw["hgnc_ids"])}
        assert len(axis) == len(ids) == len(set(ids))
        return torch.from_numpy(raw["E"].any(1)[[axis[g] for g in ids]])


def links(
    ep: dict[str, Any], roots: Tensor, relation: int, valid: Tensor
) -> tuple[Tensor, Tensor]:
    """Map graph IDs to FIT, TUNE, HOLD order before counting selections."""
    (nodes, off), (pos, p) = ep["node_table"], ep["first_table"]
    (src, dst, weight, _, rel), ptr = ep["edge_tables"][1]
    keep = rel == relation
    owner = torch.repeat_interleave(torch.arange(len(roots)), ptr.diff())[keep]
    neighbor = nodes[off[owner] + pos[p[owner] + src[keep]]]
    inverse = roots.argsort()
    q, k = inverse[owner], inverse[neighbor]
    assert (dst[keep] == 0).all() and (weight[keep] > 0).all()
    assert (q != k).all() and (q * len(roots) + k).unique().numel() == len(q)
    assert (
        torch.equal(q.bincount(minlength=len(roots)), 4 * valid.long())
        and valid[k].all()
    )
    return q, k


def summarize(
    names: list[str],
    masks: dict[str, Tensor],
    available: Tensor,
    graphs: dict[str, tuple[Tensor, Tensor]],
) -> dict[str, Any]:
    """Subsets restrict querying genes. All 2,057 genes can receive selections."""
    old = (
        graphs["original_string"][1]
        .bincount(minlength=len(names))
        .argsort(descending=True, stable=True)[:4]
    )
    out: dict[str, Any] = {}
    for key, (query, neighbor) in graphs.items():
        out[key] = {}
        for split, mask in masks.items():
            q, k = query[mask[query]], neighbor[mask[query]]
            load = k.bincount(minlength=len(names))
            top = load.argsort(descending=True, stable=True)[:4]
            out[key][split] = dict(
                queries=int(mask.sum()),
                active_queries=q.unique().numel(),
                selections=len(k),
                top_four={names[i]: int(load[i]) for i in top.tolist()},
                top_four_total=int(load[top].sum()),
                original_four_total=int(load[old].sum()),
                to_string_empty=int(load[~available].sum()),
                queries_selecting_string_empty=q[~available[k]].unique().numel(),
            )
    return out


def signatures(
    path: Path,
    direct: Tensor,
    names: list[str],
    masks: dict[str, Tensor],
    string: Tensor,
    physical: Tensor,
) -> dict[str, Any]:
    with np.load(path) as archive:
        a = np.asarray(archive["modern_annotations"])
    eligible = np.ptp(a[:1703], axis=0) > 0
    assert a.shape == (2057, 6766) and int((~eligible).sum()) == 403
    a = a[:, eligible]
    ids = [
        (row.tobytes(), ppi.tobytes())
        for row, ppi in zip(a, direct.numpy(), strict=True)
    ]
    groups: dict[tuple[bytes, bytes], list[str]] = {}
    for key, name in zip(ids, names, strict=True):
        groups.setdefault(key, []).append(name)
    out: dict[str, Any] = {
        "duplicates": [g for g in groups.values() if len(g) > 1],
        "both_ppi_missing": [
            names[i] for i in torch.where(~string & ~physical)[0].tolist()
        ],
        "no_supported_annotations": [names[i] for i in np.where(~a.any(1))[0].tolist()],
    }
    for part, mask in masks.items():
        missing = mask & ~string
        out[part] = dict(
            string_missing=int(missing.sum()),
            physical_present_among_missing=int((missing & physical).sum()),
            distinct_among_missing=len(
                {ids[i] for i in torch.where(missing)[0].tolist()}
            ),
            distinct_all=len({ids[i] for i in torch.where(mask)[0].tolist()}),
        )
    return out


def main(root: Path) -> None:
    verify(root)
    torch.set_num_threads(1)
    base = torch.load(
        root / BASE / "string/work/sensitivity/independent/response_data.pt",
        weights_only=True,
        mmap=True,
        map_location="cpu",
    )["data"]
    dual = torch.load(
        root / MASK / "dual.pt", weights_only=True, mmap=True, map_location="cpu"
    )
    names = [str(n) for s in SPLITS for n in base["perturbations"][s]]
    roots = torch.cat([base["episodes"]["roots"][s] for s in SPLITS])
    assert len(set(names)) == len(names) == 2057 and torch.equal(
        roots.sort().values, torch.arange(2057)
    )
    masks = {s: torch.isin(torch.arange(2057), base["split_rows"][s]) for s in SPLITS}
    assert torch.equal(
        torch.cat([base["split_rows"][s] for s in SPLITS]), torch.arange(2057)
    )
    masks["all"] = torch.ones(2057, dtype=torch.bool)
    with np.load(root / MASK / "availability.npz") as z:
        ids = z["ids"].astype(str).tolist()
        string = support(root / BASE / "source.npz", ids)
        physical = support(root / BASE / "physical.npz", ids)
        assert torch.equal(string, torch.from_numpy(z["string"])) and torch.equal(
            physical, torch.from_numpy(z["physical"])
        )
    direct = dual["identity"]
    assert torch.equal(direct[:, :112].any(1), string) and torch.equal(
        direct[:, 112:].any(1), physical
    )
    torch.testing.assert_close(
        direct[:, :112], base["identity"] * string[:, None] * 2**-0.5
    )
    blank = base["identity"][~string].unique(dim=0)
    assert len(blank) == 1 and blank.norm() > 0
    graphs = {
        "original_string": links(base["episodes"], roots, 0, masks["all"]),
        "dual_string": links(dual["episodes"], roots, 0, string),
        "dual_physical": links(dual["episodes"], roots, 8, physical),
    }
    data = dict(
        input_sha256=PINS,
        query_splits=summarize(names, masks, string, graphs),
        signatures=signatures(
            root / BASE / "frozen/work/priors.npz",
            direct,
            names,
            masks,
            string,
            physical,
        ),
        scope="First-hop neighbors grouped by query split. Signatures use FIT-variable annotation columns before SVD plus both masked direct PPI blocks. Graph context and outcomes excluded.",
    )
    Path(__file__).with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
