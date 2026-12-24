"""Verify paired cold-start fits, score responses and rank held-out STRING partners.

Use python score.py ROOT, adding --first for the single-seed diagnostic.
The scoring host owns the targets. Staged siblings carry the reference pins.
"""

import argparse
import csv
import hashlib
import io
import json
import tarfile
from itertools import permutations
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Seeds = (123464, 123465, 123466)
TARGETS = {
    "tune": "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d",
    "hold": "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8",
}

SOURCE = "2defcd1ce3869f98a02d62807be205a8f70d4418257c39e71e60f6fed517476d"
AVAIL = "ff6c1db3f024c9b7b5b0455f46ad739b3f36781090688a9f796d2a37b6d92ea9"
ARMS = ("zero", "response", "joint")
ROUTES = ("cold", "observed", "zero", "shuffled")
Mask = NDArray[np.bool_]
EIGHT = ("ZCRB1", "MTPAP", "GFER", "ELP5", "SRBD1", "RNMT", "SAP18", "CDC123")
Float = NDArray[np.float64]
Record = dict[str, Any]


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def verify(path: Path, expected: str) -> bytes:
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Digest mismatch: {path}")
    return raw


def references(parent: Path) -> tuple[list[str], Float, Mask]:
    src = parent / "string112-1221-2106"
    with np.load(
        io.BytesIO(verify(parent / "stringmask-1221-2206/availability.npz", AVAIL))
    ) as av:
        ids = av["ids"].tolist()
        ok = av["string"]
    with np.load(io.BytesIO(verify(src / "source.npz", SOURCE))) as z:
        pos = {h: i for i, h in enumerate(z["hgnc_ids"].tolist())}
        assert len(pos) == len(set(ids)) == len(ids) == 2057
        axis = [pos[h] for h in ids]
        graph = z["E"][np.ix_(axis, axis)] > 0
    np.testing.assert_array_equal(graph, graph.T)
    np.testing.assert_array_equal(graph.any(1), ok)
    assert not graph.diagonal().any()
    edges = graph[1703:, :1703]
    np.testing.assert_array_equal(edges.any(1), ok[1703:])
    np.testing.assert_array_equal(
        np.flatnonzero(~edges.any(1)), [19, 57, 145, 253, 303, 319, 350]
    )
    names: list[str] = []
    truth: list[Float] = []
    for split, h in TARGETS.items():
        with np.load(io.BytesIO(verify(src / f"refs/{split}.npz", h))) as z:
            names.extend(z["perts"].tolist())
            truth.append(z["historical"].astype(np.float64))
    assert len(names) == len(set(names)) == 354 and truth[0].shape == (82, 5000)
    return names, np.concatenate(truth), edges


def checksums(raw: bytes) -> dict[str, str]:
    pairs = [
        line.split(maxsplit=1) for line in raw.decode().splitlines() if line.strip()
    ]
    result = {k.removeprefix("./"): v for v, k in pairs}
    assert len(result) == len(pairs)
    return result


def member(tar: tarfile.TarFile, name: str) -> bytes:
    entries = [f for f in tar.getmembers() if f.name.removeprefix("./") == name]
    assert len(entries) == 1 and entries[0].isfile()
    handle = tar.extractfile(entries[0])
    assert handle is not None
    return handle.read()


def gradients(raw: bytes, arm: str) -> list[Record]:
    """Validate whole-node masking and sampled response/link gradients."""
    lines = raw.decode().splitlines()
    samples: list[Record] = []
    for line in lines:
        if line.startswith("JOINT_GRAD "):
            _, epoch, response, links, cosine = line.split()
            r, a, c = float(response), float(links), float(cosine)
            assert np.isfinite([r, a, c]).all() and min(r, a) > 0 and abs(c) <= 1.000001
            samples.append(dict(epoch=int(epoch), response=r, links=a, cosine=c))
    if arm == "zero":
        assert not samples
    else:
        assert "MASK_CHECK 341 1362" in lines
        assert [s["epoch"] for s in samples] == [1, 2, 8, 16]
    return samples


def read_fit(folder: Path, arm: str) -> tuple[Record, bytes]:
    """Check receipt and checkpoint bindings before reading the predictions."""
    complete = checksums((folder / "complete").read_bytes())
    raw = verify(folder / "metrics.tar", complete["metrics.tar"])
    sampled = gradients(verify(folder / "train.log", complete["train.log"]), arm)
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        checks = checksums(member(t, "ck.sha"))
        meta: Record = {}
        for key in ("spec", "config", "training"):
            b = member(t, key + ".json")
            assert digest(b) == checks[key + ".json"]
            meta[key] = json.loads(b)
        meta["replay"] = json.loads(member(t, "replay.json"))
        assert meta["spec"]["joint_condition"] == arm
        predictions = member(t, "predictions.npz")
    meta["hashes"] = {
        "metrics": digest(raw),
        "predictions": digest(predictions),
        "train_log": complete["train.log"],
        "gradients": sampled,
        "model": checks["model.pt"],
        "teacher": checks["teacher.pt"],
    }
    return meta, predictions


def audit(m: Record, seed: int) -> Record:
    """Everything returned here must match across the three arms of one pair."""
    tr, rep, spec = m["training"], m["replay"], m["spec"]
    assert tr["seed"] == rep["seed"] == spec["seed"] == seed
    assert spec["config"] == m["config"] and spec["arm"] == "mask256"
    assert len(bytes.fromhex(spec["joint_train"])) == 32
    assert tr["selected_epoch"] == len(tr["history"]) == rep["epoch"] == 16
    assert (
        tr["selection"]["rule"] == "fixed_epoch_16"
        and tr["HOLD_outcome_access"] is False
    )
    assert rep["unadjusted_tune_reproduced"] and rep["ppi"] == 224
    assert rep["active"] == [True] * 12 and rep["activity"] == [2981, 32]
    assert (
        tr["fresh_teacher"] and tr["fresh_predictor"] and tr["deterministic_algorithms"]
    )
    streams = []
    for i, row in enumerate(tr["history"], 1):
        assert (
            row["epoch"] == i
            and row["split"] == "tune"
            and "masked_proxy" in row["losses"]
            and "link_loss" in row["losses"]
        )
        streams.append((row["stream_sha256"], row["learning_rate_multiplier"]))
    return dict(
        config=m["config"],
        prior=spec["prior"],
        manifest=spec["manifest"],
        train=spec["joint_train"],
        patches=spec["patches"],
        basis=tr["basis_sha256"],
        noise=rep["noise"],
        teacher_init=tr["teacher_initial_sha256"],
        core_init=tr["initialization"]["common_core_sha256"],
        streams=streams,
    )


def pearson(x: Float, y: Float) -> Float:
    """Center over 5,000 genes and broadcast the truth across interventions."""
    assert x.shape[-1] == y.shape[-1] == 5000 and np.isfinite(x).all()
    d = x.astype(np.float64)
    d -= d.mean(-1, keepdims=True)
    target = y - y.mean(-1, keepdims=True)
    value = (
        (d * target).sum(-1)
        / np.linalg.norm(d, axis=-1)
        / np.linalg.norm(target, axis=-1)
    )
    assert np.isfinite(value).all()
    return value


def ranking(logits: Float, edges: Mask) -> tuple[Float, Float]:
    """Group tied positives at threshold ends for AP and use expected hits at four."""
    assert logits.shape == edges.shape == (354, 1703) and np.isfinite(logits).all()
    ap = np.full(354, np.nan)
    precision = ap.copy()
    for i in np.flatnonzero(edges.any(1)):
        s = logits[i]
        y = edges[i]
        order = np.argsort(-s, kind="stable")
        end = np.r_[np.flatnonzero(np.diff(s[order])), len(s) - 1]
        tp = y[order].cumsum()[end]
        ap[i] = np.sum(np.diff(tp, prepend=0) * tp / (1 + end)) / tp[-1]
        cut = s[order[3]]
        hits = y[s > cut].sum() + (4 - (s > cut).sum()) * y[s == cut].mean()
        precision[i] = hits / 4
    return ap, precision


def extract(
    raw: bytes, arm: str, names: list[str], truth: Float, edges: Mask
) -> tuple[dict[str, Float], dict[str, Float]]:
    out: dict[str, Float] = {}
    swaps: dict[str, Float] = {}
    with np.load(io.BytesIO(raw)) as z:
        for split, sl in (("tune", slice(0, 82)), ("hold", slice(82, 354))):
            np.testing.assert_array_equal(z[split + "_names"], names[sl])
            mask = ~edges[sl].any(1)
            swap = z[split + "_swaps"]
            n = int(mask.sum())
            assert swap.shape == (n, n, 5000)
            np.testing.assert_allclose(
                swap[np.arange(n), np.arange(n)], z[split][mask], rtol=2e-5, atol=2e-6
            )
            np.testing.assert_allclose(
                z[split + "_observed"][mask], z[split][mask], rtol=2e-5, atol=2e-6
            )
            swaps[split] = pearson(swap, truth[sl][mask, None, :])
        for route in ROUTES:
            suf = "" if route == "cold" else "_" + route
            pair = [z[s + suf] for s in TARGETS]
            assert pair[0].shape == (82, 5000) and pair[1].shape == (272, 5000)
            out[f"{arm}_{route}"] = pearson(np.concatenate(pair), truth)
        logits = np.concatenate([z[s + "_logits"] for s in TARGETS])
        if arm == "zero":
            assert logits.shape == (354, 1703) and not logits.any()
            np.testing.assert_allclose(out["zero_cold"], out["zero_zero"], atol=1e-6)
            np.testing.assert_allclose(
                out["zero_cold"], out["zero_shuffled"], atol=1e-6
            )
        else:
            out[arm + "_ap"], out[arm + "_p4"] = ranking(logits, edges)
    return out, swaps


def swap_test(x: Float, names: list[str]) -> Record:
    """One permutation shared across seeds. Enumerate every bijection within split."""
    n = len(names)
    perms = np.array(list(permutations(range(n))))
    vals = x[:, np.arange(n), perms].mean(-1)
    pooled = vals.mean(0)
    tol = 1e-7
    return dict(
        names=names,
        mean_matrix=x.mean(0).tolist(),
        by_seed_matrices=x.tolist(),
        n=len(perms),
        identity=float(pooled[0]),
        assignment_mean=float(pooled.mean()),
        identity_minus_mean=float(pooled[0] - pooled.mean()),
        strictly_better=int((pooled > pooled[0] + tol).sum()),
        tied_including_identity=int((np.abs(pooled - pooled[0]) <= tol).sum()),
        tolerance=tol,
        permutations=perms.tolist(),
        scores=pooled.tolist(),
        by_seed=vals.tolist(),
    )


def difference(x: Float, y: Float, interval: bool) -> Record:
    paired = x - y
    d = paired.mean(0)
    out: Record = dict(
        delta=float(d.mean()),
        wins=int((d > 0).sum()),
        losses=int((d < 0).sum()),
        by_seed=paired.mean(1).tolist(),
    )
    if interval:
        samples = np.random.default_rng(1221).choice(d, (20000, len(d))).mean(1)
        out["ci"] = np.quantile(samples, [0.025, 0.975]).tolist()
    return out


def summarize(data: dict[str, Float], mask: Mask, covered: bool) -> Record:
    sub = {k: v[:, mask] for k, v in data.items() if np.isfinite(v[:, mask]).all()}
    out: Record = dict(
        n=int(mask.sum()),
        means={k: float(v.mean()) for k, v in sub.items()},
        seeds={k: v.mean(1).tolist() for k, v in sub.items()},
    )
    for a, b in (("joint", "response"), ("joint", "zero"), ("response", "zero")):
        out[a + "_minus_" + b] = difference(sub[a + "_cold"], sub[b + "_cold"], covered)
    for arm in ARMS:
        for route in ROUTES[1:]:
            out[arm + "_" + route + "_minus_cold"] = difference(
                sub[arm + "_" + route], sub[arm + "_cold"], covered and arm == "joint"
            )
    if "joint_ap" in sub:
        for k in ("ap", "p4"):
            out[k + "_joint_minus_response"] = difference(
                sub["joint_" + k], sub["response_" + k], covered
            )
    return out


def groups(edges: Mask, names: list[str]) -> dict[str, Mask]:
    degree = edges.sum(1)
    covered = degree > 0
    tune = np.arange(354) < 82
    masks = {
        "pooled_missing": ~covered,
        "pooled_covered": covered,
        "hold_eight": np.isin(names, EIGHT),
    }
    for s, ix in (("tune", tune), ("hold", ~tune)):
        masks[s + "_all"] = ix
        masks[s + "_covered"] = ix & covered
        masks[s + "_missing"] = ix & ~covered
        masks[s + "_sparse"] = ix & covered & (degree <= 4)
        masks[s + "_dense"] = ix & (degree > 4)
    assert masks["hold_sparse"].sum() == 32 and masks["tune_sparse"].sum() == 3
    return masks


def write_rows(
    data: dict[str, Float], names: list[str], seeds: tuple[int, ...], edges: Mask
) -> None:
    with Path("paired.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "split",
                "seed",
                "gene",
                "fit_degree",
                *data,
                "joint_minus_response",
                "joint_minus_zero",
                "response_minus_zero",
            ]
        )
        for j, gene in enumerate(names):
            for i, seed in enumerate(seeds):
                a, b, c = [data[arm + "_cold"][i, j] for arm in ARMS]
                w.writerow(
                    [
                        "tune" if j < 82 else "hold",
                        seed,
                        gene,
                        int(edges[j].sum()),
                        *(
                            v[i, j] if np.isfinite(v[i, j]) else ""
                            for v in data.values()
                        ),
                        c - b,
                        c - a,
                        b - a,
                    ]
                )


def main(root: Path, first: bool) -> None:
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    seeds = Seeds[:1] if first else Seeds
    names, truth, edges = references(root.parent)
    records: Record = {}
    arrays: dict[str, list[Float]] = {}
    matrices: dict[str, list[Float]] = {}
    for seed in seeds:
        reference: Record = {}
        for arm in ARMS:
            m, raw = read_fit(root / f"results/{arm}_{seed}", arm)
            checks = audit(m, seed)
            if arm == "zero":
                reference = checks
                records[str(seed)] = checks
            for key, value in reference.items():
                assert checks[key] == value, (arm, seed, key)
            records[f"{arm}_{seed}"] = m["hashes"]
            values, swaps = extract(raw, arm, names, truth, edges)
            for k, v in values.items():
                arrays.setdefault(k, []).append(v)
            for s, v in swaps.items():
                matrices.setdefault(arm + "_" + s, []).append(v)
    assert len({records[str(s)]["train"] for s in seeds}) == 1
    data = {k: np.stack(v) for k, v in arrays.items()}
    masks = groups(edges, names)
    report: Record = {
        k: summarize(data, v, bool(edges[v].any(1).all())) for k, v in masks.items()
    }
    report["swaps"] = {
        k: swap_test(
            np.stack(v),
            [
                name
                for name, sel in zip(
                    names, masks[k.split("_")[1] + "_missing"], strict=True
                )
                if sel
            ],
        )
        for k, v in matrices.items()
    }
    report["primary"] = {
        "population": "hold_covered",
        "contrast": "joint_minus_response",
        "result": report["hold_covered"]["joint_minus_response"],
    }
    report["provenance"] = dict(
        seeds=seeds,
        first_only=first,
        targets=TARGETS,
        source=SOURCE,
        availability=AVAIL,
        fits=records,
        scorer=digest(Path(__file__).read_bytes()),
        candidates=1703,
        bootstrap="20,000 paired query draws after averaging scores over seeds, RNG 1221",
    )
    write_rows(data, names, seeds, edges)
    Path("summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--first", action="store_true")
    args = cli.parse_args()
    main(args.root.resolve(), args.first)
