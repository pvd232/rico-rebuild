"""Check the paired RTX fits and score adjusted predictions on the scoring host.

Usage: python score.py <fusion directory>. Outputs go to the working directory.
Siblings string112-1221-2106 and stringmask-1221-2206 supply frozen references.
"""

import csv
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Seeds = (123464, 123465, 123466)
TARGETS = {
    "tune": "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d",
    "hold": "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8",
}
BASELINE = "0611e1e0c1f3b993a8b5ef6a3772f70a6627e683e8e6bdf9be4c029b860087f4"
SOURCE = "f781cc6eaa81af17565d43aa6cbcd00e4a712a7d780eb5474db130165f2601df"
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


def rows(path: Path, expected: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(verify(path, expected).decode())))


def references(
    parent: Path,
) -> tuple[list[str], Float, NDArray[np.bool_], dict[str, Float]]:
    """Join coverage by symbol and verify the archived query order for every seed."""
    src = parent / "string112-1221-2106"
    table = rows(src / "string_neighbors.csv", SOURCE)
    covered = {r["gene"]: int(r["source_entries"]) > 0 for r in table}
    assert len(covered) == 2057 and sum(covered.values()) == 1882
    names: list[str] = []
    truth: list[Float] = []
    for split, sha in TARGETS.items():
        with np.load(io.BytesIO(verify(src / f"refs/{split}.npz", sha))) as z:
            names.extend(z["perts"].tolist())
            truth.append(z["historical"].astype(np.float64))
    assert len(names) == len(set(names)) == 354 and truth[0].shape == (82, 5000)
    ok = np.array([covered[n] for n in names], dtype=np.bool_)
    assert sum(~ok[:82]) == 2 and sum(~ok[82:]) == 5
    old = rows(parent / "stringmask-1221-2206/per_gene.csv", BASELINE)
    archived: dict[str, Float] = {}
    for arm, tag in (
        ("both", "string"),
        ("masked", "masked"),
        ("dual", "archived_dual"),
    ):
        values = []
        for seed in Seeds:
            sel = [r for r in old if r["arm"] == arm and int(r["seed"]) == seed]
            assert [r["gene"] for r in sel] == names
            assert [r["split"] for r in sel] == ["tune"] * 82 + ["hold"] * 272
            np.testing.assert_array_equal([int(r["string_covered"]) for r in sel], ok)
            values.append([float(r["pearson"]) for r in sel])
        archived[tag] = np.asarray(values, dtype=np.float64)
    return names, np.concatenate(truth), ok, archived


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


def read_fit(folder: Path, arm: str) -> tuple[Record, bytes]:
    """Check receipt and checkpoint bindings before reading the predictions."""
    complete = checksums((folder / "complete").read_bytes())
    raw = verify(folder / "metrics.tar", complete["metrics.tar"])
    log = verify(folder / "train.log", complete["train.log"]).decode()
    grads = [line for line in log.splitlines() if "DUAL_GRAD" in line]
    assert all(
        any(key in line for line in grads)
        for key in ("physical", "string", "source_ratio")
    )
    assert ("GATE_GRAD" in log) == (arm == "gate")
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        checks = checksums(member(t, "ck.sha"))
        meta: Record = {}
        for key in ("spec", "config", "training"):
            b = member(t, key + ".json")
            assert digest(b) == checks[key + ".json"]
            meta[key] = json.loads(b)
        meta["replay"] = json.loads(member(t, "replay.json"))
        predictions = member(t, "predictions.npz")
    meta["hashes"] = {
        "metrics": digest(raw),
        "predictions": digest(predictions),
        "train_log": complete["train.log"],
        "model": checks["model.pt"],
        "teacher": checks["teacher.pt"],
    }
    return meta, predictions


def audit(m: Record, seed: int) -> Record:
    """Everything returned here must match across the two arms of one pair."""
    tr, rep, spec = m["training"], m["replay"], m["spec"]
    assert tr["seed"] == rep["seed"] == spec["seed"] == seed
    assert spec["config"] == m["config"] and spec["arm"] == "mask256"
    assert tr["selected_epoch"] == len(tr["history"]) == rep["epoch"] == 16
    assert (
        tr["selection"]["rule"] == "fixed_epoch_16"
        and tr["HOLD_outcome_access"] is False
    )
    assert rep["unadjusted_tune_reproduced"] and rep["ppi"] == 224
    assert rep["active"] == [True] * 13 and rep["activity"] == [2981, 32]
    assert (
        tr["fresh_teacher"] and tr["fresh_predictor"] and tr["deterministic_algorithms"]
    )
    streams = []
    for i, row in enumerate(tr["history"], 1):
        assert (
            row["epoch"] == i
            and row["split"] == "tune"
            and "masked_proxy" in row["losses"]
        )
        streams.append(
            (
                row["stream_sha256"],
                row["learning_rate_multiplier"],
                sorted(row["losses"]),
            )
        )
    return dict(
        config=m["config"],
        prior=spec["prior"],
        manifest=spec["manifest"],
        basis=tr["basis_sha256"],
        noise=rep["noise"],
        teacher_init=tr["teacher_initial_sha256"],
        core_init=tr["initialization"]["common_core_sha256"],
        streams=streams,
    )


def pearson(raw: bytes, names: list[str], truth: Float) -> Float:
    """Correlate each query over genes in float64. Refuse a permuted split."""
    with np.load(io.BytesIO(raw)) as z:
        for split, expected in (("tune", names[:82]), ("hold", names[82:])):
            np.testing.assert_array_equal(z[split + "_names"], expected)
            assert z[split].shape == (len(expected), 5000)
        x = np.concatenate([z["tune"], z["hold"]]).astype(np.float64)
    assert x.shape == truth.shape == (354, 5000)
    x -= x.mean(axis=1, keepdims=True)
    y = truth - truth.mean(axis=1, keepdims=True)
    corr = (x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)
    assert np.isfinite(corr).all()
    return corr


def compare(values: Float, control: Float) -> Record:
    """Resample queries after pairing arms within seed and averaging over seeds."""
    paired = values - control
    delta = paired.mean(0)
    draws = np.random.default_rng(1221).choice(delta, (20_000, len(delta))).mean(1)
    return dict(
        delta=float(delta.mean()),
        ci=np.quantile(draws, [0.025, 0.975]).tolist(),
        by_seed=paired.mean(1).tolist(),
        wins=int((delta > 0).sum()),
    )


def summarize(data: dict[str, Float], mask: NDArray[np.bool_]) -> Record:
    sub = {k: v[:, mask] for k, v in data.items()}
    return dict(
        n=int(mask.sum()),
        means={k: float(v.mean()) for k, v in sub.items()},
        seeds={k: v.mean(1).tolist() for k, v in sub.items()},
        gate_minus_dual=compare(sub["gate"], sub["dual"]),
        gate_minus_string=compare(sub["gate"], sub["string"]),
        gate_minus_masked=compare(sub["gate"], sub["masked"]),
    )


def main(root: Path) -> None:
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    names, truth, ok, data = references(root.parent)
    records: Record = {}
    for arm in ("dual", "gate"):
        data[arm] = np.empty((3, 354), dtype=np.float64)
    for i, seed in enumerate(Seeds):
        pair: Record = {}
        for arm in ("dual", "gate"):
            m, raw = read_fit(root / f"results/{arm}_{seed}", arm)
            pair[arm] = audit(m, seed)
            records[f"{arm}_{seed}"] = m["hashes"]
            data[arm][i] = pearson(raw, names, truth)
        for key, value in pair["dual"].items():
            assert value == pair["gate"][key], (seed, key)
        records[str(seed)] = pair["dual"]
    tune = np.arange(len(names)) < 82
    eight = np.isin(names, EIGHT)
    assert eight.sum() == 8 and not (eight & (tune | ~ok)).any()
    groups = {
        "tune_all": tune,
        "hold_all": ~tune,
        "tune_missing": tune & ~ok,
        "hold_missing": ~tune & ~ok,
        "tune_covered": tune & ok,
        "hold_covered": ~tune & ok,
        "pooled_missing": ~ok,
        "hold_eight": eight,
        "hold_other": ~tune & ~eight,
    }
    report = {k: summarize(data, v) for k, v in groups.items()}
    report["provenance"] = dict(
        seeds=Seeds,
        targets=TARGETS,
        coverage=SOURCE,
        archive=BASELINE,
        fits=records,
        scorer=digest(Path(__file__).read_bytes()),
    )
    with Path("paired.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "split",
                "seed",
                "gene",
                "string_covered",
                "selected_eight",
                *data,
                "gate_minus_dual",
            ]
        )
        for j, gene in enumerate(names):
            for i, seed in enumerate(Seeds):
                w.writerow(
                    [
                        "tune" if tune[j] else "hold",
                        seed,
                        gene,
                        int(ok[j]),
                        int(eight[j]),
                        *(v[i, j] for v in data.values()),
                        data["gate"][i, j] - data["dual"][i, j],
                    ]
                )
    Path("summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
