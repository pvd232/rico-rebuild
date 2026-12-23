"""Verify nine v2 fits and summarize paired, fixed-epoch TUNE effects."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .compare_e import truth, unit
from .compare_g import audit_weights
from .placement.monitor import check_coefficients, lines, match

ROOT = Path("inputs/gnn_replicate")
SEEDS = (123464, 123465, 123466)


def folder(arm: str, seed: int) -> Path:
    root = ROOT / str(seed) if seed != SEEDS[0] else Path("inputs/gnn_init")
    if arm == "H":
        root = ROOT / f"H{seed}"
    return root / f"fit_{arm}/b_{seed}"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(p: Path, arm: str, seed: int) -> dict[str, Any]:
    files = {}
    for line in (p / "receipt.sha").read_text().splitlines():
        sha, name = line.split()
        assert name == Path(name).name and name not in files
        assert digest(p / name) == sha, name
        files[name] = sha
    assert {
        "model.pt",
        "initial.pt",
        "predictions.npz",
        "epoch16.npz",
        "init.json",
        "steps.jsonl",
        "epochs.jsonl",
        "spec.json",
        "training.json",
        "replay.json",
    } <= files.keys()
    spec, training, replay = [
        json.loads((p / f"{k}.json").read_text())
        for k in ("spec", "training", "replay")
    ]
    assert spec["seed"] == seed == replay["seed"]
    assert (
        spec["factor"] == "b"
        and spec["arm"] == "mask256"
        and spec["identity_width"] == 256
    )
    assert replay["active"] == [False] + [True] * 11 and replay["ppi"] == 112
    assert training["selected_epoch"] == len(training["history"]) == 16
    assert training["HOLD_outcome_access"] is False
    assert all("masked_proxy" in r["losses"] for r in training["history"])
    ref = folder("U", seed)
    rows, _ = match(arm, ref, p, 16)
    assert len(lines(p, "steps.jsonl")) == 224 and not any(r["branches"] for r in rows)
    check_coefficients(arm, rows)
    ep = lines(p, "epochs.jsonl")
    assert len(ep) == 16
    for i, (a, b) in enumerate(zip(ep, lines(ref, "epochs.jsonl"), strict=True), 1):
        assert a["epoch"] == i and a["draws"] == b["draws"] and a["keys"] == b["keys"]
    return dict(
        receipt=digest(p / "receipt.sha"),
        files=files,
        manifest=spec["manifest"],
        prior=spec["prior"],
    )


def score(
    p: Path, names: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    last = lines(p, "epochs.jsonl")[-1]
    with np.load(p / "predictions.npz") as pred, np.load(p / "epoch16.npz") as saved:
        assert np.array_equal(names, pred["tune_names"])
        assert np.array_equal(saved["adjusted"], pred["tune"])
        vectors = np.stack(
            [(target * unit(saved[k])).sum(1) for k in ("adjusted", "zero", "raw")]
        )
        assert vectors.shape == (3, 82) and np.isfinite(vectors).all()
        avg = vectors.mean(1)
        np.testing.assert_allclose(
            avg,
            [last["adjusted"], last["zero_adjusted"], last["raw"]],
            rtol=0,
            atol=1e-10,
        )
        info = dict(
            adjusted=float(avg[0]),
            zero=float(avg[1]),
            raw=float(avg[2]),
            injection_gain=float(avg[0] - avg[1]),
            effective_donors=last["donors"],
            hits=int(saved["similarity_hits"].sum()),
            mass96=float(saved["similarity_mass"].astype(float).mean()),
        )
    return vectors, info


def contrast(d: np.ndarray) -> dict[str, Any]:
    # Resample perturbations after pairing and averaging over fitted seeds.
    y = d.mean(0)
    assert y.shape == (82,)
    ordered = np.sort(y)
    boot = np.random.default_rng(123464).choice(ordered, (20000, len(y))).mean(1)
    return dict(
        mean=float(y.mean()),
        median=float(np.median(y)),
        wins=int((y > 0).sum()),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        per_seed=d.mean(1).tolist(),
        drop_largest=float(ordered[:-1].mean()),
        trim_five_each_end=float(ordered[5:-5].mean()),
        min=float(ordered[0]),
        max=float(ordered[-1]),
    )


def summarize(scores: dict[str, np.ndarray]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for label, idx in (("replications", slice(1, None)), ("all", slice(None))):
        views = {a: s[idx] for a, s in scores.items()}
        result[label] = {
            a: dict(
                means=v.mean((0, 2)).tolist(), injection=contrast(v[:, 0] - v[:, 1])
            )
            for a, v in views.items()
        }
        for a, b in (("G", "U"), ("H", "U"), ("H", "G")):
            d = views[a] - views[b]
            result[label][a + "-" + b] = dict(
                adjusted=contrast(d[:, 0]),
                zero=contrast(d[:, 1]),
                interaction=contrast(d[:, 0] - d[:, 1]),
                raw=contrast(d[:, 2]),
            )
    return result


def main() -> None:
    assert (
        digest(truth)
        == "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d"
    )
    with np.load(truth) as t:
        names = t["perts"]
        target = unit(t["historical"])
    assert target.shape == (82, 5000)
    scores = {a: np.empty((3, 3, 82)) for a in "UGH"}
    runs: dict[str, Any] = {}
    support = None
    initial: dict[str, torch.Tensor] = {}
    for i, seed in enumerate(SEEDS):
        for a in scores:
            p = folder(a, seed)
            checks = verify(p, a, seed)
            w, mask = audit_weights(p)
            if support is None:
                support = mask
            assert torch.equal(support, mask)
            if a == "H":
                assert torch.equal(w, w[:, :64].repeat(1, 4))
            if i == 0:
                initial[a] = w
            else:
                torch.testing.assert_close(w, initial[a], rtol=0, atol=0)
            scores[a][i], measurements = score(p, names, target)
            runs[f"{a}{seed}"] = dict(**measurements, **checks)
    for k in ("manifest", "prior"):
        assert len({v[k] for v in runs.values()}) == 1
    print(
        json.dumps(
            dict(
                split="TUNE",
                queries=82,
                epoch=16,
                seeds=SEEDS,
                metric_order=["adjusted", "zero", "raw"],
                truth_sha256=digest(truth),
                runs=runs,
                summary=summarize(scores),
            ),
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
