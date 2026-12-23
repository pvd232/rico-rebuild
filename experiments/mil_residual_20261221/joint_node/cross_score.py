"""Score fresh estimator swaps on fixed RTX checkpoints, with no refitting.

Usage: python -IB cross_score.py ROOT. The script and pinned score.py are siblings.
The first word in each output key names the recipient response model. 'cross'
applies the other condition's query estimator. 'no_messages' ablates the
recipient estimator's message weights. All three routes share its donor bank.
"""

import csv
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from numpy.typing import NDArray

PIN = "f8277bb04bd8a725db838cf4b7a87baea8f81501d143d720ef758f1c8cf2ebc0"
OTHER = {"joint": "response", "response": "joint"}
ROUTES = ("cold", "cross", "no_messages")
Float = NDArray[np.float64]
Mask = NDArray[np.bool_]
Record = dict[str, Any]


def scorer() -> ModuleType:
    """Load the locked scorer alongside this script even in isolated Python."""
    path = Path(__file__).with_name("score.py")
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != PIN:
        raise ValueError("Unexpected primary scoring revision")
    spec = importlib.util.spec_from_file_location("primary_score", path)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    exec(compile(source, str(path), "exec"), vars(mod))
    return mod


def read_cross(
    api: ModuleType, root: Path, arm: str, seed: int, meta: Record
) -> tuple[dict[str, Float], str]:
    """Bind the replay to both same-seed checkpoints and their fit receipts."""
    path = root / f"crossover/{arm}_{seed}.npz"
    seal = api.checksums(path.with_suffix(".sha").read_bytes())
    assert list(seal) == [path.name]
    digest = seal[path.name]
    with np.load(io.BytesIO(api.verify(path, digest))) as z:
        assert z["seed"].item() == seed and z["condition"].item() == arm
        assert z["donor"].item() == OTHER[arm]
        for role, name in (("recipient", arm), ("donor", OTHER[arm])):
            assert z[role + "_sha256"].item() == meta[name]["model"]
            assert z[role + "_complete"].item() == meta[name]["complete"]
        return {k: z[k] for k in z.files if k.startswith(("tune_", "hold_"))}, digest


def validate(
    data: dict[str, Float], own: bytes, donor: bytes, names: list[str]
) -> None:
    """The two estimator outputs must reproduce their original logits exactly up to rounding."""
    with np.load(io.BytesIO(own)) as a, np.load(io.BytesIO(donor)) as b:
        for split, expected in (("tune", names[:82]), ("hold", names[82:])):
            for archive in (data, a, b):
                np.testing.assert_array_equal(archive[split + "_names"], expected)
            for route in ROUTES:
                key = split + "_" + route
                assert (
                    data[key].shape == (len(expected), 5000)
                    and np.isfinite(data[key]).all()
                )
                assert data[key + "_logits"].shape == (len(expected), 1703)
            np.testing.assert_allclose(
                data[split + "_cold"], a[split], rtol=1e-5, atol=1e-6
            )
            for label, ref in (("cold", a), ("cross", b)):
                np.testing.assert_allclose(
                    data[split + "_" + label + "_logits"],
                    ref[split + "_logits"],
                    rtol=1e-5,
                    atol=1e-6,
                )


def evaluate(
    api: ModuleType, root: Path, seed: int, names: list[str], truth: Float, edges: Mask
) -> tuple[dict[str, Float], Record]:
    """Audit the original matched training runs, then score each recipient and route."""
    archived = {}
    meta: Record = {}
    checks = {}
    for arm in OTHER:
        folder = root / f"results/{arm}_{seed}"
        fit, archived[arm] = api.read_fit(folder, arm)
        meta[arm] = {
            **fit["hashes"],
            "complete": api.digest((folder / "complete").read_bytes()),
        }
        checks[arm] = api.audit(fit, seed)
    assert checks["joint"] == checks["response"]
    values = {}
    for arm, other in OTHER.items():
        data, sha = read_cross(api, root, arm, seed, meta)
        meta[arm]["replay"] = sha
        validate(data, archived[arm], archived[other], names)
        for route in ROUTES:
            key = arm + "_" + route
            preds = np.concatenate([data[s + "_" + route] for s in api.TARGETS])
            logits = np.concatenate(
                [data[s + "_" + route + "_logits"] for s in api.TARGETS]
            )
            values[key] = api.pearson(preds, truth)
            values[key + "_ap"], values[key + "_p4"] = api.ranking(logits, edges)
    return values, meta


def summarize(
    api: ModuleType, data: dict[str, Float], mask: Mask, interval: bool
) -> Record:
    """Compare interventions within each checkpoint. Average query differences over seeds first."""
    sub = {k: v[:, mask] for k, v in data.items() if np.isfinite(v[:, mask]).all()}
    out: Record = dict(
        n=int(mask.sum()),
        means={k: float(v.mean()) for k, v in sub.items()},
        by_seed={k: v.mean(1).tolist() for k, v in sub.items()},
    )
    for arm in OTHER:
        for condition in ("cross", "no_messages"):
            for suffix in ("", "_ap", "_p4"):
                key = arm + "_" + condition + suffix
                if key in sub:
                    out[key + "_minus_cold"] = api.difference(
                        sub[key], sub[arm + "_cold" + suffix], interval and not suffix
                    )
    # Average both paths between the response-only and joint checkpoints.
    # The estimator contrast holds the recipient fixed; the recipient contrast
    # holds the link head fixed. Their sum recovers the observed model difference.
    jj, jr, rj, rr = [
        sub[k] for k in ("joint_cold", "joint_cross", "response_cross", "response_cold")
    ]
    out["joint_minus_response"] = api.difference(jj, rr, interval)
    out["head_effect"] = api.difference((jj + rj) / 2, (jr + rr) / 2, interval)
    out["recipient_effect"] = api.difference((jj + jr) / 2, (rj + rr) / 2, interval)
    out["interaction"] = api.difference(jj - jr, rj - rr, interval)
    np.testing.assert_allclose(
        out["head_effect"]["delta"] + out["recipient_effect"]["delta"],
        out["joint_minus_response"]["delta"],
        atol=1e-14,
        rtol=0,
    )
    return out


def write_rows(
    data: dict[str, Float], names: list[str], seeds: tuple[int, ...], edges: Mask
) -> None:
    pairs = [
        (arm + "_" + route, arm + "_cold")
        for arm in OTHER
        for route in ("cross", "no_messages")
    ]
    with Path("cross_paired.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "split",
                "seed",
                "gene",
                "fit_degree",
                *data,
                *(k + "_minus_cold" for k, _ in pairs),
            ]
        )
        for j, gene in enumerate(names):
            for i, seed in enumerate(seeds):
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
                        *(data[a][i, j] - data[b][i, j] for a, b in pairs),
                    ]
                )


def main(root: Path) -> None:
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    api = scorer()
    names, truth, edges = api.references(root.parent)
    fits: Record = {}
    gathered: dict[str, list[Float]] = {}
    for seed in api.Seeds:
        result, fits[str(seed)] = evaluate(api, root, seed, names, truth, edges)
        for key, x in result.items():
            gathered.setdefault(key, []).append(x)
    data = {k: np.stack(v) for k, v in gathered.items()}
    report = {
        k: summarize(
            api,
            data,
            v,
            k in ("hold_covered", "tune_covered", "hold_sparse", "tune_sparse"),
        )
        for k, v in api.groups(edges, names).items()
    }
    report["provenance"] = dict(
        seeds=api.Seeds,
        targets=api.TARGETS,
        source=api.SOURCE,
        availability=api.AVAIL,
        primary=PIN,
        scorer=api.digest(Path(__file__).read_bytes()),
        fits=fits,
        contrast="Within each recipient, replay minus cold. Head and recipient effects replace response-only by joint, averaging over the other factor. Interaction is the joint-head gain on the joint recipient minus that on the response-only recipient.",
        uncertainty="20,000 paired query resamples after averaging fixed seeds. Exploratory checkpoint interventions.",
    )
    write_rows(data, names, api.Seeds, edges)
    Path("cross_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
