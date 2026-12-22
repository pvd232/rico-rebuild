"""Run python -IB stress.py ROOT [--first] from score.py's output directory.

Restrict partner ranking to pairs lacking a direct edge in all six physical
providers. Diagnose concentration of the original covered response contrasts.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from numpy.typing import NDArray

SCORE = "f8277bb04bd8a725db838cf4b7a87baea8f81501d143d720ef758f1c8cf2ebc0"
PHYSICAL = "85094d32b03228ec3c39e141b420009343f0cd8e76c7ec80d87981c6197105cc"
Float = NDArray[np.float64]
Mask = NDArray[np.bool_]
Record = dict[str, Any]


def scorer() -> ModuleType:
    path = Path(__file__).with_name("score.py")
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SCORE:
        raise ValueError("Unexpected primary scorer")
    mod = ModuleType("primary_score")
    mod.__file__ = str(path)
    exec(compile(source, str(path), "exec"), vars(mod))
    return mod


def unsupported(api: ModuleType, root: Path) -> Mask:
    """Index both axes by HGNC ID. Ignore provider summaries and localization."""
    masks = root.parent / "stringmask-1221-2206/availability.npz"
    source = root.parent / "string112-1221-2106/physical.npz"
    with np.load(io.BytesIO(api.verify(masks, api.AVAIL))) as z:
        ids = z["ids"].tolist()
    with np.load(io.BytesIO(api.verify(source, PHYSICAL))) as z:
        loc = {g: i for i, g in enumerate(z["hgnc_ids"].tolist())}
        axis = np.array([loc[g] for g in ids])
        x = z["E"]
    assert len(loc) == len(set(ids)) == 2057 and x.shape == (2057, 6 * 2057 + 18)
    keep = np.ones((354, 1703), dtype=bool)
    for j in range(6):
        block = x[:, j * 2057 : (j + 1) * 2057]
        assert np.array_equal(block, block.T) and np.isfinite(block).all()
        keep &= block[np.ix_(axis[1703:], axis[:1703])] == 0
    assert keep.sum(1).min() >= 4
    return keep


def scores(
    api: ModuleType,
    root: Path,
    names: list[str],
    truth: Float,
    edges: Mask,
    keep: Mask,
    manifest: Record,
    paired: bytes,
) -> dict[str, Float]:
    """Bind each response difference and link score to the original predictions."""
    rows = list(csv.DictReader(io.StringIO(paired.decode())))
    seeds = manifest["seeds"]
    assert len(rows) == len(names) * len(seeds)
    arrays: dict[str, list[Float]] = {}
    for i, seed in enumerate(seeds):
        subset = rows[i :: len(seeds)]
        for j, item in enumerate(subset):
            assert item["gene"] == names[j] and int(item["seed"]) == seed
            assert item["split"] == ("hold" if j >= 82 else "tune")
            assert int(item["fit_degree"]) == edges[j].sum()
        for arm in api.ARMS:
            tag = f"{arm}_{seed}"
            fit, raw = api.read_fit(root / "results" / tag, arm)
            assert fit["hashes"] == manifest["fits"][tag]
            original, _ = api.extract(raw, arm, names, truth, edges)
            key = arm + "_cold"
            values = np.array([float(r[key]) for r in subset])
            np.testing.assert_allclose(values, original[key], atol=1e-12, rtol=0)
            arrays.setdefault(key, []).append(values)
            if arm == "zero":
                continue
            with np.load(io.BytesIO(raw)) as z:
                logits = np.concatenate([z[s + "_logits"] for s in api.TARGETS]).astype(
                    np.float64
                )
            # All excluded pairs are negative and strictly below every retained
            # score. They affect neither positive ranks nor the fourth cutoff.
            logits[~keep] = np.finfo(np.float64).min
            ap, p4 = api.ranking(logits, edges & keep)
            arrays.setdefault(arm + "_ap", []).append(ap)
            arrays.setdefault(arm + "_p4", []).append(p4)
        for control in ("response", "zero"):
            delta = np.array([float(r["joint_minus_" + control]) for r in subset])
            np.testing.assert_allclose(
                delta,
                arrays["joint_cold"][-1] - arrays[control + "_cold"][-1],
                atol=1e-12,
                rtol=0,
            )
            arrays.setdefault("joint_minus_" + control, []).append(delta)
    return {k: np.stack(v) for k, v in arrays.items()}


def influence(deltas: Float, genes: list[str]) -> Record:
    """Sort by paired change after averaging fixed seeds for each query."""
    d = deltas.mean(0)
    order = np.argsort(-d, kind="stable")
    top, worst = order[:5], order[-5:][::-1]
    return dict(
        n=len(d),
        mean=float(d.mean()),
        median=float(np.median(d)),
        wins=int((d > 0).sum()),
        by_seed=deltas.mean(1).tolist(),
        drop_top_1=float(d[order[1:]].mean()),
        drop_top_5=float(d[order[5:]].mean()),
        drop_worst_5=float(d[order[:-5]].mean()),
        top_5={genes[j]: float(d[j]) for j in top},
        worst_5={genes[j]: float(d[j]) for j in worst},
        top_5_contribution_to_mean=float(d[top].sum() / len(d)),
        top_5_fraction_of_net=float(d[top].sum() / d.sum())
        if abs(d.sum()) > 1e-12
        else None,
    )


def summarize(
    api: ModuleType,
    split: str,
    rows: Mask,
    data: dict[str, Float],
    names: list[str],
    edges: Mask,
    keep: Mask,
    summary: Record,
) -> Record:
    covered = rows & edges.any(1)
    genes = [name for name, flag in zip(names, covered, strict=True) if flag]
    eligible = rows & (edges & keep).any(1)
    result: Record = dict(
        queries=int(rows.sum()),
        covered=int(covered.sum()),
        positive_pairs=int(edges[rows].sum()),
        retained_positive_pairs=int((edges & keep)[rows].sum()),
        eligible=int(eligible.sum()),
        dropped_covered=int((covered & ~eligible).sum()),
        retained_candidates=int(keep[eligible].sum()),
    )
    for metric in ("ap", "p4"):
        a, b = [data[arm + "_" + metric][:, eligible] for arm in ("joint", "response")]
        assert np.isfinite(a).all() and np.isfinite(b).all()
        result[metric] = dict(
            joint=float(a.mean()),
            response=float(b.mean()),
            joint_by_seed=a.mean(1).tolist(),
            response_by_seed=b.mean(1).tolist(),
            joint_minus_response=api.difference(a, b, True),
        )
    diagnostics: Record = {}
    for k in ("joint_minus_response", "joint_minus_zero"):
        diagnostics[k] = influence(data[k][:, covered], genes)
        expected = summary[split + "_covered"][k]["delta"]
        np.testing.assert_allclose(diagnostics[k]["mean"], expected, atol=1e-12, rtol=0)
    return dict(unsupported_pairs=result, covered_response=diagnostics)


def main(root: Path, first: bool) -> None:
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    api = scorer()
    raw = Path("summary.json").read_bytes()
    paired = Path("paired.csv").read_bytes()
    summary = json.loads(raw)
    manifest = summary["provenance"]
    assert manifest["seeds"] == list(api.Seeds[:1] if first else api.Seeds)
    assert manifest["first_only"] == first and manifest["scorer"] == SCORE
    assert manifest["source"] == api.SOURCE and manifest["availability"] == api.AVAIL
    assert manifest["targets"] == api.TARGETS
    names, truth, edges = api.references(root.parent)
    keep = unsupported(api, root)
    data = scores(api, root, names, truth, edges, keep, manifest, paired)
    hold = np.arange(354) >= 82
    report = {
        s: summarize(api, s, m, data, names, edges, keep, summary)
        for s, m in (("hold", hold), ("tune", ~hold))
    }
    report["provenance"] = dict(
        seeds=manifest["seeds"],
        stress=api.digest(Path(__file__).read_bytes()),
        primary=SCORE,
        physical=PHYSICAL,
        summary=api.digest(raw),
        paired=api.digest(paired),
        source=api.SOURCE,
        availability=api.AVAIL,
        ranking="Remove directly supported physical pairs from positives and negatives at scoring only. Macro AP groups ties. P@4 shares boundary ties. Require at least one retained positive.",
        uncertainty="Exploratory 95% paired percentile intervals over 20,000 query resamples after averaging fixed seeds. Shared evidence and indirect physical paths remain.",
        influence="Original covered response population. Drop genes by signed change after averaging seeds. The top five fraction uses the signed net change as denominator and may exceed one.",
    )
    Path("stress.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--first", action="store_true")
    args = cli.parse_args()
    main(args.root.resolve(), args.first)
