"""Audit matched trajectories and refit-free interventions from the score archives.

Use one score per perturbation per seed. Intervals resample paired perturbations
after averaging the three score differences, conditional on these seeds.
"""

import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent / "archives"
SEEDS = (123464, 123465, 123466)
NEW = ("aux256", "real256", "perm256")
ARMS = ("learn256", *NEW)


def check_training(now: ZipFile, old: ZipFile) -> dict[str, object]:
    """Match each fit to the previous fixed-proxy reference at the same seed."""
    output: dict[str, object] = {}
    fixed = set()
    for s in SEEDS:
        previous = json.loads(old.read(f"wide/learn256_{s}/training.json"))
        spec = json.loads(old.read(f"wide/learn256_{s}/spec.json"))
        heads = []
        starts = []
        for arm in NEW:
            key = f"{arm}_{s}"
            path = f"shared/{key}/"
            trial = json.loads(now.read(path + "training.json"))
            cfg = json.loads(now.read(path + "spec.json"))
            perm = json.loads(now.read(path + "assignment.json"))
            logs = [
                json.loads(line)
                for line in now.read(path + "gradients.jsonl").splitlines()
            ]
            assert cfg["arm"] == arm and cfg["seed"] == s == trial["seed"]
            assert all(
                cfg[k] == spec[k]
                for k in (
                    "manifest",
                    "prior",
                    "config",
                    "identity_width",
                    "response_identity",
                )
            )
            assert trial["teacher_initial_sha256"] == previous["teacher_initial_sha256"]
            assert trial["basis_sha256"] == previous["basis_sha256"]
            assert (
                not trial["HOLD_outcome_access"]
                and trial["fresh_predictor"]
                and trial["fresh_teacher"]
            )
            assert (
                trial["selected_epoch"] == 16
                and trial["selection"]["rule"] == "fixed_epoch_16"
            )
            assert [x["epoch"] for x in logs] == list(range(1, 17))
            assert [x["stream_sha256"] for x in trial["history"]] == [
                x["stream_sha256"] for x in previous["history"]
            ]
            assert perm["covered"] == 1404 and sorted(perm["assignment"]) == list(
                range(1703)
            )
            fixed.add(
                tuple(
                    perm[k] for k in ("fixed", "encoder", "activities", "permutation")
                )
            )
            if arm == "aux256":
                assert perm["targets"] is None and perm["head"] is None
            else:
                heads.append(perm["head"])
                assert (perm["targets"] == perm["activities"]) == (arm == "real256")
            starts.append((logs[0]["norms"]["mil"], logs[0]["norms"]["masked_proxy"]))
            seq = trial["history"]
            names = list(logs[0]["norms"])
            assert all(
                np.isfinite(float(t["norms"][n])) and t["norms"][n] > 0
                for n in names
                for t in logs
            )
            assert ("process_cosine" in names) == (arm != "aux256")
            output[key] = dict(
                native_tune=[x["metrics"]["pearson_delta"] for x in seq],
                masked_loss=[x["losses"]["masked_proxy"] for x in seq],
                process_loss=[
                    x["losses"]["process_cosine"]
                    for x in seq
                    if "process_cosine" in x["losses"]
                ],
                relative_norm={
                    n: [x["norms"][n] / x["norms"]["mil"] for x in logs]
                    for n in names
                    if n != "mil"
                },
                cosine={n: [x["cosine"][n] for x in logs] for n in logs[0]["cosine"]},
                predictor_seconds=sum(x["pass_seconds"] for x in seq),
            )
        assert len(set(starts)) == 1 and len(set(heads)) == 1
    assert len(fixed) == 1
    return output


def evaluate(now: ZipFile, old: ZipFile, split: str, n: int) -> dict[str, object]:
    """Check row order, fixed-graph parity and paired real/shuffled controls."""
    scores: dict[str, np.ndarray] = {}
    previous = np.load(io.BytesIO(old.read(f"wide/paired/learn256_{split}.npz")))
    names = previous["perts"]
    assert len(set(names)) == len(names) == n
    pairs = [
        ("real256", "aux256"),
        ("real256", "perm256"),
        ("perm256", "aux256"),
        ("aux256", "learn256"),
        ("aux256", "mask256"),
        ("real256", "mask256"),
        ("real256", "learn256"),
        ("real256", "control"),
        ("real256", "base"),
    ]
    for arm in ("base", "control", "mask256", "graph256", *ARMS):
        if arm in NEW:
            src = now.read(f"shared/paired/{arm}_{split}.npz")
        elif arm == "learn256":
            src = now.read(f"shared/reference/{arm}_{split}.npz")
        else:
            src = old.read(f"wide/paired/{arm}_{split}.npz")
        with np.load(io.BytesIO(src)) as table:
            np.testing.assert_array_equal(table["perts"], names)
            scores[arm] = np.stack([table[f"{arm}_{s}"] for s in SEEDS])
            if arm == "learn256":
                for k in previous.files:
                    np.testing.assert_array_equal(table[k], previous[k])
            if arm in ARMS:
                for label in ("zero", "true", "shuffle"):
                    other = np.stack([table[f"{label}_{s}"] for s in SEEDS])
                    if label == "zero":
                        np.testing.assert_allclose(
                            scores[arm], other, rtol=1e-5, atol=1e-6
                        )
                    else:
                        scores[arm + "_" + label] = other
                pairs.extend([(arm + "_true", arm), (arm + "_true", arm + "_shuffle")])
    assert all(v.shape == (3, n) and np.isfinite(v).all() for v in scores.values())
    draws = np.random.default_rng(1221).integers(n, size=(20000, n), dtype=np.int32)
    comparisons = {}
    for a, b in pairs:
        diff = scores[a] - scores[b]
        d = diff.mean(0)
        comparisons[f"{a}-{b}"] = dict(
            mean=float(d.mean()),
            wins=int((d > 0).sum()),
            seeds=diff.mean(1).tolist(),
            interval=np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist(),
        )
    return dict(
        scores={
            k: dict(mean=float(v.mean()), seeds=v.mean(1).tolist())
            for k, v in scores.items()
        },
        contrasts=comparisons,
    )


if __name__ == "__main__":
    with ZipFile(ROOT / "shared.zip") as now, ZipFile(ROOT / "wide.zip") as old:
        result = dict(
            history=check_training(now, old),
            tune=evaluate(now, old, "tune", 82),
            hold=evaluate(now, old, "hold", 272),
        )
        print(json.dumps(result, indent=2, allow_nan=False))
