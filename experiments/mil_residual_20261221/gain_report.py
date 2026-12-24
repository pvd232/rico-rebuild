"""Audit the dynamic process sweep against paired masked-only checkpoints."""

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .gain import WEIGHTS

ROOT = Path(__file__).resolve().parent / "archives"
SEEDS = (123464, 123465, 123466)
REAL = ("low256", "mid256", "high256")
SHUFFLED = ("smid256", "shigh256")


def audit(now: ZipFile, wide: ZipFile, shared: ZipFile) -> dict[str, object]:
    """Verify the seed, mask stream, target mapping, code and replay evidence."""
    history: dict[str, object] = {}
    for seed in SEEDS:
        base = f"wide/mask256_{seed}/"
        baseline = json.loads(wide.read(base + "training.json"))
        spec = json.loads(wide.read(base + "spec.json"))
        starts = set()
        ratios: dict[str, float] = {}
        for arm, weight in WEIGHTS.items():
            key = f"{arm}_{seed}"
            folder = f"gain/{key}/"
            source = "perm256" if arm in SHUFFLED else "real256"
            ref = json.loads(shared.read(f"shared/{source}_{seed}/assignment.json"))
            assignment = json.loads(now.read(folder + "assignment.json"))
            for field in (
                "encoder",
                "head",
                "activities",
                "permutation",
                "assignment",
                "targets",
                "covered",
            ):
                assert assignment[field] == ref[field]
            assert assignment["arm"] == arm
            assert (assignment["targets"] == assignment["activities"]) == (arm in REAL)
            check = json.loads(now.read(f"gain/paired/{arm}.json"))[key]
            for field, file in (("spec", "spec.json"), ("report", "training.json")):
                assert (
                    hashlib.sha256(now.read(folder + file)).hexdigest() == check[field]
                )
            assert now.read(folder + "model.sha").decode().split()[0] == check["model"]
            cfg = json.loads(now.read(folder + "spec.json"))
            assert cfg["patches"] == json.loads(
                now.read(f"gain/paired/libs/{arm}/patches.json")
            )
            for field in ("gain", "raw_fit", "shared"):
                assert (
                    cfg["patches"][field]
                    == hashlib.sha256(now.read(f"gain/arm/{field}.py")).hexdigest()
                )
            for field in (
                "manifest",
                "prior",
                "config",
                "identity_width",
                "response_identity",
            ):
                assert cfg[field] == spec[field]
            trial = json.loads(now.read(folder + "training.json"))
            assert cfg["arm"] == arm and cfg["seed"] == seed == trial["seed"]
            for field in ("teacher_initial_sha256", "basis_sha256"):
                assert trial[field] == baseline[field]
            assert (
                trial["fresh_predictor"]
                and trial["fresh_teacher"]
                and not trial["HOLD_outcome_access"]
            )
            assert (
                trial["selection"]["rule"] == "fixed_epoch_16"
                and trial["selected_epoch"] == 16
            )
            rows = trial["history"]
            assert len(rows) == 16
            assert [r["stream_sha256"] for r in rows] == [
                r["stream_sha256"] for r in baseline["history"]
            ]
            logs = [
                json.loads(line)
                for line in now.read(folder + "gradients.jsonl").splitlines()
            ]
            assert [x["epoch"] for x in logs] == list(range(1, 17))
            norms = [x["norms"] for x in logs]
            assert all(
                np.isfinite(v) and v > 0 for step in norms for v in step.values()
            )
            starts.add((norms[0]["mil"], norms[0]["masked_proxy"]))
            ratios[arm] = norms[0]["process_cosine"] / norms[0]["mil"] / weight
            history[key] = dict(
                weight=weight,
                model=check["model"],
                process_loss=[r["losses"]["process_cosine"] for r in rows],
                masked_loss=[r["losses"]["masked_proxy"] for r in rows],
                process_to_mil=[r["process_cosine"] / r["mil"] for r in norms],
                masked_to_mil=[r["masked_proxy"] / r["mil"] for r in norms],
                gradient_cosines=[r["cosine"] for r in logs],
            )
        assert len(starts) == 1
        for group in (REAL, SHUFFLED):
            initial = [ratios[a] for a in group]
            np.testing.assert_allclose(initial, initial[0], rtol=1e-5)
    return history


def evaluate(now: ZipFile, wide: ZipFile, split: str, n: int) -> dict[str, object]:
    """Use the same paired perturbation bootstrap as the frozen study."""
    scores: dict[str, np.ndarray] = {}
    names = None
    for arm in ("mask256", "base", "control", *WEIGHTS):
        src, root = (now, "gain") if arm in WEIGHTS else (wide, "wide")
        with np.load(io.BytesIO(src.read(f"{root}/paired/{arm}_{split}.npz"))) as table:
            if names is None:
                names = table["perts"]
                assert len(set(names)) == len(names) == n
            np.testing.assert_array_equal(table["perts"], names)
            scores[arm] = np.stack([table[f"{arm}_{s}"] for s in SEEDS])
    assert all(v.shape == (3, n) and np.isfinite(v).all() for v in scores.values())
    pairs = [(a, "mask256") for a in WEIGHTS]
    pairs.extend((a, "s" + a) for a in REAL[1:])
    pairs.extend((a, "low256") for a in REAL[1:])
    pairs.extend((a, "base") for a in REAL)
    draws = np.random.default_rng(1221).integers(n, size=(20000, n), dtype=np.int32)
    contrasts = {}
    for a, b in pairs:
        diff = scores[a] - scores[b]
        d = diff.mean(0)
        contrasts[f"{a}-{b}"] = dict(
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
        contrasts=contrasts,
    )


if __name__ == "__main__":
    with (
        ZipFile(ROOT / "gain.zip") as now,
        ZipFile(ROOT / "wide.zip") as wide,
        ZipFile(ROOT / "shared.zip") as shared,
    ):
        result = dict(
            history=audit(now, wide, shared),
            tune=evaluate(now, wide, "tune", 82),
            hold=evaluate(now, wide, "hold", 272),
        )
        print(json.dumps(result, indent=2, allow_nan=False))
