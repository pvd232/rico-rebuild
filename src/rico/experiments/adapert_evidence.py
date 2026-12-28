"""Export compact, independent pseudobulk evidence from a completed AdaPert run."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anndata import AnnData

import numpy as np

PUBLISHER = "2c52f27d5c4a03f679b203963bdbe1a8fe9d016d"
TXPERT = "08d82eea86746b044cf7531f4ec8c5f60e1cb73f"
CONFIG_SHA = "51bcff72de5658934f33893e398413fa1fbd32263d91eb43c80d88730efe05bc"
K562_SHA = "1145286bf8c0fb45bf3e77c0eca3448250652a29aff540b03e8c915933d0ee43"
GENEPT_SHA = "6193575dcbd7bbf214c8ca3eb518cb3d13272443f98ecd6c26402411a7ca745e"
SPLIT_SHA = "d05a0fe13bf24a4892a54ed8840d67c0a8322456e8a7ba50625b3ab0dd6f464c"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def history(text: str) -> list[dict[str, float]]:
    val = re.findall(r"\bval_pearson_delta: ([0-9.eE+-]+)", text)
    hold = re.findall(r"\btest_pearson_delta: ([0-9.eE+-]+)", text)
    if not val or len(val) != len(hold) or len(val) > 100:
        raise ValueError("Incomplete publisher validation history")
    return [
        {"epoch": 2 * (i + 1) - 1, "tune": float(v), "hold": float(h)}
        for i, (v, h) in enumerate(zip(val, hold, strict=True))
    ]


def verify_selection(
    selection: dict, rows: list[dict], *, complete: bool = True
) -> dict:
    """Lightning selects maximum float32 validation score, never the test score."""
    if selection["monitor"] != "val_pearson_delta" or not rows:
        raise ValueError("Unexpected checkpoint selection")
    if [r["epoch"] for r in rows] != list(range(1, 2 * len(rows), 2)):
        raise ValueError("Validation schedule differs")
    vals = np.array([r["tune"] for r in rows], dtype=np.float32)
    if not np.isfinite(vals).all() or not np.isfinite([r["hold"] for r in rows]).all():
        raise ValueError("Nonfinite validation history")
    index = int(np.argmax(vals))
    best = rows[index]
    if complete and len(rows) < 100 and len(rows) - 1 - index < 25:
        raise ValueError("Publisher run did not reach cap or early-stopping patience")
    if (
        selection["selected_epoch"] != best["epoch"]
        or abs(selection["best_validation_pearson_delta"] - float(max(vals))) > 2e-7
    ):
        raise ValueError("Selected epoch is not earliest maximum validation score")
    return best


def delta_profiles(adata: AnnData, label: str, names: list[str]) -> np.ndarray:
    """Calculate each perturbation's mean minus the global control mean."""
    labels = adata.obs[label].to_numpy(str)
    ctrl = labels == "non-targeting"
    if ctrl.sum() != 10691:
        raise ValueError("Unexpected control population")

    def mean(mask: np.ndarray) -> np.ndarray:
        return np.asarray(adata.X[mask].mean(axis=0, dtype=np.float64)).ravel()

    control = mean(ctrl)
    return np.stack([mean(labels == n) - control for n in names])


def validate_budget_limit(receipt: dict) -> None:
    """Distinguish a real lease cutoff from successful early stopping."""
    from datetime import datetime

    if (
        receipt.get("reason") != "lease_deadline"
        or not isinstance(receipt.get("training_exit_code"), int)
        or receipt.get("evaluation_exit_code") != 0
    ):
        raise ValueError("Invalid budget-limit receipt")
    stopped = datetime.fromisoformat(receipt["stopped_at_utc"])
    deadline = datetime.fromisoformat(receipt["lease_deadline_utc"])
    if (
        stopped.tzinfo is None
        or deadline.tzinfo is None
        or not 0 <= (deadline - stopped).total_seconds() <= 7200
    ):
        raise ValueError("Budget cutoff is not near the verified lease deadline")


def export(root: Path, destination: Path, *, budget_limited: bool = False) -> None:  # noqa: C901
    """Export selected predictions and the release's evaluator outputs."""
    import shutil
    import subprocess

    import anndata as ad

    code = root / "AdaPert"
    files = root / "receipts"
    logs = root / "logs"
    budget = None
    if budget_limited:
        budget = json.loads((files / "budget-limit.json").read_text())
        validate_budget_limit(budget)
        if (
            int((logs / "train.exit").read_text()) != budget["training_exit_code"]
            or int((logs / "budget-eval.exit").read_text()) != 0
        ):
            raise ValueError("Actual exit codes differ from budget receipt")
    elif any(
        (logs / f"{step}.exit").read_text().strip() != "0" for step in ("train", "job")
    ):
        raise ValueError("Publisher training did not complete")

    def revision(path: Path) -> str:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()

    fixed = {
        "publisher": revision(code),
        "txpert": revision(root / "TxPert"),
        "config_sha256": digest(code / "configs/adapert-k562.yaml"),
        "k562_sha256": digest(code / "K562_single_cell_line.zip"),
        "genept_sha256": digest(code / "GenePT_emebdding_v2.zip"),
    }
    if tuple(fixed.values()) != (PUBLISHER, TXPERT, CONFIG_SHA, K562_SHA, GENEPT_SHA):
        raise ValueError("Publisher inputs differ")
    selection = json.loads((files / "selection.json").read_text())
    rows = history((logs / "train.log").read_text())
    verify_selection(selection, rows, complete=not budget_limited)
    checkpoint = code / selection["checkpoint"]
    predicted = code / "predictions/adapert_k562.h5ad"
    data = code / "research/cache/K562_single_cell_line"
    split_path = data / "splits/predefined/train_test_split.pkl"
    if digest(split_path) != SPLIT_SHA:
        raise ValueError("Released split archive differs")
    with split_path.open("rb") as stream:
        split = pickle.load(stream)
    counts = {k: len(v) for k, v in split.items()}
    if counts != {"train": 734, "val": 82, "test": 272}:
        raise ValueError("Publisher perturbation split differs")
    names = sorted(p.replace("+ctrl", "") for p in split["test"])
    real = ad.read_h5ad(data / "de_adata_test.h5ad")
    pred = ad.read_h5ad(predicted)
    if real.shape != (161662, 5000) or pred.shape != (49166, 5000):
        raise ValueError("Unexpected publisher matrix dimensions")
    if not np.array_equal(real.var_names, pred.var_names):
        raise ValueError("Gene ordering differs")
    if set(pred.obs.pert_name) != set(names) | {"non-targeting"}:
        raise ValueError("Predictions differ from held-out membership")
    mask = real.obs.condition.isin(split["test"])
    if mask.sum() != 38475 or set(real.obs.loc[mask, "gene_name"]) != set(names):
        raise ValueError("Real test population differs")
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination / "delta_profiles.npz",
        names=np.asarray(names, dtype=str),
        genes=np.asarray(real.var_names, dtype=str),
        pred=delta_profiles(pred, "pert_name", names),
        real=delta_profiles(real, "gene_name", names),
    )
    official = code / "eval_results/adapert_k562"
    for suffix in ("results", "summary"):
        shutil.copyfile(
            official / f"adapert_k562_{suffix}.csv",
            destination / f"official_{suffix}.csv",
        )
    shutil.copyfile(files / "train-lock.txt", destination / "train-lock.txt")
    (destination / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    (destination / "history.json").write_text(json.dumps(rows, indent=2) + "\n")
    receipt = {
        **fixed,
        "original_id": (logs / "run-prefix").read_text().strip(),
        "status": "budget_limited" if budget_limited else "succeeded",
        **({"budget_limit": budget} if budget is not None else {}),
        "seed": 1,
        "split_counts": counts,
        "split_sha256": digest(split_path),
        "checkpoint_sha256": digest(checkpoint),
        "prediction_sha256": digest(predicted),
        "runtime_sha256": digest(files / "train-lock.txt"),
        "delta_profiles_sha256": digest(destination / "delta_profiles.npz"),
        "verification_scope": "Independent mean-delta Pearson from retained publisher predictions; not independent model inference.",
    }
    (destination / "execution.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--budget-limited", action="store_true")
    args = parser.parse_args()
    export(args.root, args.destination, budget_limited=args.budget_limited)


if __name__ == "__main__":
    main()
