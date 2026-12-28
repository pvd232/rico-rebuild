"""Check independent publisher evidence predicates without registering a synthetic run."""

import numpy as np
import pytest

from rico.experiments.adapert_checkin import pearson_rows
from rico.experiments.adapert_evidence import history, verify_selection


def test_selection_ignores_hold() -> None:
    rows = history(
        "val_pearson_delta: 0.5\ntest_pearson_delta: 0.9\n"
        "val_pearson_delta: 0.6\ntest_pearson_delta: 0.1\n"
    )
    selection = {
        "monitor": "val_pearson_delta",
        "selected_epoch": 3,
        "best_validation_pearson_delta": float(np.float32(0.6)),
    }
    assert verify_selection(selection, rows, complete=False)["hold"] == 0.1
    with pytest.raises(ValueError, match="patience"):
        verify_selection(selection, rows)
    selection["selected_epoch"] = 1
    with pytest.raises(ValueError, match="maximum"):
        verify_selection(selection, rows, complete=False)


def test_pearson_rowwise() -> None:
    pred = np.array([[1, 3, 2], [1, 2, 3]], dtype=float)
    real = np.array([[3, 7, 5], [3, 2, 1]], dtype=float)
    np.testing.assert_allclose(pearson_rows(pred, real), [1, -1], atol=1e-12)
    with pytest.raises(ValueError, match="Constant"):
        pearson_rows(pred, np.ones_like(real))


def test_incomplete_history() -> None:
    with pytest.raises(ValueError, match="Incomplete"):
        history("val_pearson_delta: 0.6")


def test_verify_retained_vectors_and_reject_changed_summary() -> None:
    import hashlib
    import io
    import json

    from rico.experiments.adapert_checkin import verify
    from rico.experiments.adapert_evidence import (
        CONFIG_SHA,
        GENEPT_SHA,
        K562_SHA,
        PUBLISHER,
        SPLIT_SHA,
        TXPERT,
    )

    names = [f"G{i:03d}" for i in range(272)]
    profiles = np.broadcast_to(np.arange(5000, dtype=float), (272, 5000))
    buf = io.BytesIO()
    np.savez_compressed(
        buf, names=names, genes=np.arange(5000), pred=profiles, real=profiles
    )
    runtime = b"torch==2.4.0+cu124\n"
    meta = {
        "publisher": PUBLISHER,
        "txpert": TXPERT,
        "config_sha256": CONFIG_SHA,
        "k562_sha256": K562_SHA,
        "genept_sha256": GENEPT_SHA,
        "split_sha256": SPLIT_SHA,
        "seed": 1,
        "status": "succeeded",
        "split_counts": {"train": 734, "val": 82, "test": 272},
        "original_id": "gs://vp-7abedf2190d7f262fa7880e6b27ab921/viper/adapert-reproduction/20261227/runs/test",
        "checkpoint_sha256": "a" * 64,
        "prediction_sha256": "b" * 64,
        "delta_profiles_sha256": hashlib.sha256(buf.getvalue()).hexdigest(),
        "runtime_sha256": hashlib.sha256(runtime).hexdigest(),
    }
    selection = {
        "monitor": "val_pearson_delta",
        "selected_epoch": 1,
        "best_validation_pearson_delta": float(np.float32(0.6)),
    }
    rows = [
        {"epoch": 2 * i + 1, "tune": 0.6 - 0.001 * i, "hold": 0.5} for i in range(26)
    ]
    raw = {
        "execution": json.dumps(meta).encode(),
        "history": json.dumps(rows).encode(),
        "selection": json.dumps(selection).encode(),
        "profiles": buf.getvalue(),
        "runtime": runtime,
        "results": (
            "perturbation,pearson_delta\n" + "".join(f"{n},1.0\n" for n in names)
        ).encode(),
        "summary": b"pearson_delta\n1.0\n",
    }
    result = verify(raw, {"hold": names})
    assert result["adapert_official_hold_pearson_delta"] == 1.0
    raw["history"] = json.dumps(rows[:2]).encode()
    with pytest.raises(ValueError, match="patience"):
        verify(raw, {"hold": names})
    meta["status"] = "budget_limited"
    raw["execution"] = json.dumps(meta).encode()
    with pytest.raises(ValueError, match="budget-limit"):
        verify(raw, {"hold": names})
    meta["budget_limit"] = {
        "reason": "lease_deadline",
        "training_exit_code": 143,
        "evaluation_exit_code": 0,
        "stopped_at_utc": "2026-12-28T10:35:00+00:00",
        "lease_deadline_utc": "2026-12-28T11:39:07+00:00",
    }
    raw["execution"] = json.dumps(meta).encode()
    assert verify(raw, {"hold": names})["training_status"] == "budget_limited"
    raw["summary"] = b"pearson_delta\n0.9\n"
    with pytest.raises(ValueError, match="aggregate"):
        verify(raw, {"hold": names})
