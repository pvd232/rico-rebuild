"""Retain a verified external AdaPert run with native VIPER metric citations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path

import numpy as np
from viper import api, execution, ontology
from viper.artifact_values import Readable
from viper.authoring import input, plan, stage
from viper.catalog import MeasurementQuery, catalog
from viper.config import DiagnosticConfig
from viper.metrics import FloatComparator, MetricDependency, measure, metric
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, diagnostic
from viper.storage import workflow

from rico.experiments.adapert_evidence import (
    CONFIG_SHA,
    GENEPT_SHA,
    K562_SHA,
    PUBLISHER,
    SPLIT_SHA,
    TXPERT,
    validate_budget_limit,
    verify_selection,
)

FILES = {
    "execution": "execution.json",
    "selection": "selection.json",
    "history": "history.json",
    "results": "official_results.csv",
    "summary": "official_summary.csv",
    "profiles": "delta_profiles.npz",
    "runtime": "train-lock.txt",
}
STAGE_ID = "checkin_adapert_publisher_reference"


def pearson_rows(pred: np.ndarray, real: np.ndarray) -> np.ndarray:
    """Recompute Pearson on independent, control-centered pseudobulks."""
    x, y = np.asarray(pred, dtype=np.float64), np.asarray(real, dtype=np.float64)
    if (
        x.shape != y.shape
        or x.ndim != 2
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid delta profiles")
    x, y = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    if (denom == 0).any():
        raise ValueError("Constant profile cannot support a finite Pearson score")
    return np.sum(x * y, axis=1) / denom


def verify_protocol(meta: dict, raw: dict[str, bytes]) -> None:
    """Check publisher pins and compact artifact hashes."""
    expected = {
        "publisher": PUBLISHER,
        "txpert": TXPERT,
        "config_sha256": CONFIG_SHA,
        "k562_sha256": K562_SHA,
        "genept_sha256": GENEPT_SHA,
        "split_sha256": SPLIT_SHA,
        "seed": 1,
        "split_counts": {"train": 734, "val": 82, "test": 272},
    }
    if meta.get("status") == "budget_limited":
        validate_budget_limit(meta.get("budget_limit", {}))
    elif meta.get("status") != "succeeded" or "budget_limit" in meta:
        raise ValueError("Unknown publisher execution status")
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("Publisher source or protocol differs")
    if not meta.get("original_id", "").startswith(
        "gs://vp-7abedf2190d7f262fa7880e6b27ab921/viper/adapert-reproduction/20261227/runs/"
    ) or any(
        not re.fullmatch(r"[0-9a-f]{64}", meta.get(k, ""))
        for k in ("checkpoint_sha256", "prediction_sha256")
    ):
        raise ValueError("Missing authenticated external artifact references")
    for key, field in (
        ("profiles", "delta_profiles_sha256"),
        ("runtime", "runtime_sha256"),
    ):
        if hashlib.sha256(raw[key]).hexdigest() != meta[field]:
            raise ValueError("Evidence hash differs")


def verify(raw: dict[str, bytes], membership: dict) -> dict:
    """Verify checkpoint selection, exact test membership and official scores."""
    meta = json.loads(raw["execution"])
    verify_protocol(meta, raw)
    rows = json.loads(raw["history"])
    best = verify_selection(
        json.loads(raw["selection"]), rows, complete=meta["status"] == "succeeded"
    )
    names_expected = sorted(membership["hold"])
    with np.load(io.BytesIO(raw["profiles"]), allow_pickle=False) as a:
        names = a["names"].tolist()
        if (
            names != names_expected
            or len(names) != 272
            or len(set(a["genes"].tolist())) != 5000
        ):
            raise ValueError("Released HOLD membership or gene axis differs")
        if a["pred"].shape != (272, 5000):
            raise ValueError("Unexpected profile shape")
        independent = pearson_rows(a["pred"], a["real"])
    data = list(csv.DictReader(io.StringIO(raw["results"].decode())))
    by_name = {r["perturbation"]: float(r["pearson_delta"]) for r in data}
    if len(data) != 272 or set(by_name) != set(names):
        raise ValueError("Official evaluator membership differs")
    official = np.array([by_name[n] for n in names])
    np.testing.assert_allclose(independent, official, rtol=0, atol=5e-5)
    summary = list(csv.DictReader(io.StringIO(raw["summary"].decode())))
    if len(summary) != 1:
        raise ValueError("Expected exactly one official summary")
    hold = float(summary[0]["pearson_delta"])
    if not math.isclose(hold, math.fsum(official) / 272, abs_tol=1e-12, rel_tol=0):
        raise ValueError("Official aggregate differs from mean per-perturbation scores")
    if abs(hold - float(independent.mean())) > 2e-6:
        raise ValueError("Independent aggregate differs")
    return {
        "adapert_tune_pearson_delta": best["tune"],
        "adapert_internal_hold_pearson_delta": best["hold"],
        "adapert_official_hold_pearson_delta": hold,
        "independent_hold": float(independent.mean()),
        "maximum_per_perturbation_error": float(np.max(np.abs(independent - official))),
        "selected_epoch": best["epoch"],
        "validation_checks": len(rows),
        "training_status": meta["status"],
    }


@diagnostic(config=DiagnosticConfig)
def checkin(context: StageContext[DiagnosticConfig]) -> None:
    files = {k: context.input_file(k) for k in FILES}
    raw = {k: v.read_bytes() for k, v in files.items()}
    result = verify(raw, json.loads(context.input_file("membership").read_text()))
    meta = json.loads(raw["execution"])
    record = {
        "record_kind": "external_publisher_execution",
        "original_id": meta["original_id"],
        "status": meta["status"],
        "seed": 1,
        "config": meta,
        "reported_metrics": {
            k: v for k, v in result.items() if k.endswith("pearson_delta")
        },
        "evidence": [
            {"path": FILES[k], "sha256": hashlib.sha256(v).hexdigest(), "bytes": len(v)}
            for k, v in raw.items()
        ],
    }
    context.outputs["record"].write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    context.outputs["report"].write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


@metric(metric_id="adapert_tune_pearson_delta")
def tune(report: Readable) -> float:
    return float(json.loads(report.read_text())["adapert_tune_pearson_delta"])


@metric(metric_id="adapert_internal_hold_pearson_delta")
def internal_hold(report: Readable) -> float:
    return float(json.loads(report.read_text())["adapert_internal_hold_pearson_delta"])


@metric(metric_id="adapert_official_hold_pearson_delta")
def official_hold(report: Readable) -> float:
    return float(json.loads(report.read_text())["adapert_official_hold_pearson_delta"])


METRICS = tune, internal_hold, official_hold
METRIC_IDS = (
    "adapert_tune_pearson_delta",
    "adapert_internal_hold_pearson_delta",
    "adapert_official_hold_pearson_delta",
)


def run(root: Path, location: Path, destination: Path) -> str:
    roles = {"selection": DataRole.TUNE}
    declaration = stage(
        checkin,
        stage_id=STAGE_ID,
        inputs={
            **{
                k: input(
                    k,
                    path=(location / name).relative_to(root).as_posix(),
                    data_role=roles.get(k, DataRole.TEST),
                )
                for k, name in FILES.items()
            },
            "membership": input(
                "membership",
                path="configs/inputs/txpert_partition.json",
                data_role=DataRole.TEST,
            ),
        },
        outputs={
            k: output(relative_path=f"{k}.json", data_role=DataRole.TEST)
            for k in ("report", "record")
        },
        computations=tuple(
            measure(
                m,
                dependencies=(
                    MetricDependency(
                        source="artifact", name="report", data_role=DataRole.TEST
                    ),
                ),
                comparator=FloatComparator(mode="exact"),
            )
            for m in METRICS
        ),
        reuse="verified",
        file_access="declared",
    )
    with workflow(root, destination="local"):
        result = execution.run(
            plan(stage=declaration, output="report", framework="numpy", seed=1),
            root=root,
        )
        verified = api.verify_run(run=result.path)
        if result.status != "succeeded" or verified.status != "ok":
            raise RuntimeError("AdaPert evidence check-in failed")
        report = json.loads(result.outputs["report"].read_text())
        index = catalog(root=root)
        rows = index.measurements(
            MeasurementQuery(
                run_ids=(verified.run_id,),
                stage_ids=(STAGE_ID,),
                metric_ids=METRIC_IDS,
                limit=3,
            )
        ).items
        if len(rows) != 3 or {r.metric_id for r in rows} != set(METRIC_IDS):
            raise ValueError("Expected one native citation per metric")
        cites = {}
        for row in rows:
            value = index.resolve(row.citation)
            if not isinstance(value, ontology.Result) or not isinstance(
                value.value, float
            ):
                raise ValueError("Native metric is not a scalar result")
            if value.value.hex() != float(report[row.metric_id]).hex():
                raise ValueError("Native citation differs from report")
            cites[row.metric_id] = {
                "value": value.value,
                "citation": row.citation.model_dump(mode="json"),
                "measurement": row.measurement.model_dump(mode="json"),
                "run_id": verified.run_id,
            }
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        (destination / "record.json").write_bytes(result.outputs["record"].read_bytes())
        (destination / "citations.json").write_text(json.dumps(cites, indent=2) + "\n")
        return verified.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--location", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(run(Path.cwd(), args.location.resolve(), args.destination), flush=True)


if __name__ == "__main__":
    main()
