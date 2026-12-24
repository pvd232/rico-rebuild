"""Verify compact external publisher evidence in a local native VIPER stage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.runs import ExternalRun
from viper.stages import StageContext, build
from viper.storage import workflow

PROJECTION_SHA = "275095c3e97cf77faf8436240c116b9038575bcbae5f49318bcd3ffca6c5337f"
ARMS = ("released", "rico_gene_projection")
SPLITS = ("tune", "hold")
ADAPTER_ARMS = ("released", "txpert_hidden", "graph_off", "graph_on")
ADAPTER_TRAINING = "matched frozen 128D source representation to 64D TxPert affine adapters; FIT-only alignment and MSE; all publisher weights frozen"
FILES = ("scores.json", "projection.json", "execution.json", "delta_profiles.npz")


def _verify_selection(  # noqa: C901
    report: dict[str, Any], tolerance: float, arms: tuple[str, ...] = ARMS
) -> None:
    """Verify adaptive selection and shared training protocol."""
    opt = report["optimizer"]
    limits = (opt["max_updates"], opt["min_updates"], opt["patience"])
    if (
        limits not in ((100, 30, 3), (500, 100, 5))
        or {k: opt[k] for k in ("type", "lr", "weight_decay", "tune_interval")}
        != {"type": "AdamW", "lr": 0.001, "weight_decay": 0.0, "tune_interval": 10}
        or report["seed"] != 1
    ):
        raise ValueError("Fine-tuning protocol differs")
    max_updates, min_updates, patience = limits
    if limits == (500, 100, 5):
        prefix = report["prefix_tune"]
        if (
            report["training"] != ADAPTER_TRAINING
            or hashlib.sha256(
                (json.dumps(prefix, sort_keys=True) + "\n").encode()
            ).hexdigest()
            != report["prefix_tune_sha256"]
            or set(prefix) != set(arms)
        ):
            raise ValueError("Invalid TUNE-only extension prefix")
        for arm in arms:
            prev = prefix[arm]
            if [r["step"] for r in prev] != list(range(0, 101, 10)) or max(
                prev, key=lambda r: r["tune"]
            )["step"] != 100:
                raise ValueError("Extension requires prior TUNE optimum at cap")
            actual = report["selection"][arm]["history"][:11]
            if [r["step"] for r in actual] != list(range(0, 101, 10)):
                raise ValueError("Missing extended prefix")
            np.testing.assert_allclose(
                [r["tune"] for r in actual],
                [r["tune"] for r in prev],
                rtol=0,
                atol=2e-6,
            )
    if set(report["selection"]) != set(arms):
        raise ValueError("Missing matched selection history")
    frozen = set()
    for arm in arms:
        choice = report["selection"][arm]
        history = choice["history"]
        expected_steps = list(range(0, choice["completed_steps"] + 1, 10))
        if [x["step"] for x in history] != expected_steps or not min_updates <= choice[
            "completed_steps"
        ] <= max_updates:
            raise ValueError("Fine-tune validation schedule differs")
        best = max(history, key=lambda x: x["tune"])
        if (
            choice["selected_step"] != best["step"]
            or abs(best["tune"] - report["scores"][arm]["tune"]["pearson_delta"])
            > tolerance
        ):
            raise ValueError("Selection is not the earliest maximum TUNE score")
        if (
            choice["completed_steps"] < max_updates
            and choice["completed_steps"] - choice["selected_step"] < 10 * patience
        ):
            raise ValueError("Patience stop cannot be justified")
        frozen.add(choice["frozen_parameters_sha256"])
    if (
        len(frozen) != 1
        or report["fit_groups"] <= 0
        or report["fit_cells_with_controls"] <= 0
    ):
        raise ValueError("Matched frozen layers or FIT counts differ")


def _verify_adapter(report: dict[str, Any], tolerance: float) -> None:
    """Require exact restricted lineage, matched fit and the frozen baseline."""
    audit = report["representation_audit"]
    if (
        report["checkpoint_sha256"]
        != "f533fb0771b9b7eaa1989cc9a6d056d0c4a69700b33c3573ad84b6bc7268fabb"
        or report["same_checkpoint_weights_sha256"]
        != "5aeb9ccc9a33fe46ddf0d7f99669bed8ffe6dae675f14332634d32f18ea5f06b"
        or audit["source_training_run"] != "01MAM3XKBMD35ZYGKJWY4FB79T"
        or audit["source_preparation_run"] != "01MAM3EHP31QKVKZVRFNC6900K"
        or audit["source_sha256"]["model"]
        != "d3e5f0bd29ae451283293be35a49ebe6a055e51ede2b2d73195363c70b2e6461"
        or audit["source_sha256"]["manifest"]
        != "ca14c73a3626500fa0348043c66df3b38894abd0cd3b91a483c65d653590834c"
        or audit["tune_hold_targets_loaded"] is not False
        or audit["fit_graph_observations"] != 733
        or audit["query_width"] != 128
        or (report["fit_groups"], report["fit_cells_with_controls"]) != (30008, 111770)
    ):
        raise ValueError("Restricted representation or publisher lineage differs")
    align = report["fit_alignment"]
    if (align["ridge"], align["fit_rows"], align["width"], align["target_width"]) != (
        0.001,
        733,
        128,
        64,
    ):
        raise ValueError("Adapter alignment protocol differs")
    if any(
        v["trainable_parameters"] != 8256
        or v["frozen_parameters_sha256"] != report["same_checkpoint_weights_sha256"]
        for v in report["selection"].values()
    ):
        raise ValueError("Adapter capacity or frozen weights differ")
    for split, expected in (("tune", 0.5995929837226868), ("hold", 0.5954940319061279)):
        if (
            abs(report["scores"]["released"][split]["pearson_delta"] - expected)
            > tolerance
        ):
            raise ValueError("Frozen publisher replay differs")
    _verify_selection(report, tolerance, ADAPTER_ARMS[1:])


def verify_scores(  # noqa: C901
    report: dict[str, Any], projection: dict[str, Any]
) -> dict[str, float]:
    """Verify sealed graph-only scope, peer axes and reported mean arithmetic."""
    training = report["training"]
    fine_tune = (
        training
        == "matched graph-only fine-tuning, identical released weights, all FIT cells, frozen basal and decoder, dropout off"
    )
    adapter = training == ADAPTER_TRAINING
    arms = ADAPTER_ARMS if adapter else ARMS
    tolerance = 2e-6 if fine_tune or adapter else 1e-6
    if (
        report["publisher_commit"] != "08d82eea86746b044cf7531f4ec8c5f60e1cb73f"
        or report["projection_sha256"] != PROJECTION_SHA
        or not report["torch"].startswith("2.6.0")
        or (
            not fine_tune
            and not adapter
            and training != "none; one released checkpoint, unchanged weights"
        )
        or report["hold_selection"] is not False
        or set(report["scores"]) != set(arms)
        or not all(
            v["passed"] and v["max_abs"] <= v["absolute_tolerance"] == tolerance
            for v in report["cached_prediction_parity"].values()
        )
    ):
        raise ValueError("Published GAT graph-only replay contract differs")
    if fine_tune:
        _verify_selection(report, tolerance)
    if adapter:
        _verify_adapter(report, tolerance)
    values = {}
    for arm in arms:
        for split, count in zip(SPLITS, (82, 272), strict=True):
            item = report["scores"][arm][split]
            per = item["per_perturbation"]
            names = {"+".join(s for s in p.split("+") if s != "ctrl") for p in per}
            wanted = {
                projection["node_axis"][i] for i in projection["split_indices"][split]
            }
            if names != wanted or len(per) != count or item["perturbations"] != count:
                raise ValueError("Evaluation membership differs")
            scores = np.asarray(list(per.values()), dtype=np.float64)
            if not np.isfinite(scores).all() or (np.abs(scores) > 1 + 1e-10).any():
                raise ValueError("Invalid Pearson values")
            mean = float(scores.mean())
            np.testing.assert_allclose(mean, item["pearson_delta"], atol=2e-7, rtol=0)
            values[f"{arm}.{split}.pearson_delta"] = mean
    coverage = report.get("graph_coverage")
    if not adapter and (
        coverage["all_nodes"]["nodes"] != 9854
        or any(
            item["mapped"] != item["nodes"]
            or item["adapted_incoming"] < item["original_incoming"]
            for key, item in coverage["splits"].items()
        )
    ):
        raise ValueError("Projection remapping dropped publisher evaluation support")
    return values


@build(config=BuildConfig)
def checkin(context: StageContext[BuildConfig]) -> None:  # noqa: C901
    files = {name: context.input_file(Path(name).stem) for name in FILES}
    raw = {name: item.read_bytes() for name, item in files.items()}
    if hashlib.sha256(raw["projection.json"]).hexdigest() != PROJECTION_SHA:
        raise ValueError("Unexpected fixed graph projection")
    report = json.loads(raw["scores.json"])
    projection = json.loads(raw["projection.json"])
    execution_meta = json.loads(raw["execution.json"])
    values = verify_scores(report, projection)
    import io

    if (
        hashlib.sha256(raw["delta_profiles.npz"]).hexdigest()
        != report["delta_profiles_sha256"]
    ):
        raise ValueError("Independent score input hash differs")
    arms = ADAPTER_ARMS if report["training"] == ADAPTER_TRAINING else ARMS
    with np.load(io.BytesIO(raw["delta_profiles.npz"]), allow_pickle=False) as data:
        for split in SPLITS:
            for arm in arms[1:]:
                np.testing.assert_array_equal(
                    data[f"released_{split}_names"], data[f"{arm}_{split}_names"]
                )
                np.testing.assert_array_equal(
                    data[f"released_{split}_observed"], data[f"{arm}_{split}_observed"]
                )
                if (
                    report["scores"]["released"][split]["cells"]
                    != report["scores"][arm][split]["cells"]
                ):
                    raise ValueError("Compared cell counts differ")
        for arm in arms:
            for split, count in zip(SPLITS, (82, 272), strict=True):
                prefix = f"{arm}_{split}"
                names = data[prefix + "_names"].tolist()
                a = data[prefix + "_predicted"].astype(np.float64)
                b = data[prefix + "_observed"].astype(np.float64)
                if (
                    a.shape != b.shape
                    or a.shape != (count, 5000)
                    or names != sorted(report["scores"][arm][split]["per_perturbation"])
                ):
                    raise ValueError("Independent Pearson axes differ")
                a -= a.mean(1, keepdims=True)
                b -= b.mean(1, keepdims=True)
                denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
                scores = np.divide(
                    (a * b).sum(1),
                    denominator,
                    out=np.zeros(count),
                    where=denominator > 0,
                )
                expected = np.asarray(
                    [report["scores"][arm][split]["per_perturbation"][n] for n in names]
                )
                np.testing.assert_allclose(scores, expected, atol=2e-6, rtol=0)
                np.testing.assert_allclose(
                    scores.mean(),
                    values[f"{arm}.{split}.pearson_delta"],
                    atol=2e-6,
                    rtol=0,
                )

    if (
        execution_meta["status"] != "succeeded"
        or execution_meta["publisher_archive_sha256"]
        != "b125867e5e15a30ea3d0420b077e8ec06c3e32a950f4c706cd32d4d2dbe2aa4b"
    ):
        raise ValueError("External execution receipt differs")
    record = ExternalRun.model_validate(
        dict(
            original_id=execution_meta["original_id"],
            status="succeeded",
            seed=1,
            config={
                **execution_meta,
                "verification_scope": "Exact retained evidence bytes, split axes and independently recomputed Pearson of matched-control group-mean delta profiles; not independent cell-level inference",
            },
            reported_metrics=values,
            evidence=[
                dict(
                    path=name, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)
                )
                for name, data in raw.items()
            ],
        )
    )
    record.verify_files(files)
    context.outputs["record"].write_text(record.model_dump_json(indent=2) + "\n")
    context.outputs["scores"].write_bytes(raw["scores.json"])
    context.outputs["metrics"].write_text(
        json.dumps(values, indent=2, sort_keys=True) + "\n"
    )


def run(root: Path, location: Path) -> Path:
    declaration = stage(
        checkin,
        stage_id=(
            "checkin_txpert_representation_adapter"
            if location.name
            in ("txpert_adapter_evidence", "txpert_adapter_extended_evidence")
            else "checkin_txpert_graph_finetune"
            if location.name == "txpert_finetune_evidence"
            else "checkin_txpert_graph_transfer"
        ),
        inputs={
            Path(f).stem: input(
                Path(f).stem,
                path=(location / f).as_posix(),
                data_role=DataRole.TEST,
            )
            for f in FILES
        },
        outputs={
            k: output(relative_path=f"{k}.json", data_role=DataRole.TEST)
            for k in ("record", "scores", "metrics")
        },
        file_access="declared",
        reuse="verified",
    )
    with workflow(root, destination="local"):
        result = execution.run(
            plan(stage=declaration, output="scores", framework="numpy"), root=root
        )
        if (
            result.status != "succeeded"
            or api.verify_run(run=result.path).status != "ok"
        ):
            raise RuntimeError("Publisher evidence check-in verification failed")
        return result.path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--location", type=Path, required=True)
    args = parser.parse_args()
    print(run(Path.cwd(), args.location), flush=True)


if __name__ == "__main__":
    main()
