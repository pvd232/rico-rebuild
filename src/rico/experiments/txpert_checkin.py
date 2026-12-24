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
FILES = ("scores.json", "projection.json", "execution.json", "delta_profiles.npz")


def verify_scores(
    report: dict[str, Any], projection: dict[str, Any]
) -> dict[str, float]:
    """Verify sealed graph-only scope, peer axes and reported mean arithmetic."""
    if (
        report["publisher_commit"] != "08d82eea86746b044cf7531f4ec8c5f60e1cb73f"
        or report["projection_sha256"] != PROJECTION_SHA
        or not report["torch"].startswith("2.6.0")
        or report["training"] != "none; one released checkpoint, unchanged weights"
        or report["hold_selection"] is not False
        or set(report["scores"]) != set(ARMS)
        or not all(
            v["passed"] and v["max_abs"] <= v["absolute_tolerance"] == 1e-6
            for v in report["cached_prediction_parity"].values()
        )
    ):
        raise ValueError("Published GAT graph-only replay contract differs")
    values = {}
    for arm in ARMS:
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
            np.testing.assert_allclose(mean, item["pearson_delta"], atol=2e-12, rtol=0)
            values[f"{arm}.{split}.pearson_delta"] = mean
    coverage = report["graph_coverage"]
    if coverage["all_nodes"]["nodes"] != 9854 or any(
        item["mapped"] != item["nodes"]
        or item["adapted_incoming"] < item["original_incoming"]
        for key, item in coverage["splits"].items()
    ):
        raise ValueError("Projection remapping dropped publisher evaluation support")
    return values


@build(config=BuildConfig)
def checkin(context: StageContext[BuildConfig]) -> None:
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
    with np.load(io.BytesIO(raw["delta_profiles.npz"]), allow_pickle=False) as data:
        for split in SPLITS:
            np.testing.assert_array_equal(
                data[f"released_{split}_names"],
                data[f"rico_gene_projection_{split}_names"],
            )
            np.testing.assert_array_equal(
                data[f"released_{split}_observed"],
                data[f"rico_gene_projection_{split}_observed"],
            )
            if (
                report["scores"]["released"][split]["cells"]
                != report["scores"]["rico_gene_projection"][split]["cells"]
            ):
                raise ValueError("Compared cell counts differ")
        for arm in ARMS:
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
        stage_id="checkin_txpert_graph_transfer",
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
