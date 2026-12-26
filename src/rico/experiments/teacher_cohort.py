"""Matched FIT cohort and cell-bag ablation through native Viper stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal, cast

import torch
from viper import api, execution
from viper.artifact_values import Artifact
from viper.artifacts import artifact
from viper.authoring import StageInputDraft, plan, stage
from viper.catalog import ArtifactQuery, catalog
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

from rico.domain.mil.fit_folds import SEEDS, fold_partition
from rico.domain.mil.inputs import load_tensor_input, read_manifest
from rico.domain.mil.serialization import (
    file_sha256,
    load_tensor_file,
    save_tensor_file,
)
from rico.domain.mil.tensors import CellPoolPayload
from rico.experiments.fit_retention import PREPARED, prepare, run_one
from rico.experiments.masked_proxy_reliability import AXIS, MEMBERSHIP
from rico.stages.mil.published_fit import read_partition

Arm = Literal["additional", "mean_published", "mean_full"]
ARMS: tuple[Arm, ...] = ("additional", "mean_published", "mean_full")
PRIOR = Path("experiments/fit_retention/evidence/summary.json")


@torch.no_grad()
def mean_pool(cells: CellPoolPayload) -> CellPoolPayload:
    """Replace every FIT cell with its own perturbation's population mean.

    Retain offsets, masks and sampling cardinalities. The teacher still sees
    the same shape and identity features but no cell-to-cell variation.
    """
    values = cells["values"]
    offsets = cells["offsets"].tolist()
    if (
        values.ndim != 2
        or not values.is_floating_point()
        or len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] != len(values)
        or any(a >= b for a, b in zip(offsets, offsets[1:]))
        or not bool(torch.isfinite(values).all())
    ):
        raise ValueError("Invalid FIT cell pool")
    collapsed = torch.empty_like(values)
    for start, stop in zip(offsets, offsets[1:]):
        mean = values[start:stop].mean(dim=0, dtype=torch.float64).to(values.dtype)
        collapsed[start:stop] = mean
    return CellPoolPayload(
        values=collapsed, offsets=cells["offsets"], farthest=cells["farthest"]
    )


class MeanTeacherConfig(BuildConfig):
    fold: int
    arm: Literal["mean_published", "mean_full"]
    published_count: int
    additional_count: int
    control_run: str


@build(config=MeanTeacherConfig)
def collapse_cell_pool(context: StageContext[MeanTeacherConfig]) -> None:
    config = context.config
    manifest_path = context.input_file("manifest")
    manifest = read_manifest(manifest_path)
    scope = manifest["scope"]
    if (
        scope.get("fit_fold") != config.fold
        or scope.get("fit") != config.published_count + config.additional_count
        or scope.get("original_tune_hold_outcomes_access") is not False
        or scope.get("hold_outcomes_in_training_inputs") is not False
    ):
        raise ValueError("Mean teacher source is not the matched FIT-only bank")
    cells = load_tensor_input(
        "cell_pool", context.input_file("cell_pool"), manifest, device="cpu"
    )
    if len(cells["offsets"]) != config.published_count + config.additional_count + 1:
        raise ValueError("Cell bag axis differs from the FIT membership")
    source_sha = manifest["files"]["cell_pool"]["sha256"]
    output_path = context.outputs["cell_pool"]
    save_tensor_file(output_path, mean_pool(cells))
    manifest["files"]["cell_pool"] = dict(
        sha256=file_sha256(output_path), bytes=output_path.stat().st_size
    )
    scope.update(
        retention_arm=config.arm,
        published_count=config.published_count,
        additional_count=config.additional_count,
        teacher_observation="repeated_fit_population_mean",
        source_cell_pool_sha256=source_sha,
        source_manifest_sha256=file_sha256(manifest_path),
        source_control_run=config.control_run,
    )
    context.outputs["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")


def by_digest(root: Path, name: str, digest: str, role: DataRole) -> Artifact:
    """Resolve an exact native output; never substitute an unverified replica."""
    rows = (
        catalog(root=root)
        .artifacts(
            ArtifactQuery(
                artifact_names=(name,),
                sha256=digest,
                data_roles=(role,),
                limit=50,
            )
        )
        .items
    )
    for row in rows:
        if len(row.files) == 1 and row.files[0].file.sha256 == digest:
            return artifact(row, root=root)
    raise ValueError(f"Missing verified native input {name}: {digest}")


def control_rows(root: Path, fold: int, cohort: str) -> list[dict[str, object]]:
    summary = json.loads((root / PRIOR).read_text())
    rows = [r for r in summary["runs"] if r["fold"] == fold and r["arm"] == cohort]
    if len(rows) != len(SEEDS) or {r["seed"] for r in rows} != set(SEEDS):
        raise ValueError("Historical matched controls are incomplete")
    return rows


def prior_bank(
    root: Path, fold: int, arm: Arm
) -> tuple[dict[str, StageInputDraft], MeanTeacherConfig]:
    """Read the actual input identities from the controls' initial teacher checkpoints."""
    cohort = "published" if arm == "mean_published" else "full"
    rows = control_rows(root, fold, cohort)
    expected_hashes = None
    outer_sha = None
    for row in rows:
        run_id = str(row["run_id"])
        if api.verify_run(run=run_id, root=root).status != "ok":
            raise ValueError("Historical control is not verified")
        teacher = artifact(run_id, "model", stage="initialize_cell_teacher", root=root)
        report = artifact(
            run_id,
            "report",
            stage="score_retention_outer_fold"
            if cohort == "published"
            else "score_region_outer_fold",
            root=root,
        )
        hashes = load_tensor_file(teacher, device="cpu")["input_sha256"]
        truth = json.loads(report.read_bytes())["outer_truth_sha256"]
        if expected_hashes is not None and (
            hashes != expected_hashes or truth != outer_sha
        ):
            raise ValueError("Matched controls did not use the exact same bank")
        expected_hashes, outer_sha = hashes, truth
    if expected_hashes is None or outer_sha is None:
        raise ValueError("Missing control input identities")
    assets = {
        name: by_digest(root, name, expected_hashes[name], DataRole.TUNE)
        for name in ("response_data", "dependency", "cell_pool", "manifest")
    }
    manifest = json.loads(assets["manifest"].read_bytes())
    assets["tune_truth"] = by_digest(
        root, "tune_truth", manifest["files"]["tune_truth"]["sha256"], DataRole.TUNE
    )
    assets["outer_truth"] = by_digest(root, "outer_truth", outer_sha, DataRole.TEST)
    assets["g_features"] = by_digest(
        root, "features", expected_hashes["g_features"], DataRole.TUNE
    )
    axis = json.loads((root / AXIS).read_text())
    published = set(read_partition((root / MEMBERSHIP).read_bytes()).fit)
    fit = fold_partition(axis, fold)["fit"]
    n_published = sum(p in published for p in fit)
    n_additional = len(fit) - n_published if cohort == "full" else 0
    if manifest["scope"]["fit"] != n_published + n_additional:
        raise ValueError("Historical bank count differs from frozen cohort")
    config = MeanTeacherConfig(
        fold=fold,
        arm=cast(Literal["mean_published", "mean_full"], arm),
        published_count=n_published,
        additional_count=n_additional,
        control_run=str(rows[0]["run_id"]),
    )
    return cast(dict[str, StageInputDraft], assets), config


def mean_bindings(root: Path, fold: int, arm: Arm) -> dict[str, StageInputDraft]:
    bindings, config = prior_bank(root, fold, arm)
    declaration = stage(
        collapse_cell_pool,
        stage_id=f"mean_cell_pool_{fold}_{arm}",
        config=config,
        inputs={k: bindings[k] for k in ("cell_pool", "manifest")},
        outputs={
            k: output(relative_path=path, data_role=DataRole.TUNE)
            for k, path in (
                ("cell_pool", "cell_pool.pt"),
                ("manifest", "manifest.json"),
            )
        },
        file_access="declared",
        reuse="verified",
    )
    result = execution.run(
        plan(stage=declaration, output="cell_pool", framework="torch", seed=123465),
        root=root,
    )
    checked = api.verify_run(run=result.path)
    if result.status != "succeeded" or checked.status != "ok":
        raise RuntimeError("Mean-only cell pool did not verify")
    bindings.update(
        {k: cast(StageInputDraft, result.outputs[k]) for k in ("cell_pool", "manifest")}
    )
    return bindings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(3), required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument(
        "--source", type=Path, help="Native parent input folder for additional-only arm"
    )
    parser.add_argument("--scores", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    arm = cast(Arm, args.arm)
    if arm == "additional":
        if args.source is None:
            parser.error("additional-only requires --source")
        bindings = prepare(root, args.source.resolve(), args.fold, "additional")
    else:
        bindings = mean_bindings(root, args.fold, arm)
    if not set(PREPARED) <= bindings.keys():
        raise ValueError("Incomplete verified FIT bank")
    for seed in SEEDS if args.seed is None else (args.seed,):
        run_one(
            root,
            bindings,
            args.fold,
            arm,
            seed,
            args.scores,
            study_prefix="teacher_cohort",
        )


if __name__ == "__main__":
    main()
