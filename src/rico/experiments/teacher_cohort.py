"""Matched FIT cohort and cell-bag ablation through native Viper stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal, cast

import torch
from viper import api, execution
from viper.artifact_values import Artifact, ArtifactPointer
from viper.artifacts import artifact, artifact_reference
from viper.authoring import StageInputDraft, plan, stage
from viper.catalog import ArtifactQuery, catalog
from viper.cloud import PublicationTarget
from viper.config import BuildConfig
from viper.outputs import output
from viper.references import RunFile
from viper.roles import DataRole
from viper.stages import StageContext, build
from viper.storage import load_storage_settings, workflow

from rico.domain.mil.fit_folds import SEEDS, fold_partition
from rico.domain.mil.inputs import load_tensor_input, read_manifest
from rico.domain.mil.serialization import (
    file_sha256,
    load_tensor_file,
    save_tensor_file,
)
from rico.domain.mil.tensors import CellPoolPayload
from rico.experiments.fit_retention import PREPARED, prepare, run_one
from rico.experiments.masked_proxy_reliability import (
    AXIS,
    EVIDENCE,
    MEMBERSHIP,
    control_packet,
)
from rico.plans.model_inputs import read_references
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
    bank_witness_run: str | None = None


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
        bank_witness_run=config.bank_witness_run or config.control_run,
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


def full_bank_witness(
    root: Path, fold: int
) -> tuple[dict[str, Any], str, RunFile, dict[str, str]]:
    """Use the original fold bank and a native initial-teacher witness.

    A weighted masked-proxy run is an exact preparation/initialization
    witness when an old control terminal is not independently discoverable.
    It is never used as a control score or as a trained model.
    """
    seed = SEEDS[0]
    control, retention = control_packet(root, fold, seed)
    original = json.loads(
        (
            root / EVIDENCE / f"fold{fold}/fold{fold}_{seed}_control/training.json"
        ).read_text()
    )
    for other in SEEDS[1:]:
        control_packet(root, fold, other)
        record = json.loads(
            (
                root / EVIDENCE / f"fold{fold}/fold{fold}_{other}_control/training.json"
            ).read_text()
        )
        if (
            record["basis_sha256"] != original["basis_sha256"]
            or record["external_preparation"] != original["external_preparation"]
        ):
            raise ValueError("Original full controls used different banks")
    # Fold 1's full terminal is not discoverable in the current catalog.
    # The prior masked-proxy study recorded exact per-seed initialization matches.
    if fold == 1:
        proof = json.loads(
            (
                root
                / f"experiments/masked_proxy_reliability/evidence/fold{fold}_{seed}_weighted_receipt.json"
            ).read_text()
        )
        witness_run = proof["run_id"]
        witness = ArtifactPointer.model_validate(
            proof["native"]["training"]["pointer"]
        ).run
    else:
        witness_run = control["run_id"]
        witness = ArtifactPointer.model_validate(
            retention["refs"]["model"]["pointer"]
        ).run
    if api.verify_run(run=witness, root=root).status != "ok":
        raise ValueError("Native full-bank witness did not verify")
    native = artifact(
        witness, "training_record", stage="train_shared_program", root=root
    )
    record = json.loads(native.read_bytes())
    for key in (
        "seed",
        "architecture",
        "basis_sha256",
        "external_preparation",
        "teacher_initial_sha256",
    ):
        if record[key] != original[key]:
            raise ValueError("Full-bank witness changed " + key)
    for key in ("common_core_sha256", "learned_identity_sha256"):
        if record["initialization"][key] != original["initialization"][key]:
            raise ValueError("Full-bank witness changed predictor initialization")
    teacher = artifact(witness, "model", stage="initialize_cell_teacher", root=root)
    hashes = load_tensor_file(teacher, device="cpu")["input_sha256"]
    return control, witness_run, witness, hashes


def full_bank(
    root: Path, fold: int
) -> tuple[dict[str, StageInputDraft], MeanTeacherConfig]:
    rows = control_rows(root, fold, "full")
    control, witness_run, witness, hashes = full_bank_witness(root, fold)
    # All three original fold preparations have exact remote artifact pointers.
    refs = read_references(root / EVIDENCE / f"fold{fold}/fold_refs.json")
    assets = {name: artifact(refs[name], root=root) for name in PREPARED}
    assets["g_features"] = artifact(
        witness, "features", stage="prepare_learned_g_identity", root=root
    )
    for key in ("response_data", "dependency", "cell_pool", "manifest", "g_features"):
        ptr = assets[key].pointer
        if artifact_reference(ptr.run, ptr.artifact, root=root).sha256 != hashes[key]:
            raise ValueError("Native full-bank witness input differs: " + key)
    manifest = json.loads(assets["manifest"].read_bytes())
    for key, expected in (
        ("tune_truth", manifest["files"]["tune_truth"]["sha256"]),
        ("outer_truth", control["outer_truth_sha256"]),
    ):
        ptr = assets[key].pointer
        if artifact_reference(ptr.run, ptr.artifact, root=root).sha256 != expected:
            raise ValueError("Native full-bank truth differs: " + key)
    axis = json.loads((root / AXIS).read_text())
    published = set(read_partition((root / MEMBERSHIP).read_bytes()).fit)
    fit = fold_partition(axis, fold)["fit"]
    n_published = sum(p in published for p in fit)
    if manifest["scope"]["fit"] != len(fit):
        raise ValueError("Recovered full-bank membership differs")
    config = MeanTeacherConfig(
        fold=fold,
        arm="mean_full",
        published_count=n_published,
        additional_count=len(fit) - n_published,
        control_run=str(rows[0]["run_id"]),
        bank_witness_run=witness_run,
    )
    return cast(dict[str, StageInputDraft], assets), config


def prior_bank(
    root: Path, fold: int, arm: Arm
) -> tuple[dict[str, StageInputDraft], MeanTeacherConfig]:
    """Read the actual input identities from the controls' initial teacher checkpoints."""
    if arm == "mean_full":
        return full_bank(root, fold)
    cohort = "published"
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


def write_mean_references(root: Path, fold: int, arm: Arm, path: Path) -> None:
    """Preflight once on the controller; workers receive immutable pointers, not data."""
    assets, config = prior_bank(root, fold, arm)
    refs = {}
    for key, value in assets.items():
        if not isinstance(value, Artifact):
            raise ValueError("A mean bank must be a verified artifact")
        ref = artifact_reference(value.pointer.run, value.pointer.artifact, root=root)
        refs[key] = {
            "pointer": value.pointer.model_dump(mode="json"),
            "sha256": ref.sha256,
            "bytes": ref.bytes,
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"config": config.model_dump(mode="json"), "refs": refs}, indent=2)
        + "\n"
    )


def read_mean_references(
    root: Path, fold: int, arm: Arm, path: Path
) -> tuple[dict[str, StageInputDraft], MeanTeacherConfig]:
    packet = json.loads(path.read_text())
    config = MeanTeacherConfig.model_validate(packet["config"])
    cohort = "published" if arm == "mean_published" else "full"
    controls = control_rows(root, fold, cohort)
    if (
        config.fold != fold
        or config.arm != arm
        or config.control_run != str(controls[0]["run_id"])
        or set(packet["refs"]) != {*PREPARED, "g_features"}
    ):
        raise ValueError("Mean teacher preflight scope differs")
    bindings: dict[str, StageInputDraft] = {}
    for key, receipt in packet["refs"].items():
        pointer = ArtifactPointer.model_validate(receipt["pointer"])
        value = artifact(pointer, root=root)
        ref = artifact_reference(pointer.run, pointer.artifact, root=root)
        if (ref.sha256, ref.bytes) != (
            receipt["sha256"],
            receipt["bytes"],
        ) or value.data_role != (
            DataRole.TEST if key == "outer_truth" else DataRole.TUNE
        ):
            raise ValueError(f"Mean bank source differs: {key}")
        bindings[key] = value
    return bindings, config


def mean_bindings(
    root: Path, fold: int, arm: Arm, refs: Path | None = None
) -> dict[str, StageInputDraft]:
    bindings, config = (
        prior_bank(root, fold, arm)
        if refs is None
        else read_mean_references(root, fold, arm, refs)
    )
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
    parser.add_argument("--scores", type=Path)
    parser.add_argument(
        "--refs", type=Path, help="Verified controller mean-bank references"
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Export verified mean-bank references without training",
    )
    args = parser.parse_args()
    root = Path.cwd()
    arm = cast(Arm, args.arm)
    target = PublicationTarget(
        repository=load_storage_settings(root).repository,
        destination=dict(owner="pvd232", workspace="rico_rebuild"),
    )
    with workflow(root, targets=(target,)):
        if args.preflight:
            if args.refs is None or arm == "additional":
                parser.error("mean-arm preflight requires --refs")
            write_mean_references(root, args.fold, arm, args.refs)
            print("MEAN_BANK_VERIFIED", args.fold, arm, args.refs, flush=True)
            return
        if args.scores is None:
            parser.error("training requires --scores")
        train_arm(parser, args, root, arm)


def train_arm(
    parser: argparse.ArgumentParser, args: argparse.Namespace, root: Path, arm: Arm
) -> None:
    if arm == "additional":
        if args.source is None:
            parser.error("additional-only requires --source")
        bindings = prepare(root, args.source.resolve(), args.fold, "additional")
    else:
        bindings = mean_bindings(root, args.fold, arm, args.refs)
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
