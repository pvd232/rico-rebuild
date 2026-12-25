"""Native frozen gradient audit and matched FIT-only masked-proxy experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Literal, cast

from viper import api, execution
from viper.artifact_values import Artifact, ArtifactPointer, Readable
from viper.artifacts import artifact, artifact_reference
from viper.authoring import (
    StageInputDraft,
    experiment,
    input,
    plan,
    replicate,
    stage,
    variant,
)
from viper.cloud import PublicationTarget
from viper.metrics import FloatComparator, MetricDependency, measure, metric
from viper.outputs import output
from viper.references import GitFileRef
from viper.roles import DataRole
from viper.storage import ArtifactStore, load_storage_settings, workflow

from rico.commands.compute import GPU, run_study
from rico.domain.mil.fit_folds import OUTER_COUNTS, SEEDS
from rico.experiments.region_alignment import alignment_config, verified_bindings
from rico.plans.mil import declare_training_pipeline
from rico.plans.model_inputs import read_references
from rico.stages.mil.config import MILTrainConfig
from rico.stages.mil.masked_proxy_audit import GradientAuditConfig, gradient_audit
from rico.stages.mil.region_alignment import score_region_fold

EVIDENCE = Path("experiments/graph_diagnostics/prospective/evidence")
AXIS = Path("experiments/graph_diagnostics/fit_fold_axis.json")
MEMBERSHIP = Path("configs/inputs/txpert_partition.json")


def proxy_config(seed: int, weighted: bool) -> MILTrainConfig:
    """One config change; False serializes identically to historical control."""
    base = alignment_config(seed, False)
    return base.model_copy(
        update={
            "loss": base.loss.model_copy(update={"masked_proxy_reliability": weighted})
        }
    )


def control_packet(
    root: Path, fold: int, seed: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    folder = root / EVIDENCE / f"fold{fold}" / f"fold{fold}_{seed}_control"
    for line in (folder / "receipt.sha").read_text().splitlines():
        sha, name = line.split()
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != sha:
            raise ValueError("Historical compact control receipt differs")
    score = json.loads((folder / "score.json").read_text())
    retention = json.loads((folder / "retention.json").read_text())
    if (
        score["original_tune_hold_access"]
        or score["fold"] != fold
        or score["seed"] != seed
        or score["alignment_weight"]
        or score["checkpoint_sha256"] != retention["model_sha256"]
    ):
        raise ValueError("Historical control identity differs")
    return score, retention


def verified_local_input(
    root: Path, name: str, value: Artifact
) -> tuple[Path, dict[str, Any]]:
    """Capture exact verified bytes on the diagnostic worker, not historical closure."""
    pointer = value.pointer
    ref = artifact_reference(pointer.run, pointer.artifact, root=root)
    directory = root / ".viper/repair/masked_proxy_audit"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}-{ref.sha256}"
    if not path.exists():
        temporary = path.with_suffix(".tmp")
        with value.open() as source, temporary.open("wb") as out:
            shutil.copyfileobj(source, out, length=1 << 20)
        temporary.rename(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != ref.sha256 or path.stat().st_size != ref.bytes:
        raise ValueError("Native diagnostic source bytes differ")
    return path, dict(
        pointer=pointer.model_dump(mode="json"), sha256=ref.sha256, bytes=ref.bytes
    )


def run_audit(
    root: Path,
    fold: int,
    seed: int,
    device: Literal["cpu", "cuda"],
    scope: Literal["proxy", "full"],
    output_path: Path,
) -> None:
    _, retention = control_packet(root, fold, seed)
    selected = ArtifactPointer.model_validate(retention["refs"]["model"]["pointer"])
    refs = read_references(root / EVIDENCE / f"fold{fold}/fold_refs.json")
    target = PublicationTarget(
        repository=load_storage_settings(root).repository,
        destination=dict(owner="pvd232", workspace="rico_rebuild"),
    )
    store = ArtifactStore(root, targets=(target,), allow_foreign_local=False)
    with workflow(root, targets=(target,)):
        for p in (selected, refs["manifest"]):
            if isinstance(p.run.stored_at, GitFileRef) or not store.discover_snapshot(
                p.run.stored_at.snapshot
            ):
                raise ValueError("Exact historical native inventory unavailable")
        model = artifact(selected, root=root)
        reference = artifact_reference(selected.run, selected.artifact, root=root)
        if reference.sha256 != retention["model_sha256"]:
            raise ValueError("Selected checkpoint differs")
        features = artifact(
            selected.run, "features", stage="prepare_learned_g_identity", root=root
        )
        bindings = {
            "model": model,
            "features": features,
            "manifest": artifact(refs["manifest"], root=root),
        }
        if scope == "full":
            bindings["response_data"] = artifact(refs["response_data"], root=root)
        verified = {
            name: verified_local_input(root, name, value)
            for name, value in bindings.items()
        }
    source_receipt = (
        root
        / f".viper/repair/masked_proxy_audit/fold{fold}-{seed}-{scope}-sources.json"
    )
    source_receipt.write_text(
        json.dumps({name: ref for name, (_, ref) in verified.items()}, indent=2)
    )
    configuration = GradientAuditConfig(
        fold=cast(Literal[0, 1, 2], fold),
        seed=cast(Literal[123464, 123465, 123466], seed),
        checkpoint_sha256=reference.sha256,
        device=device,
        scope=scope,
    )
    declaration = stage(
        gradient_audit,
        stage_id=f"masked_proxy_gradient_{fold}_{seed}_{scope}",
        config=configuration,
        inputs={
            **{
                name: input(
                    name,
                    path=path.relative_to(root).as_posix(),
                    data_role=DataRole.TUNE,
                )
                for name, (path, _) in verified.items()
            },
            "source_receipt": input(
                "source_receipt",
                path=source_receipt.relative_to(root).as_posix(),
                data_role=DataRole.TUNE,
            ),
            "axis": input("axis", path=AXIS.as_posix(), data_role=DataRole.TRAIN),
            "membership": input(
                "membership", path=MEMBERSHIP.as_posix(), data_role=DataRole.TRAIN
            ),
        },
        outputs={
            "report": output(
                relative_path="gradient_report.json", data_role=DataRole.TUNE
            )
        },
        reuse="never",
        file_access="declared",
    )
    with workflow(root, destination="local"):
        draft = plan(
            stage=declaration,
            output="report",
            framework="torch",
            seed=seed,
            compute=GPU if device == "cuda" else None,
        )
        result = execution.run(draft, root=root)
        verified = api.verify_run(run=result.path)
        if result.status != "succeeded" or verified.status != "ok":
            raise RuntimeError("Frozen gradient diagnostic did not verify")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(result.outputs["report"].read_bytes())
        print(
            "GRADIENT_REPORT",
            verified.run_id,
            hashlib.sha256(output_path.read_bytes()).hexdigest(),
            result.path,
            flush=True,
        )


@metric(metric_id="masked_proxy_outer_fit_pearson_delta")
def outer_score(report: Readable) -> float:
    return float(json.loads(report.read_text())["outer_pearson"])


def historical_match(
    root: Path, fold: int, seed: int, report: dict[str, Any], record: dict[str, Any]
) -> dict[str, Any]:
    """Fail closed on mismatched initialization, input scope or sampled streams."""
    score, _ = control_packet(root, fold, seed)
    old = json.loads(
        (
            root
            / EVIDENCE
            / f"fold{fold}"
            / f"fold{fold}_{seed}_control"
            / "training.json"
        ).read_text()
    )
    checks = {
        "seed": record["seed"] == old["seed"] == seed,
        "architecture": record["architecture"] == old["architecture"],
        "basis": record["basis_sha256"] == old["basis_sha256"],
        "teacher_initial": record["teacher_initial_sha256"]
        == old["teacher_initial_sha256"],
        "predictor_initial": all(
            record["initialization"][k] == old["initialization"][k]
            for k in ("common_core_sha256", "learned_identity_sha256")
        ),
        "scope": record["external_preparation"] == old["external_preparation"],
        "stream": bool(record["history"] and old["history"])
        and all(
            a["stream_sha256"] == b["stream_sha256"]
            for a, b in zip(record["history"], old["history"])
        ),
        "scorer_axis": report["perts"] == score["perts"]
        and report["outer_truth_sha256"] == score["outer_truth_sha256"],
        "selection": record["selection"]["metric"] == old["selection"]["metric"]
        and record["selection"]["split"] == old["selection"]["split"] == "tune",
        "original_outcomes_sealed": not report["original_tune_hold_access"]
        and not record["HOLD_outcome_access"],
    }
    return dict(
        checks=checks,
        matched=all(checks.values()),
        control_run=score["run_id"],
        control_pearson=score["outer_pearson"],
        control_epoch=score["epoch"],
    )


def train(
    root: Path, refs: Path, fold: int, seed: int, weighted: bool, scores: Path
) -> None:
    """Resolve the retained native fold in its verified private publication workspace."""
    target = PublicationTarget(
        repository=load_storage_settings(root).repository,
        destination=dict(owner="pvd232", workspace="rico_rebuild"),
    )
    with workflow(root, targets=(target,)):
        _train(root, refs, fold, seed, weighted, scores)


def _train(
    root: Path, refs: Path, fold: int, seed: int, weighted: bool, scores: Path
) -> None:
    run_fold_training(
        root, dict(verified_bindings(root, refs, fold)), fold, seed, weighted, scores
    )


def local_fold_inputs(root: Path, refs: Path, fold: int) -> dict[str, StageInputDraft]:
    """Enroll only verified fold-specific payloads, never traverse old dependencies."""
    receipt = json.loads(refs.read_text())
    keys = {
        "response_data",
        "dependency",
        "cell_pool",
        "tune_truth",
        "manifest",
        "outer_truth",
        "annotations",
        "string_availability",
    }
    if set(receipt) != keys | {"manifest_data"}:
        raise ValueError("Unexpected native fold receipt members")
    manifest = receipt["manifest_data"]
    scope = manifest["scope"]
    count = OUTER_COUNTS[fold]
    if (
        (
            scope.get("fit_fold"),
            scope.get("fit"),
            scope.get("tune"),
            scope.get("scored_hold"),
            scope.get("context_only"),
        )
        != (fold, 1703 - count - 82, 82, count, 354)
        or scope["original_tune_hold_outcomes_access"] is not False
        or scope["hold_outcomes_in_training_inputs"] is not False
    ):
        raise ValueError("Fold scope differs")
    directory = root / f".viper/repair/masked_proxy_verified/fold{fold}"
    directory.mkdir(parents=True, exist_ok=True)
    base = "gs://vp-7abedf2190d7f262fa7880e6b27ab921/viper/pvd232/rico_rebuild/blobs/"
    bindings: dict[str, StageInputDraft] = {}
    sources = read_references(root / EVIDENCE / f"fold{fold}/fold_refs.json")
    formats = {
        "manifest": ".json",
        "outer_truth": ".npz",
        "tune_truth": ".npz",
        "annotations": ".npz",
        "string_availability": ".json",
    }
    for key in sorted(keys):
        proof = receipt[key]
        pointer = ArtifactPointer.model_validate(proof["pointer"])
        if pointer != sources[key] or proof["role"] != (
            "test"
            if key == "outer_truth"
            else "train"
            if key in ("annotations", "string_availability")
            else "tune"
        ):
            raise ValueError("Verified native pointer or role differs: " + key)
        digest = proof["sha256"]
        if key in manifest["files"] and (digest, proof["bytes"]) != (
            manifest["files"][key]["sha256"],
            manifest["files"][key]["bytes"],
        ):
            raise ValueError("Manifest input identity differs: " + key)
        path = directory / (key + formats.get(key, ".pt"))
        source = root / f".viper/store/objects/{digest[:2]}/{digest}"
        if not path.exists():
            # Reuse exact bytes already fetched by the audit or incoming native verification.
            candidate = root / f".viper/repair/masked_proxy_audit/{key}-{digest}"
            if candidate.is_file():
                source = candidate
            if source.is_file():
                os.link(source, path)
            else:
                subprocess.run(
                    ["gcloud", "storage", "cp", base + digest, str(path)], check=True
                )
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest or path.stat().st_size != proof["bytes"]:
            raise ValueError("Selected fold payload differs: " + key)
        role = DataRole(proof["role"])
        bindings[key] = input(
            key, path=path.relative_to(root).as_posix(), data_role=role
        )
        print("VERIFIED_FOLD_INPUT", fold, key, digest, proof["bytes"], flush=True)
    receipt_path = directory / "native_sources.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    bindings["native_sources"] = input(
        "native_sources",
        path=receipt_path.relative_to(root).as_posix(),
        data_role=DataRole.TUNE,
    )
    return bindings


def train_local(
    root: Path, refs: Path, fold: int, seed: int, weighted: bool, scores: Path
) -> None:
    target = PublicationTarget(
        repository=load_storage_settings(root).repository,
        destination=dict(owner="pvd232", workspace="rico_rebuild"),
    )
    with workflow(root, targets=(target,)):
        run_fold_training(
            root, local_fold_inputs(root, refs, fold), fold, seed, weighted, scores
        )


def run_fold_training(
    root: Path,
    inputs: dict[str, StageInputDraft],
    fold: int,
    seed: int,
    weighted: bool,
    scores: Path,
) -> None:
    outer = inputs.pop("outer_truth")
    config = proxy_config(seed, weighted)
    stages, training, prepared = declare_training_pipeline(inputs, config)
    scoring = stage(
        score_region_fold,
        stage_id="score_masked_proxy_outer_fold",
        inputs={
            **{k: prepared[k] for k in ("response_data", "manifest", "g_features")},
            "outer_truth": outer,
            "model": training.outputs["model"],
            "selection_predictions": training.outputs["selection_predictions"],
        },
        outputs={
            "report": output(relative_path="report.json", data_role=DataRole.TEST)
        },
        computations=(
            measure(
                outer_score,
                dependencies=(
                    MetricDependency(
                        source="artifact", name="report", data_role=DataRole.TEST
                    ),
                ),
                comparator=FloatComparator(mode="exact"),
            ),
        ),
        reuse="never",
        file_access="declared",
    )
    arm = "weighted" if weighted else "control"
    study = experiment(
        experiment_id=f"masked_proxy_fold_{fold}_{seed}_{arm}",
        variants=(
            variant(
                arm, stages=(*stages, scoring), estimator=training.outputs["model"]
            ),
        ),
        replicates=(replicate(seed=seed),),
    )
    result = run_study(root, study, compute=GPU)
    verified = api.verify_run(run=result.path)
    if verified.status != "ok":
        raise RuntimeError("FIT-only score did not verify")
    native_report = result.outputs["report"]
    report = json.loads(native_report.read_bytes())
    report.update(
        run_id=verified.run_id,
        run_path=str(result.path.relative_to(root)),
        masked_proxy_reliability=weighted,
    )
    native_training = artifact(
        result.path, "training_record", stage="train_shared_program", root=root
    )
    record = json.loads(native_training.read_bytes())
    report["historical_match"] = historical_match(root, fold, seed, report, record)
    scores.mkdir(parents=True, exist_ok=True)
    score_path = scores / f"fold{fold}_{seed}_{arm}.json"
    training_path = scores / f"fold{fold}_{seed}_{arm}_training.json"
    score_path.write_text(json.dumps(report, indent=2) + "\n")
    training_path.write_text(json.dumps(record, indent=2) + "\n")
    model = artifact(result.path, "model", stage="train_shared_program", root=root)
    native = {}
    for name, value in (
        ("report", native_report),
        ("training", native_training),
        ("model", model),
    ):
        pointer = value.pointer
        ref = artifact_reference(pointer.run, pointer.artifact, root=root)
        native[name] = dict(
            pointer=pointer.model_dump(mode="json"), sha256=ref.sha256, bytes=ref.bytes
        )
    receipt = dict(
        run_id=verified.run_id,
        verified=True,
        native=native,
        files={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (score_path, training_path)
        },
        resolved_sha256=hashlib.sha256(result.path.read_bytes()).hexdigest(),
    )
    (scores / f"fold{fold}_{seed}_{arm}_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    print(
        "FIT_OUTER",
        fold,
        seed,
        arm,
        report["outer_pearson"],
        "INNER_FIT",
        report["inner_pearson"],
        "ORIGINAL_TUNE_HOLD sealed",
        verified.run_id,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "train", "train-local"))
    parser.add_argument("--fold", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--scope", choices=("proxy", "full"), default="proxy")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refs", type=Path)
    parser.add_argument("--weighted", action="store_true")
    args = parser.parse_args()
    if args.mode == "audit":
        run_audit(
            Path.cwd(), args.fold, args.seed, args.device, args.scope, args.output
        )
    else:
        if args.refs is None:
            parser.error("--refs required for train")
        operation = train_local if args.mode == "train-local" else train
        operation(
            Path.cwd(), args.refs, args.fold, args.seed, args.weighted, args.output
        )
