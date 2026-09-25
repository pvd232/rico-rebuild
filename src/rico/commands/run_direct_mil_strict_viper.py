"""Run strict 176-D Direct MIL directly on immutable pinned inputs.

Viper is used only as a read-only resolver for the already-pinned artifacts.
No Viper experiment/run graph is authored or executed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import yaml
from pydantic import TypeAdapter
from viper._source import RunFetcher
from viper.artifacts import ArtifactPointer, ResolvedSingleFileArtifact
from viper.benchmark import BenchmarkSpec
from viper.execution import resolve_run_reference
from viper.references import resolve_snapshot_file_ref
from viper.runs import ResolvedRun, RunAttempt
from viper.serialization import parse_yaml_bytes
from viper.stages import ResolvedSpec
from viper.storage import LocalArtifactStore

from rico.config import ResponseBlockConfig
from rico.domain.archive.response_blocks import (
    _cluster_graph,
    _fit_varimax,
    _semantic_map,
    _signed_poles,
    _similarity_graph,
)
from rico.domain.direct_mil import (
    COEFFICIENT_CORR_WEIGHT,
    DONOR_SUPPORT,
    DONOR_TEMPERATURE,
    IDENTITY_MSE_WEIGHT,
    INFERENCE_FAMILY_WEIGHT,
    TRAINING_FAMILY_WEIGHT,
    TRAINING_TEMPERATURE,
    infer_direct_mil,
    train_direct_mil_student,
)
from rico.domain.direct_mil_strict import (
    _ridge_predict,
    prepare_strict_direct_mil_arrays,
)
from rico.eval.metrics import pearson_delta


MULTIPLEX_RUN = (
    "viper://pvd232/rico_rebuild@70ad04b37226b62330a3806cbbfd30e66b3448d1f3a4768c66b530f20329597c/"
    "experiments/k562_multiplex_graph_diffusion_and_family64_direct_whiten_scratch_centered/"
    "runs/multiplex_closed_form/01M342B45VQG4ST2Z4B99F5239/resolved.yaml"
)
CTRL19_RUN = (
    "viper://pvd232/rico_rebuild@e3410b0370546f19ab600cbad5fca102955e554eef4fbd2f23b3eee69b118e4a/"
    "experiments/k562_control_state_holdout_unrotated_direct_whiten_scratch_centered/"
    "runs/canonical/01M34Z9Q3G6FXR9N79D0FXC5T8/resolved.yaml"
)
RESPONSE_RUN = (
    "viper://pvd232/rico_rebuild@03f856e58c0dd525ce3cace1e62240315b52a7f768f429e1707f1db7e9a795ec/"
    "experiments/k562_response_target_bundle_dynamic_control_state_direct_whiten_scratch_centered/"
    "runs/canonical/01M3505RBVD06KBSXXWYFAG6SK/resolved.yaml"
)
INTERACTION_RUN = (
    "viper://machina/rico@62bb446e954e55ce0a842a026ff4a22c4ae03f3f3c9499b692556b0ff450a107/"
    "experiments/interaction_family/runs/canonical/01M2VYJ0XRZX3AST61RT9VY7ZX/resolved.yaml"
)
BENCHMARK_SPEC = Path(
    "benchmarks/cluster64_hopfield_fit_only_control_clusters_direct_whiten.spec.yaml"
)
OUTPUT_ROOT = Path("experiments/k562_direct_mil_strict_176d_viper/standalone")
TEACHER_SOURCE_ROOT = Path(
    "/home/machina/rico/experiments/k562_response_reconstruction_from_control_bank/"
    "runs/canonical/01M2VMC3EJJR13BQ5588WJY86C/artifacts"
)
TEACHER_SOURCE_SHA256 = {
    "matched_summary": "3e87913dc82a4c1e4089cb3b6ae3bf30352b996b448bb8f8e8d8116846dcacb3",
    "matched_cells": "649650f335b0fb107293281794c4fb3fcfd4a6e4f0599fe8d63d9fd9ea0a84de",
    "control_state": "628257953c3d2b61948d2e7ccf5603b03da0f48d1536521e5f57dc20d9ca2dca",
}

HISTORICAL_STEP02 = 0.5924883417873266
HISTORICAL_STEP03 = 0.6025499488874759
STEP03_ALPHAS = (100.0, 500.0, 1000.0, 1400.0, 2000.0, 5000.0)
STEP03_SHRINKS = (0.35, 0.50, 0.58, 0.70, 1.00)
SLOPE_RIDGE = 10.0
SLOPE_CLIP = (0.75, 1.35)

_RESOLVED_SPEC = TypeAdapter(ResolvedSpec)


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _successful_attempt(root: Path, reference):
    fetcher = RunFetcher(root, LocalArtifactStore(root), "")
    run = ResolvedRun.model_validate(parse_yaml_bytes(fetcher.read_verified(reference)))
    if run.status != "succeeded" or run.successful_attempt_id is None:
        raise RuntimeError("pinned run is not succeeded")
    for attempt_ref in run.attempts:
        attempt = RunAttempt.model_validate(
            parse_yaml_bytes(fetcher.read_verified(attempt_ref))
        )
        if attempt.attempt_id == run.successful_attempt_id:
            if attempt.status != "succeeded":
                raise RuntimeError("pinned successful attempt is not succeeded")
            return attempt
    raise RuntimeError("pinned successful attempt is missing")


def _resolved_stage(root: Path, reference, stage_id: str):
    fetcher = RunFetcher(root, LocalArtifactStore(root), "")
    attempt = _successful_attempt(root, reference)
    receipt = next(
        (row for row in attempt.resolved_stages if row.stage_id == stage_id),
        None,
    )
    if receipt is None:
        raise RuntimeError(f"pinned run lacks stage {stage_id}")
    resolved_ref = resolve_snapshot_file_ref(receipt.snapshot, receipt.resolved_spec)
    resolved = _RESOLVED_SPEC.validate_python(
        parse_yaml_bytes(fetcher.read_verified(resolved_ref))
    )
    return resolved, receipt.snapshot


def _materialize_external(
    root: Path,
    reference,
    stage_id: str,
    input_name: str,
    destination: Path,
) -> str:
    fetcher = RunFetcher(root, LocalArtifactStore(root), "")
    resolved, snapshot = _resolved_stage(root, reference, stage_id)
    item = resolved.inputs.get(input_name)
    if item is None or item.kind != "external":
        raise RuntimeError(
            f"{stage_id}.{input_name} is not an external pinned snapshot input"
        )
    file_ref = resolve_snapshot_file_ref(snapshot, item.file)
    raw = fetcher.read_verified(file_ref)
    path = root / destination
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    digest = _sha256_bytes(raw)
    if digest != item.file.sha256:
        raise RuntimeError(
            f"materialized {stage_id}.{input_name} hash changed: "
            f"{digest} != {item.file.sha256}"
        )
    return digest


def _materialize_artifact(
    root: Path,
    reference,
    stage_id: str,
    artifact_name: str,
    destination: Path,
) -> str:
    fetcher = RunFetcher(root, LocalArtifactStore(root), "")
    resolved, snapshot = _resolved_stage(root, reference, stage_id)
    artifact = resolved.artifacts.get(artifact_name)
    if artifact is None or not isinstance(artifact, ResolvedSingleFileArtifact):
        raise RuntimeError(f"{stage_id}.{artifact_name} is not one file")
    file_ref = resolve_snapshot_file_ref(snapshot, artifact.file)
    raw = fetcher.read_verified(file_ref)
    path = root / destination
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    digest = _sha256_bytes(raw)
    if digest != artifact.file.sha256:
        raise RuntimeError(
            f"materialized {stage_id}.{artifact_name} hash changed: "
            f"{digest} != {artifact.file.sha256}"
        )
    return digest


def _artifact_sha(root: Path, reference, stage_id: str, artifact_name: str) -> str:
    resolved, _ = _resolved_stage(root, reference, stage_id)
    artifact = resolved.artifacts.get(artifact_name)
    if artifact is None or not isinstance(artifact, ResolvedSingleFileArtifact):
        raise RuntimeError(f"{stage_id}.{artifact_name} is not one file")
    return artifact.file.sha256


def _materialize_pointer(
    root: Path,
    pointer,
    destination: Path,
) -> str:
    fetcher = RunFetcher(root, LocalArtifactStore(root), "")
    raw = fetcher.read_verified(pointer)
    artifact_pointer = ArtifactPointer.model_validate(parse_yaml_bytes(raw))
    return _materialize_artifact(
        root,
        artifact_pointer.run,
        artifact_pointer.artifact.stage_id,
        artifact_pointer.artifact.artifact_name,
        destination,
    )


def _fit_standardize(
    fit: np.ndarray,
    *others: np.ndarray,
) -> tuple[np.ndarray, ...]:
    ref = np.asarray(fit, dtype=np.float32)
    mean = ref.mean(axis=0, keepdims=True)
    scale = ref.std(axis=0, keepdims=True)
    scale = np.where(scale > 1.0e-6, scale, 1.0).astype(np.float32)
    return tuple(
        np.nan_to_num((np.asarray(value, dtype=np.float32) - mean) / scale).astype(
            np.float32
        )
        for value in (fit, *others)
    )


def _build_fit_only_route(
    response_basis: np.ndarray,
    coefficient: dict[str, np.ndarray],
    *,
    device: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    config = ResponseBlockConfig(refit_scope="fit_only")
    rotation = _fit_varimax(
        np.asarray(response_basis, dtype=np.float32),
        config,
        device=device,
    )
    signed_fit = _signed_poles(
        np.asarray(coefficient["fit"], dtype=np.float32),
        rotation,
    )
    graph = _similarity_graph(signed_fit, config)
    labels = _cluster_graph(graph, config)
    semantic = _semantic_map(labels, config.block_count)

    raw: dict[str, np.ndarray] = {}
    for split in ("fit", "tune", "hold"):
        rotated = np.asarray(
            np.asarray(coefficient[split], dtype=np.float32) @ rotation,
            dtype=np.float32,
        )
        signed = np.concatenate(
            (np.maximum(rotated, 0.0), np.maximum(-rotated, 0.0)),
            axis=1,
        ).astype(np.float32)
        occupancy = signed @ np.asarray(semantic, dtype=np.float32)
        raw[split] = (
            occupancy / np.maximum(signed.sum(axis=1, keepdims=True), 1.0e-8)
        ).astype(np.float32)

    fit, tune, hold = _fit_standardize(raw["fit"], raw["tune"], raw["hold"])
    route = {"fit": fit, "tune": tune, "hold": hold}
    return route, {
        "scope": "FIT only",
        "block_count": int(config.block_count),
        "rotation_shape": list(rotation.shape),
        "semantic_shape": list(semantic.shape),
        "minimum_block_size": int(
            np.bincount(labels, minlength=config.block_count).min()
        ),
    }


def _step03_weights(
    x_fit: np.ndarray,
    residual_fit: np.ndarray,
    alpha: float,
    *,
    device: torch.device,
) -> np.ndarray:
    x = torch.as_tensor(x_fit, dtype=torch.float32, device=device)
    y = torch.as_tensor(residual_fit, dtype=torch.float32, device=device)
    gram = x.T @ x
    gram = gram + torch.eye(gram.shape[0], dtype=x.dtype, device=device) * float(
        alpha
    )
    rhs = x.T @ y
    chol, info = torch.linalg.cholesky_ex(gram)
    if int(info.max().item()) != 0:
        raise RuntimeError(
            f"Step03 Cholesky failed for alpha={alpha}: "
            f"info={info.detach().cpu().tolist()}"
        )
    weights = torch.cholesky_solve(rhs, chol)
    return weights.detach().cpu().numpy().astype(np.float32)


def _historical_gene_slopes(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    prediction = np.asarray(pred, dtype=np.float32)
    target = np.asarray(truth, dtype=np.float32)
    numerator = np.sum(prediction * target, axis=0) + SLOPE_RIDGE
    denominator = np.sum(np.square(prediction), axis=0) + SLOPE_RIDGE
    return np.clip(
        numerator / np.maximum(denominator, 1.0e-8),
        SLOPE_CLIP[0],
        SLOPE_CLIP[1],
    ).astype(np.float32)


def execute(root: Path) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("strict Direct MIL requires the self-hosted NVIDIA L4")
    device = torch.device("cuda")
    input_root = root / "inputs/direct_mil_strict"
    output_root = root / OUTPUT_ROOT
    output_root.mkdir(parents=True, exist_ok=True)

    multiplex_ref = resolve_run_reference(root, MULTIPLEX_RUN)
    ctrl19_ref = resolve_run_reference(root, CTRL19_RUN)
    response_ref = resolve_run_reference(root, RESPONSE_RUN)
    interaction_ref = resolve_run_reference(root, INTERACTION_RUN)

    paths = {
        "family_axes": input_root / "family_axes.npz",
        "gene_family": input_root / "pinned_gene_family.npz",
        "protein_domains": input_root / "pinned_protein_domains.npz",
        "subcellular": input_root / "pinned_subcellular.npz",
        "corum": input_root / "pinned_corum.npz",
        "pathway_hallmark": input_root / "pinned_pathway_hallmark.npz",
        "ppi_spectral": input_root / "pinned_ppi_spectral.npz",
        "ppi_union": input_root / "ppi_union.npz",
        "ppr_src": input_root / "grn_ppr_src.npz",
        "ppr_snk": input_root / "grn_ppr_snk.npz",
        "ripple": input_root / "grn_ripple.npz",
        "response_bundle": input_root / "response_target_bundle.npz",
        "ctrl19": input_root / "ctrl19_holdout.npz",
        "scoring_truth": input_root / "global_control_scoring_truth.npz",
    }
    teacher_source_paths = {
        "matched_summary": TEACHER_SOURCE_ROOT
        / "build_matched_control_residuals/matched_control_residuals/responses/matched_control_residuals.npz",
        "matched_cells": TEACHER_SOURCE_ROOT
        / "build_matched_control_residuals/matched_control_residual_cells/responses/matched_control_residual_cells.npy",
        "control_state": TEACHER_SOURCE_ROOT
        / "build_control_state_projection/control_state/control_state/control_state.npz",
    }
    for name, path in teacher_source_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"strict teacher source missing: {path}")
        observed = _sha256_file(path)
        expected = TEACHER_SOURCE_SHA256[name]
        if observed != expected:
            raise RuntimeError(
                f"strict teacher source hash changed for {name}: {observed} != {expected}"
            )

    hashes: dict[str, str] = {}
    hashes.update(
        {f"teacher_{name}": value for name, value in TEACHER_SOURCE_SHA256.items()}
    )
    hashes["family_axes"] = _materialize_artifact(
        root,
        multiplex_ref,
        "build_multiplex_family64",
        "prior",
        paths["family_axes"].relative_to(root),
    )
    for name in (
        "gene_family",
        "protein_domains",
        "subcellular",
        "corum",
        "pathway_hallmark",
        "ppi_spectral",
    ):
        hashes[name] = _materialize_external(
            root,
            multiplex_ref,
            "build_multiplex_family64",
            name,
            paths[name].relative_to(root),
        )
    hashes["ppi_union"] = _materialize_artifact(
        root,
        interaction_ref,
        "build_ppi_union",
        "ppi_union",
        paths["ppi_union"].relative_to(root),
    )
    interaction_ppi_sha = _artifact_sha(
        root,
        interaction_ref,
        "compress_ppi_spectral",
        "ppi_spectral",
    )
    if interaction_ppi_sha != hashes["ppi_spectral"]:
        raise RuntimeError(
            "canonical interaction ppi_spectral differs from the promoted pinned "
            f"snapshot: {interaction_ppi_sha} != {hashes['ppi_spectral']}"
        )
    for name, artifact_name in (
        ("ppr_src", "ppr_src"),
        ("ppr_snk", "ppr_snk"),
        ("ripple", "ripple"),
    ):
        hashes[name] = _materialize_artifact(
            root,
            multiplex_ref,
            "build_multiplex_graph_diffusion",
            artifact_name,
            paths[name].relative_to(root),
        )
    hashes["response_bundle"] = _materialize_artifact(
        root,
        response_ref,
        "build_response_target_bundle",
        "response_target_bundle",
        paths["response_bundle"].relative_to(root),
    )
    hashes["ctrl19"] = _materialize_artifact(
        root,
        ctrl19_ref,
        "predict_ctrl19_holdout",
        "ctrl19_holdout",
        paths["ctrl19"].relative_to(root),
    )

    spec = BenchmarkSpec.model_validate(
        yaml.safe_load((root / BENCHMARK_SPEC).read_text(encoding="utf-8"))
    )
    scoring_truth_pointer = spec.splits.get("scoring_truth")
    if scoring_truth_pointer is None:
        raise ValueError(f"benchmark spec lacks scoring_truth: {BENCHMARK_SPEC}")
    hashes["scoring_truth"] = _materialize_pointer(
        root,
        scoring_truth_pointer,
        paths["scoring_truth"].relative_to(root),
    )

    print("STRICT_DIRECT_MIL phase=prepare")
    prepared = prepare_strict_direct_mil_arrays(
        family_axes_path=paths["family_axes"],
        gene_family_path=paths["gene_family"],
        protein_domains_path=paths["protein_domains"],
        subcellular_path=paths["subcellular"],
        corum_path=paths["corum"],
        pathway_hallmark_path=paths["pathway_hallmark"],
        ppi_spectral_path=paths["ppi_spectral"],
        ppi_union_path=paths["ppi_union"],
        ppr_src_path=paths["ppr_src"],
        ppr_snk_path=paths["ppr_snk"],
        ripple_path=paths["ripple"],
        response_bundle_path=paths["response_bundle"],
        ctrl19_path=paths["ctrl19"],
        teacher_matched_summary_path=teacher_source_paths["matched_summary"],
        teacher_matched_cells_path=teacher_source_paths["matched_cells"],
        teacher_control_state_path=teacher_source_paths["control_state"],
    )
    arrays = prepared.arrays

    preparation_record = {
        "schema_version": 2,
        "execution": "standalone_direct_no_viper_run_graph",
        "contract": "strict_176d_one_student_direct_mil",
        "student_input_shape_fit": list(arrays.student_feature["fit"].shape),
        "teacher_fit_shape": list(arrays.teacher_fit.shape),
        "coefficient_fit_shape": list(arrays.coefficient_fit.shape),
        "memory_shape": list(arrays.coefficient_memory.shape),
        "descriptor": prepared.descriptor_metadata,
        "control_shift": {
            "fit_scope": "FIT only",
            "selection_scope": "TUNE only",
            "refit_after_selection": False,
            "selected_penalty": prepared.selected_shift_penalty,
            "selected_tune_rowcorr": prepared.selected_shift_tune_rowcorr,
        },
        "retrieval": {
            "temperature": DONOR_TEMPERATURE,
            "family_weight": INFERENCE_FAMILY_WEIGHT,
            "fit_donor_count": DONOR_SUPPORT,
        },
        "pinned_family_axes_values_used": False,
        "hold_response_truth_access": False,
        "input_sha256": hashes,
        "source_references": {
            "multiplex": MULTIPLEX_RUN,
            "ctrl19": CTRL19_RUN,
            "response_bundle": RESPONSE_RUN,
            "interaction_family": INTERACTION_RUN,
            "benchmark_spec": str(BENCHMARK_SPEC),
        },
    }
    _write_json(output_root / "preparation.json", preparation_record)

    print("STRICT_DIRECT_MIL phase=train")
    result = train_direct_mil_student(
        arrays,
        training_family_weight=TRAINING_FAMILY_WEIGHT,
        device=device,
        record_score=lambda value, **_: SimpleNamespace(value=float(value)),
    )
    training_record = {
        "schema_version": 2,
        "fit_scope": "FIT only",
        "selection_scope": "TUNE only",
        "refit_after_selection": False,
        "best_epoch": int(result.best_epoch),
        "best_tune_coeff_rowcorr": float(result.best_score),
        "history": result.history,
        "loss": {
            "coefficient_mse_weight": 1.0,
            "coefficient_corr_weight": COEFFICIENT_CORR_WEIGHT,
            "historical_resolved_corr_loss_weight": 0.0,
            "identity_mse_weight": IDENTITY_MSE_WEIGHT,
        },
        "retrieval": {
            "training_family_weight": TRAINING_FAMILY_WEIGHT,
            "training_temperature": TRAINING_TEMPERATURE,
            "inference_family_weight": INFERENCE_FAMILY_WEIGHT,
            "temperature": DONOR_TEMPERATURE,
            "fit_donor_count": DONOR_SUPPORT,
        },
        "hold_response_truth_access": False,
    }
    if hasattr(result, "audit"):
        training_record["determinism_audit"] = result.audit
    _write_json(output_root / "training.json", training_record)

    print("STRICT_DIRECT_MIL phase=infer")
    prediction = infer_direct_mil(result.model, arrays, device=device)
    coefficient = {
        split: np.asarray(prediction[f"coefficient_{split}"], dtype=np.float32)
        for split in ("fit", "tune", "hold")
    }

    with np.load(paths["response_bundle"], allow_pickle=False) as z:
        shift_fit = np.asarray(z["gene_shift_fit"], dtype=np.float32)
        shift_tune_truth = np.asarray(z["gene_shift_tune"], dtype=np.float32)
        response_perts = {
            split: np.asarray(z[f"perts_{split}"]).astype(str)
            for split in ("fit", "tune", "hold")
        }
    tune_shift = _ridge_predict(
        np.asarray(
            np.load(paths["ctrl19"], allow_pickle=False)["ctrl19_fit"],
            dtype=np.float32,
        ),
        shift_fit,
        prepared.predicted_ctrl_tune,
        prepared.selected_shift_penalty,
    )

    matched = {
        split: np.asarray(
            coefficient[split] @ prepared.response_basis.T + prepared.response_mean,
            dtype=np.float32,
        )
        for split in ("fit", "tune", "hold")
    }
    base = {
        "fit": matched["fit"] + shift_fit,
        "tune": matched["tune"] + tune_shift,
        "hold": matched["hold"] + arrays.hold_gene_shift,
    }

    with np.load(paths["scoring_truth"], allow_pickle=False) as z:
        truth_fit = np.asarray(z["global_delta_fit"], dtype=np.float32)
        truth_tune = np.asarray(z["global_delta_tune"], dtype=np.float32)
        truth_perts_fit = np.asarray(z["perts_fit"]).astype(str)
        truth_perts_tune = np.asarray(z["perts_tune"]).astype(str)
    if not np.array_equal(truth_perts_fit, response_perts["fit"]):
        raise ValueError("FIT global truth order differs")
    if not np.array_equal(truth_perts_tune, response_perts["tune"]):
        raise ValueError("TUNE global truth order differs")

    step02_fit = float(pearson_delta(base["fit"], truth_fit))
    step02_tune = float(pearson_delta(base["tune"], truth_tune))

    print("STRICT_DIRECT_MIL phase=step03_fit_only_route")
    route, route_meta = _build_fit_only_route(
        prepared.response_basis,
        coefficient,
        device="cuda",
    )
    coeff_fit, coeff_tune, coeff_hold = _fit_standardize(
        coefficient["fit"], coefficient["tune"], coefficient["hold"]
    )
    with np.load(paths["ctrl19"], allow_pickle=False) as z:
        ctrl_fit_raw = np.asarray(z["ctrl19_fit"], dtype=np.float32)
    ctrl_fit, ctrl_tune, ctrl_hold = _fit_standardize(
        ctrl_fit_raw,
        prepared.predicted_ctrl_tune,
        prepared.predicted_ctrl_hold,
    )
    coeff_z = {"fit": coeff_fit, "tune": coeff_tune, "hold": coeff_hold}
    ctrl_z = {"fit": ctrl_fit, "tune": ctrl_tune, "hold": ctrl_hold}
    feature: dict[str, np.ndarray] = {}
    for split in ("fit", "tune", "hold"):
        feature[split] = np.concatenate(
            (
                coeff_z[split],
                route[split],
                ctrl_z[split],
                np.ones((coeff_z[split].shape[0], 1), dtype=np.float32),
            ),
            axis=1,
        ).astype(np.float32)
    feature_dim = int(feature["fit"].shape[1])
    expected_from_parts = 210 + 16 + int(ctrl_fit.shape[1]) + 1
    if feature_dim != expected_from_parts:
        raise RuntimeError(
            f"Step03 feature width mismatch: {feature_dim} != {expected_from_parts}"
        )

    residual_fit = np.asarray(truth_fit - base["fit"], dtype=np.float32)
    selected: dict[str, Any] | None = None
    selected_weights: np.ndarray | None = None
    selected_slopes: np.ndarray | None = None
    for alpha in STEP03_ALPHAS:
        weights = _step03_weights(
            feature["fit"], residual_fit, alpha, device=device
        )
        fit_delta = feature["fit"] @ weights
        tune_delta = feature["tune"] @ weights
        for shrink in STEP03_SHRINKS:
            cand_fit = np.asarray(
                base["fit"] + float(shrink) * fit_delta, dtype=np.float32
            )
            cand_tune = np.asarray(
                base["tune"] + float(shrink) * tune_delta, dtype=np.float32
            )
            slopes = _historical_gene_slopes(cand_fit, truth_fit)
            fit_eval = cand_fit * slopes[None, :]
            tune_eval = cand_tune * slopes[None, :]
            tune_pd = float(pearson_delta(tune_eval, truth_tune))
            row = {
                "alpha": float(alpha),
                "shrink": float(shrink),
                "gene_slope_ridge": SLOPE_RIDGE,
                "gene_slope_clip": list(SLOPE_CLIP),
                "tune_PearsonDelta": tune_pd,
            }
            if selected is None or tune_pd > float(selected["tune_PearsonDelta"]):
                selected = row
                selected_weights = weights.copy()
                selected_slopes = slopes.copy()

    if selected is None or selected_weights is None or selected_slopes is None:
        raise RuntimeError("Step03 selection produced no candidate")

    shrink = float(selected["shrink"])
    corrected = {
        split: np.asarray(
            base[split] + shrink * (feature[split] @ selected_weights),
            dtype=np.float32,
        )
        * selected_slopes[None, :]
        for split in ("fit", "tune", "hold")
    }
    step03_fit = float(pearson_delta(corrected["fit"], truth_fit))
    step03_tune = float(pearson_delta(corrected["tune"], truth_tune))

    # First HOLD-truth read: all fitting and TUNE selection are frozen above.
    print("STRICT_DIRECT_MIL phase=final_hold_open")
    with np.load(paths["scoring_truth"], allow_pickle=False) as z:
        truth_hold = np.asarray(z["global_delta_hold"], dtype=np.float32)
        truth_perts_hold = np.asarray(z["perts_hold"]).astype(str)
    if not np.array_equal(truth_perts_hold, response_perts["hold"]):
        raise ValueError("HOLD global truth order differs")

    step02_hold = float(pearson_delta(base["hold"], truth_hold))
    step03_hold = float(pearson_delta(corrected["hold"], truth_hold))

    np.savez_compressed(
        output_root / "predictions.npz",
        coefficient_fit=coefficient["fit"],
        coefficient_tune=coefficient["tune"],
        coefficient_hold=coefficient["hold"],
        step02_gene_hold=base["hold"],
        step03_gene_hold=corrected["hold"],
        perts_fit=response_perts["fit"],
        perts_tune=response_perts["tune"],
        perts_hold=response_perts["hold"],
    )
    np.savez_compressed(
        output_root / "step03_parameters.npz",
        ridge_weights=selected_weights,
        gene_slopes=selected_slopes,
        alpha=np.asarray(selected["alpha"], dtype=np.float32),
        shrink=np.asarray(selected["shrink"], dtype=np.float32),
    )

    evaluation = {
        "schema_version": 2,
        "contract": "strict_176d_one_student_direct_mil",
        "execution": "standalone_direct_no_viper_run_graph",
        "fit_scope": "FIT only",
        "selection_scope": "TUNE only",
        "tune_refit": False,
        "hold_selection": False,
        "hold_truth_opened_after_selection": True,
        "step02_fit_PearsonDelta": step02_fit,
        "step02_tune_PearsonDelta": step02_tune,
        "step02_hold_PearsonDelta": step02_hold,
        "step03_fit_PearsonDelta": step03_fit,
        "step03_tune_PearsonDelta": step03_tune,
        "step03_hold_PearsonDelta": step03_hold,
        "hold_PearsonDelta": step03_hold,
        "selected_checkpoint": {
            "epoch": int(result.best_epoch),
            "tune_coeff_rowcorr": float(result.best_score),
        },
        "selected_step03": selected,
        "selected_shift_penalty": prepared.selected_shift_penalty,
        "step03_feature_mode": "direct_coeff_route_ctrl_current",
        "step03_feature_dim": feature_dim,
        "step03_control_dim": int(ctrl_fit.shape[1]),
        "historical_step03_feature_dim": 246,
        "historical_feature_width_match": feature_dim == 246,
        "route": route_meta,
        "student_input_width": int(arrays.student_feature["fit"].shape[1]),
        "fit_donor_count": DONOR_SUPPORT,
        "retrieval_temperature": DONOR_TEMPERATURE,
        "family_weight": INFERENCE_FAMILY_WEIGHT,
        "historical_step02_hold_PearsonDelta": HISTORICAL_STEP02,
        "historical_step03_hold_PearsonDelta": HISTORICAL_STEP03,
        "delta_step02_vs_historical": step02_hold - HISTORICAL_STEP02,
        "delta_step03_vs_historical": step03_hold - HISTORICAL_STEP03,
        "input_sha256": hashes,
        "predictions_sha256": _sha256_file(output_root / "predictions.npz"),
        "step03_parameters_sha256": _sha256_file(
            output_root / "step03_parameters.npz"
        ),
    }
    _write_json(output_root / "evaluation.json", evaluation)
    print("STRICT_DIRECT_MIL_RESULT", json.dumps(evaluation, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    execute(args.root.resolve())


if __name__ == "__main__":
    main()
