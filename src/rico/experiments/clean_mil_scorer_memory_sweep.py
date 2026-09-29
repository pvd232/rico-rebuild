"""Focused MIL scorer/value sweep on the TUNE-selected clean MIL representation.

This preserves the tranche-1 TUNE-selected separate-trunk MIL encoder and asks
whether the missing performance is in retrieval scoring/value construction:
- learned query-key cosine;
- optional residual perturbation-identity cosine prior;
- raw vs ridge-whitened vs privileged-key-neighbor-smoothed donor values;
- optional privileged teacher-head denoising of FIT donor values.

All scorer/value choices are selected on TUNE. HOLD truth is opened only after
the complete TUNE ranking is persisted.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from rico.eval.metrics import pearson_delta
from rico.experiments.clean_mil_ablation import (
    Arm,
    CleanAsymmetricMIL,
    _rowcorr_np,
    _seed,
    _write_json,
)
from rico.experiments.clean_mil_behavior_distill import (
    DEFAULT_SCORING,
    DEFAULT_STACK_ROOT,
    DEFAULT_TEACHER_ROOT,
    _load_data,
    _open_hold_truth,
)

EXP_ROOT = Path("/home/machina/rico-controlstate-stopping-experiment")
MODEL_PATH = EXP_ROOT / "clean_asymmetric_mil_ablation" / "selected_model.pt"
OUTPUT_ROOT = EXP_ROOT / "clean_mil_scorer_memory_sweep"

IDENTITY_WEIGHTS = (0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0)
TEMPERATURES = (0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.18, 0.22)
SUPPORTS = (0, 256, 512, 768, 1024, 1280)
MEMORY_RIDGE = 1.0
NEIGHBOR_COUNT = 4
TOP_SCORERS_FOR_MEMORY = 24


def _ridge_whiten(values: np.ndarray, ridge: float = MEMORY_RIDGE) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    mean = x.mean(axis=0, keepdims=True)
    std = np.maximum(x.std(axis=0, keepdims=True), 1.0e-6)
    z = (x - mean) / std
    covariance = (z.T @ z) / max(z.shape[0] - 1, 1)
    eigval, eigvec = np.linalg.eigh(covariance)
    order = np.argsort(eigval)[::-1]
    eigval = np.maximum(eigval[order], 0.0)
    eigvec = eigvec[:, order]
    shrink = np.sqrt(eigval / (eigval + float(ridge)))
    out = (z @ eigvec * shrink) @ eigvec.T
    return (out * std + mean).astype(np.float32)


def _neighbor_smooth(
    values: np.ndarray,
    keys: np.ndarray,
    *,
    blend: float,
    neighbor_count: int = NEIGHBOR_COUNT,
) -> np.ndarray:
    if float(blend) <= 0.0:
        return np.asarray(values, dtype=np.float32).copy()
    k = np.asarray(keys, dtype=np.float32)
    k = k / np.maximum(np.linalg.norm(k, axis=1, keepdims=True), 1.0e-8)
    similarity = k @ k.T
    np.fill_diagonal(similarity, -1.0e9)
    neighbors = np.argsort(-similarity, axis=1)[:, : int(neighbor_count)]
    selected = np.take_along_axis(similarity, neighbors, axis=1)
    logits = selected - selected.max(axis=1, keepdims=True)
    weights = np.exp(logits).astype(np.float32)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1.0e-8)
    x = np.asarray(values, dtype=np.float32)
    neighbor_mean = (weights[:, :, None] * x[neighbors]).sum(axis=1)
    return ((1.0 - float(blend)) * x + float(blend) * neighbor_mean).astype(np.float32)


def _dense_weights(
    logits: torch.Tensor,
    *,
    temperature: float,
    support: int,
) -> torch.Tensor:
    if int(support) > 0 and int(support) < logits.shape[1]:
        top = torch.topk(logits, k=int(support), dim=1)
        local = torch.softmax(top.values / float(temperature), dim=1)
        dense = torch.zeros_like(logits)
        dense.scatter_(1, top.indices, local)
        return dense
    return torch.softmax(logits / float(temperature), dim=1)


def _key_bank_and_teacher_values(
    model: CleanAsymmetricMIL,
    data,
    *,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    identity_fit = torch.as_tensor(data.identity["fit"], device=device)
    bags_fit = torch.as_tensor(data.bags_fit, device=device)
    masks_fit = torch.as_tensor(data.masks_fit, device=device)
    coeff_mean = torch.as_tensor(data.coefficient_mean, device=device)
    coeff_std = torch.as_tensor(data.coefficient_std, device=device)
    keys = []
    teacher_values = []
    model.eval()
    with torch.no_grad():
        for start in range(0, identity_fit.shape[0], 256):
            end = min(start + 256, identity_fit.shape[0])
            key, coeff_z = model.memory_key(
                identity_fit[start:end],
                bags_fit[start:end],
                masks_fit[start:end],
            )
            keys.append(key)
            teacher_values.append(coeff_z * coeff_std + coeff_mean)
    return (
        torch.cat(keys, dim=0).cpu().numpy().astype(np.float32),
        torch.cat(teacher_values, dim=0).cpu().numpy().astype(np.float32),
    )


def _memory_variants(
    raw: np.ndarray,
    key: np.ndarray,
    teacher: np.ndarray,
) -> dict[str, np.ndarray]:
    ridge = _ridge_whiten(raw)
    variants = {
        "raw": np.asarray(raw, dtype=np.float32),
        "raw_smooth010": _neighbor_smooth(raw, key, blend=0.10),
        "raw_smooth030": _neighbor_smooth(raw, key, blend=0.30),
        "raw_smooth050": _neighbor_smooth(raw, key, blend=0.50),
        "ridge": ridge,
        "ridge_smooth010": _neighbor_smooth(ridge, key, blend=0.10),
        "ridge_smooth030": _neighbor_smooth(ridge, key, blend=0.30),
        "ridge_smooth050": _neighbor_smooth(ridge, key, blend=0.50),
        "teacher_blend025": (0.75 * raw + 0.25 * teacher).astype(np.float32),
        "teacher_blend050": (0.50 * raw + 0.50 * teacher).astype(np.float32),
        "teacher_blend075": (0.25 * raw + 0.75 * teacher).astype(np.float32),
        "teacher_only": np.asarray(teacher, dtype=np.float32),
    }
    return variants


def execute(
    *,
    model_path: Path,
    stack_root: Path,
    scoring_path: Path,
    teacher_root: Path,
    output_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("MIL scorer sweep requires CUDA")
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    device = torch.device("cuda")
    _seed(123460)
    output_root.mkdir(parents=True, exist_ok=True)

    # This loader reads TUNE truth but not HOLD truth.
    data = _load_data(
        stack_root=stack_root,
        scoring_path=scoring_path,
        teacher_root=teacher_root,
        max_cells=192,
        device=device,
    )
    payload = torch.load(model_path, map_location="cpu", weights_only=False)
    arm = Arm(**payload["arm"])
    model = CleanAsymmetricMIL(data.identity["fit"].shape[1], arm).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()

    key_np, teacher_values_np = _key_bank_and_teacher_values(model, data, device=device)
    memories = _memory_variants(data.coeff["fit"], key_np, teacher_values_np)
    key = torch.as_tensor(key_np, device=device)
    q_tune = model.identity_query(torch.as_tensor(data.identity["tune"], device=device))
    learned_similarity = q_tune @ key.T

    id_fit = torch.as_tensor(data.identity["fit"], device=device)
    id_tune = torch.as_tensor(data.identity["tune"], device=device)
    id_similarity = F.normalize(id_tune, dim=1) @ F.normalize(id_fit, dim=1).T

    # Phase 1: scorer search on raw values only.
    scorer_rows = []
    raw_memory = torch.as_tensor(memories["raw"], device=device)
    with torch.no_grad():
        for identity_weight in IDENTITY_WEIGHTS:
            combined = learned_similarity + float(identity_weight) * id_similarity
            for temperature in TEMPERATURES:
                for support in SUPPORTS:
                    weights = _dense_weights(
                        combined,
                        temperature=float(temperature),
                        support=int(support),
                    )
                    coeff = weights @ raw_memory
                    coeff_np = coeff.cpu().numpy().astype(np.float32)
                    gene = (
                        coeff_np @ data.decoder.T + data.shift_tune_pred
                    ).astype(np.float32)
                    scorer_rows.append(
                        {
                            "identity_weight": float(identity_weight),
                            "temperature": float(temperature),
                            "support": int(support),
                            "memory": "raw",
                            "tune_coeff_rowcorr": _rowcorr_np(
                                coeff_np, data.coeff["tune"]
                            ),
                            "tune_PearsonDelta": float(
                                pearson_delta(gene, data.truth_tune)
                            ),
                        }
                    )
    scorer_rows.sort(key=lambda x: x["tune_PearsonDelta"], reverse=True)
    top_scorers = scorer_rows[:TOP_SCORERS_FOR_MEMORY]

    # Phase 2: memory construction sweep only on the strongest scorer settings.
    all_rows = list(scorer_rows)
    with torch.no_grad():
        for scorer in top_scorers:
            combined = (
                learned_similarity
                + float(scorer["identity_weight"]) * id_similarity
            )
            weights = _dense_weights(
                combined,
                temperature=float(scorer["temperature"]),
                support=int(scorer["support"]),
            )
            for memory_name, memory_np in memories.items():
                if memory_name == "raw":
                    continue
                coeff = weights @ torch.as_tensor(memory_np, device=device)
                coeff_np = coeff.cpu().numpy().astype(np.float32)
                gene = (
                    coeff_np @ data.decoder.T + data.shift_tune_pred
                ).astype(np.float32)
                all_rows.append(
                    {
                        "identity_weight": float(scorer["identity_weight"]),
                        "temperature": float(scorer["temperature"]),
                        "support": int(scorer["support"]),
                        "memory": memory_name,
                        "tune_coeff_rowcorr": _rowcorr_np(
                            coeff_np, data.coeff["tune"]
                        ),
                        "tune_PearsonDelta": float(
                            pearson_delta(gene, data.truth_tune)
                        ),
                    }
                )
    all_rows.sort(key=lambda x: x["tune_PearsonDelta"], reverse=True)
    ranking = [
        {"rank": index + 1, **row}
        for index, row in enumerate(all_rows)
    ]
    _write_json(output_root / "tune_ranking.json", ranking)
    print(
        "MIL_SCORER_TUNE_FREEZE",
        json.dumps({"top20": ranking[:20]}, sort_keys=True),
        flush=True,
    )

    # HOLD truth first read after full TUNE ranking is persisted.
    truth_hold = _open_hold_truth(data)
    q_hold = model.identity_query(torch.as_tensor(data.identity["hold"], device=device))
    learned_hold = q_hold @ key.T
    id_hold = torch.as_tensor(data.identity["hold"], device=device)
    id_hold_similarity = F.normalize(id_hold, dim=1) @ F.normalize(id_fit, dim=1).T

    # Evaluate the TUNE-frozen top 20 on HOLD for diagnosis; rank remains TUNE rank.
    hold_rows = []
    with torch.no_grad():
        for frozen in ranking[:20]:
            combined = (
                learned_hold
                + float(frozen["identity_weight"]) * id_hold_similarity
            )
            weights = _dense_weights(
                combined,
                temperature=float(frozen["temperature"]),
                support=int(frozen["support"]),
            )
            memory = torch.as_tensor(memories[str(frozen["memory"])], device=device)
            coeff = weights @ memory
            gene = (
                coeff.cpu().numpy().astype(np.float32) @ data.decoder.T
                + data.shift_hold_pred
            ).astype(np.float32)
            hold_rows.append(
                {
                    **frozen,
                    "hold_PearsonDelta": float(pearson_delta(gene, truth_hold)),
                }
            )
            print(
                "MIL_SCORER_HOLD",
                json.dumps(hold_rows[-1], sort_keys=True),
                flush=True,
            )

    selected = hold_rows[0]
    summary = {
        "schema_version": 1,
        "experiment": "clean_mil_scorer_memory_sweep",
        "source_model": str(model_path),
        "source_arm": asdict(arm),
        "selection": "TUNE only; HOLD opened after complete persisted ranking",
        "selected": selected,
        "hold_top20": hold_rows,
        "tune_top50": ranking[:50],
        "memory_variants": list(memories),
        "identity_weight_grid": list(IDENTITY_WEIGHTS),
        "temperature_grid": list(TEMPERATURES),
        "support_grid": list(SUPPORTS),
    }
    _write_json(output_root / "summary.json", summary)
    print("MIL_SCORER_FINAL", json.dumps(summary, sort_keys=True), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--stack-root", type=Path, default=DEFAULT_STACK_ROOT)
    parser.add_argument("--scoring", type=Path, default=DEFAULT_SCORING)
    parser.add_argument("--teacher-root", type=Path, default=DEFAULT_TEACHER_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    execute(
        model_path=args.model.resolve(),
        stack_root=args.stack_root.resolve(),
        scoring_path=args.scoring.resolve(),
        teacher_root=args.teacher_root.resolve(),
        output_root=args.output.resolve(),
    )


if __name__ == "__main__":
    main()
