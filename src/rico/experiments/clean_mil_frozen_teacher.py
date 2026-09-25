"""Clean two-stage MIL: privileged FIT teacher first, frozen student second.

Teacher:
- FIT identity + observed FIT direct-SVD64 response-cell bag;
- trained only on FIT coefficient/gene targets;
- checkpoint selected by FIT leave-one-out donor retrieval correlation.

Student:
- perturbation identity only;
- initialized from the teacher identity trunk (or ablated fresh);
- teacher FIT keys are frozen throughout student training;
- coefficient retrieval + identity distillation losses;
- TUNE selects student checkpoint and inference policy;
- HOLD truth is opened only after the global TUNE ranking is persisted.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rico.eval.metrics import pearson_delta
from rico.experiments.clean_mil_ablation import (
    BATCH_SIZE,
    GRAD_CLIP,
    HIDDEN_DIM,
    INFERENCE_SUPPORTS,
    LR,
    SEED,
    WEIGHT_DECAY,
    _rowcorr_np,
    _rowcorr_torch,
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
from rico.experiments.clean_mil_scorer_memory_sweep import _neighbor_smooth, _ridge_whiten

EXP_ROOT = Path("/home/machina/rico-controlstate-stopping-experiment")
OUTPUT_ROOT = EXP_ROOT / "clean_mil_frozen_teacher"

TEACHER_EPOCHS = 30
TEACHER_EVAL_EVERY = 5
STUDENT_EPOCHS = 30
STUDENT_EVAL_EVERY = 5
TEACHER_TEMPERATURE = 0.10
STUDENT_TRAIN_TEMPERATURE = 0.10
TUNE_TEMPERATURES = (0.14, 0.18, 0.22, 0.26)
TUNE_SUPPORTS = (0, 1024, 1280)
TUNE_IDENTITY_WEIGHTS = (1.0,)


@dataclass(frozen=True)
class TeacherConfig:
    name: str
    latent_dim: int = 128
    coefficient_weight: float = 1.0
    coefficient_corr_weight: float = 0.20
    gene_weight: float = 0.0
    loo_retrieval_weight: float = 0.0


TEACHERS: tuple[TeacherConfig, ...] = (
    # The moving-teacher tranche selected strong explicit LOO retrieval pressure.
    # Keep only the two plausible fixed-teacher variants for the final run.
    TeacherConfig(name="teacher_retr1", loo_retrieval_weight=1.0),
    TeacherConfig(
        name="teacher_gene025_retr1",
        gene_weight=0.25,
        loo_retrieval_weight=1.0,
    ),
)


@dataclass(frozen=True)
class StudentConfig:
    name: str
    init: Literal["teacher", "fresh"] = "teacher"
    distill_weight: float = 0.25
    coefficient_corr_weight: float = 0.20
    gene_corr_weight: float = 0.20
    train_temperature: float = 0.10
    train_identity_weight: float = 1.0
    memory: Literal["raw", "raw_smooth050", "ridge_smooth030"] = "raw_smooth050"


STUDENTS: tuple[StudentConfig, ...] = (
    # Champion: combines the three consistent signals from earlier legal runs:
    # low cosine distillation, 50% memory denoising, and raw-identity residual scoring.
    StudentConfig(name="champ_gene020", gene_corr_weight=0.20),
    # Direct ablation of gene-space alignment.
    StudentConfig(name="champ_gene000", gene_corr_weight=0.0),
    # Warmer training retrieval to test alignment with the 0.22 TUNE scorer optimum.
    StudentConfig(name="champ_warm018", gene_corr_weight=0.20, train_temperature=0.18),
)


class PrivilegedTeacher(nn.Module):
    def __init__(self, identity_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.identity_trunk = nn.Sequential(
            nn.Linear(identity_dim, HIDDEN_DIM),
            nn.SiLU(),
            nn.LayerNorm(HIDDEN_DIM),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.SiLU(),
        )
        self.response_encoder = nn.Sequential(
            nn.Linear(64, HIDDEN_DIM),
            nn.SiLU(),
            nn.LayerNorm(HIDDEN_DIM),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
        )
        # Preserve the historical MIL teacher's key inductive bias: cells in the
        # privileged response bag interact before pooling. Identity conditions
        # every token, but TUNE/HOLD never receive observed response cells.
        self.cell_self_attn = nn.MultiheadAttention(
            HIDDEN_DIM,
            num_heads=4,
            batch_first=True,
        )
        self.cell_attn_norm = nn.LayerNorm(HIDDEN_DIM)
        self.attn_v = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.attn_w = nn.Linear(HIDDEN_DIM, 1, bias=False)
        self.key_head = nn.Linear(HIDDEN_DIM * 2, latent_dim)
        self.coeff_head = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, HIDDEN_DIM),
            nn.SiLU(),
            nn.Linear(HIDDEN_DIM, 210),
        )

    def forward(
        self,
        identity: torch.Tensor,
        bag: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        identity_h = self.identity_trunk(identity)
        cell_h = self.response_encoder(bag)
        conditioned = cell_h + identity_h[:, None, :]
        attended, _ = self.cell_self_attn(
            conditioned,
            conditioned,
            conditioned,
            key_padding_mask=~mask,
            need_weights=False,
        )
        attended = self.cell_attn_norm(conditioned + attended)
        logits = self.attn_w(torch.tanh(self.attn_v(attended))).squeeze(-1)
        logits = logits.masked_fill(~mask, -1.0e9)
        weights = torch.softmax(logits, dim=1)
        response_h = (weights[:, :, None] * attended).sum(dim=1)
        key = F.normalize(
            self.key_head(torch.cat((identity_h, response_h), dim=1)),
            dim=1,
        )
        return key, self.coeff_head(key)


class IdentityStudent(nn.Module):
    def __init__(
        self,
        identity_dim: int,
        latent_dim: int,
        *,
        teacher: PrivilegedTeacher | None,
    ) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(identity_dim, HIDDEN_DIM),
            nn.SiLU(),
            nn.LayerNorm(HIDDEN_DIM),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.SiLU(),
        )
        self.head = nn.Linear(HIDDEN_DIM, latent_dim)
        if teacher is not None:
            with torch.no_grad():
                self.trunk.load_state_dict(
                    copy.deepcopy(teacher.identity_trunk.state_dict())
                )
                # Key head is [identity | privileged response].  Initialize the
                # deployable head from only the identity slice.
                self.head.weight.copy_(
                    teacher.key_head.weight[:, :HIDDEN_DIM]
                )
                self.head.bias.copy_(teacher.key_head.bias)

    def forward(self, identity: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.trunk(identity)), dim=1)


def _dense_retrieve(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    temperature: float,
    support: int = 0,
    self_indices: torch.Tensor | None = None,
    identity_similarity: torch.Tensor | None = None,
    identity_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = query @ keys.T
    if identity_similarity is not None and float(identity_weight) != 0.0:
        logits = logits + float(identity_weight) * identity_similarity
    if self_indices is not None:
        rows = torch.arange(logits.shape[0], device=logits.device)
        logits = logits.clone()
        logits[rows, self_indices] = -1.0e9
    if int(support) > 0 and int(support) < logits.shape[1]:
        top = torch.topk(logits, k=int(support), dim=1)
        local = torch.softmax(top.values / float(temperature), dim=1)
        prediction = torch.sum(local[:, :, None] * values[top.indices], dim=1)
        return prediction, logits
    weights = torch.softmax(logits / float(temperature), dim=1)
    return weights @ values, logits


def _teacher_bank(
    model: PrivilegedTeacher,
    identity: torch.Tensor,
    bags: torch.Tensor,
    masks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    keys, pred = [], []
    with torch.no_grad():
        for start in range(0, identity.shape[0], 256):
            end = min(start + 256, identity.shape[0])
            key, coeff_z = model(
                identity[start:end],
                bags[start:end],
                masks[start:end],
            )
            keys.append(key)
            pred.append(coeff_z)
    return torch.cat(keys), torch.cat(pred)


def _train_teacher(
    data,
    config: TeacherConfig,
    *,
    device: torch.device,
) -> dict[str, Any]:
    _seed(SEED)
    model = PrivilegedTeacher(
        data.identity["fit"].shape[1],
        config.latent_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        fused=True,
    )
    identity = torch.as_tensor(data.identity["fit"], device=device)
    bags = torch.as_tensor(data.bags_fit, device=device)
    masks = torch.as_tensor(data.masks_fit, device=device)
    coeff = torch.as_tensor(data.coeff["fit"], device=device)
    mean = torch.as_tensor(data.coefficient_mean, device=device)
    std = torch.as_tensor(data.coefficient_std, device=device)
    coeff_z = (coeff - mean) / std
    decoder = torch.as_tensor(data.decoder, device=device)
    matched = torch.as_tensor(data.matched_fit, device=device)

    generator = torch.Generator(device=device)
    generator.manual_seed(SEED + 101)
    n = identity.shape[0]
    best_state = None
    best_score = -1.0e9
    best_epoch = 0
    history = []

    for epoch in range(1, TEACHER_EPOCHS + 1):
        # Lagged bank gives the teacher an explicit leave-one-out geometry target.
        bank, _ = _teacher_bank(model, identity, bags, masks)
        bank = bank.detach()

        model.train()
        order = torch.randperm(n, generator=generator, device=device)
        running = 0.0
        batches = 0
        for start in range(0, n, BATCH_SIZE):
            idx = order[start : start + BATCH_SIZE]
            key, pred_z = model(identity[idx], bags[idx], masks[idx])
            pred = pred_z * std + mean

            loss_coeff = F.mse_loss(pred_z, coeff_z[idx])
            loss_corr = 1.0 - _rowcorr_torch(pred, coeff[idx]).mean()
            loss_gene = F.mse_loss(pred @ decoder.T, matched[idx])
            loo_pred, _ = _dense_retrieve(
                key,
                bank,
                coeff,
                temperature=TEACHER_TEMPERATURE,
                self_indices=idx,
            )
            loss_loo = F.mse_loss((loo_pred - mean) / std, coeff_z[idx])
            loss = (
                float(config.coefficient_weight) * loss_coeff
                + float(config.coefficient_corr_weight) * loss_corr
                + float(config.gene_weight) * loss_gene
                + float(config.loo_retrieval_weight) * loss_loo
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            running += float(loss.detach().cpu())
            batches += 1

        if epoch != 1 and epoch % TEACHER_EVAL_EVERY != 0:
            continue
        keys, pred_z = _teacher_bank(model, identity, bags, masks)
        with torch.no_grad():
            loo, _ = _dense_retrieve(
                keys,
                keys,
                coeff,
                temperature=TEACHER_TEMPERATURE,
                self_indices=torch.arange(n, device=device),
            )
            loo_corr = float(_rowcorr_torch(loo, coeff).mean().cpu())
            head_pred = pred_z * std + mean
            head_corr = float(_rowcorr_torch(head_pred, coeff).mean().cpu())
        row = {
            "epoch": epoch,
            "loss": running / max(batches, 1),
            "fit_loo_coeff_rowcorr": loo_corr,
            "fit_head_coeff_rowcorr": head_corr,
        }
        history.append(row)
        print(
            "FROZEN_MIL_TEACHER",
            json.dumps({"teacher": config.name, **row}, sort_keys=True),
            flush=True,
        )
        if loo_corr > best_score:
            best_score = loo_corr
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError(f"teacher {config.name} selected no checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    keys, pred_z = _teacher_bank(model, identity, bags, masks)
    teacher_pred = (pred_z * std + mean).cpu().numpy().astype(np.float32)
    return {
        "config": asdict(config),
        "best_epoch": best_epoch,
        "best_fit_loo_coeff_rowcorr": best_score,
        "history": history,
        "state_dict": best_state,
        "keys": keys.cpu().numpy().astype(np.float32),
        "teacher_pred": teacher_pred,
    }


def _memory_values(
    mode: str,
    raw: np.ndarray,
    keys: np.ndarray,
) -> np.ndarray:
    if mode == "raw":
        return np.asarray(raw, dtype=np.float32)
    if mode == "raw_smooth050":
        return _neighbor_smooth(raw, keys, blend=0.50)
    if mode == "ridge_smooth030":
        return _neighbor_smooth(_ridge_whiten(raw), keys, blend=0.30)
    raise ValueError(mode)


def _tune_student(
    model: IdentityStudent,
    data,
    teacher_keys: torch.Tensor,
    memory: torch.Tensor,
    *,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    id_fit = torch.as_tensor(data.identity["fit"], device=device)
    id_tune = torch.as_tensor(data.identity["tune"], device=device)
    with torch.no_grad():
        query = model(id_tune)
        identity_similarity = F.normalize(id_tune, dim=1) @ F.normalize(id_fit, dim=1).T

    rows = []
    best = None
    for iw in TUNE_IDENTITY_WEIGHTS:
        for temp in TUNE_TEMPERATURES:
            for support in TUNE_SUPPORTS:
                with torch.no_grad():
                    pred, _ = _dense_retrieve(
                        query,
                        teacher_keys,
                        memory,
                        temperature=float(temp),
                        support=int(support),
                        identity_similarity=identity_similarity,
                        identity_weight=float(iw),
                    )
                coeff_np = pred.cpu().numpy().astype(np.float32)
                gene = (
                    coeff_np @ data.decoder.T + data.shift_tune_pred
                ).astype(np.float32)
                row = {
                    "identity_weight": float(iw),
                    "temperature": float(temp),
                    "support": int(support),
                    "tune_coeff_rowcorr": _rowcorr_np(coeff_np, data.coeff["tune"]),
                    "tune_PearsonDelta": float(pearson_delta(gene, data.truth_tune)),
                }
                rows.append(row)
                if best is None or row["tune_PearsonDelta"] > best["tune_PearsonDelta"]:
                    best = dict(row)
    if best is None:
        raise RuntimeError("student TUNE grid produced no candidate")
    return best, rows


def _train_student(
    data,
    teacher_result: dict[str, Any],
    teacher_config: TeacherConfig,
    student_config: StudentConfig,
    *,
    device: torch.device,
) -> dict[str, Any]:
    _seed(SEED + 7)
    frozen_teacher = PrivilegedTeacher(
        data.identity["fit"].shape[1],
        teacher_config.latent_dim,
    ).to(device)
    frozen_teacher.load_state_dict(teacher_result["state_dict"])
    frozen_teacher.eval()
    for parameter in frozen_teacher.parameters():
        parameter.requires_grad_(False)

    student = IdentityStudent(
        data.identity["fit"].shape[1],
        teacher_config.latent_dim,
        teacher=frozen_teacher if student_config.init == "teacher" else None,
    ).to(device)
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        fused=True,
    )

    identity = torch.as_tensor(data.identity["fit"], device=device)
    coeff = torch.as_tensor(data.coeff["fit"], device=device)
    mean = torch.as_tensor(data.coefficient_mean, device=device)
    std = torch.as_tensor(data.coefficient_std, device=device)
    coeff_z = (coeff - mean) / std
    teacher_keys = torch.as_tensor(teacher_result["keys"], device=device)
    memory_np = _memory_values(
        student_config.memory,
        data.coeff["fit"],
        teacher_result["keys"],
    )
    memory = torch.as_tensor(memory_np, device=device)
    id_similarity_fit = F.normalize(identity, dim=1) @ F.normalize(identity, dim=1).T
    decoder_t = torch.as_tensor(data.decoder, device=device).T
    matched_fit_t = torch.as_tensor(data.matched_fit, device=device)

    generator = torch.Generator(device=device)
    generator.manual_seed(SEED + 303)
    n = identity.shape[0]
    best_state = None
    best_tune = None
    best_grid = None
    best_epoch = 0
    history = []

    for epoch in range(1, STUDENT_EPOCHS + 1):
        student.train()
        order = torch.randperm(n, generator=generator, device=device)
        running = 0.0
        batches = 0
        for start in range(0, n, BATCH_SIZE):
            idx = order[start : start + BATCH_SIZE]
            query = student(identity[idx])
            pred, _ = _dense_retrieve(
                query,
                teacher_keys,
                memory,
                temperature=float(student_config.train_temperature),
                self_indices=idx,
                identity_similarity=id_similarity_fit[idx],
                identity_weight=float(student_config.train_identity_weight),
            )
            loss_mse = F.mse_loss((pred - mean) / std, coeff_z[idx])
            loss_corr = 1.0 - _rowcorr_torch(pred, coeff[idx]).mean()
            # FIT-only gene-space correlation aligns the student with the final
            # response geometry without exposing TUNE/HOLD observed response.
            pred_gene = pred @ decoder_t
            target_gene = matched_fit_t[idx]
            loss_gene_corr = 1.0 - _rowcorr_torch(pred_gene, target_gene).mean()
            loss_distill = 1.0 - F.cosine_similarity(
                query,
                teacher_keys[idx],
                dim=1,
            ).mean()
            loss = (
                loss_mse
                + float(student_config.coefficient_corr_weight) * loss_corr
                + float(student_config.gene_corr_weight) * loss_gene_corr
                + float(student_config.distill_weight) * loss_distill
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), GRAD_CLIP)
            optimizer.step()
            running += float(loss.detach().cpu())
            batches += 1

        if epoch != 1 and epoch % STUDENT_EVAL_EVERY != 0:
            continue
        tune_best, tune_grid = _tune_student(
            student,
            data,
            teacher_keys,
            memory,
            device=device,
        )
        row = {
            "epoch": epoch,
            "loss": running / max(batches, 1),
            **tune_best,
        }
        history.append(row)
        print(
            "FROZEN_MIL_STUDENT",
            json.dumps(
                {
                    "teacher": teacher_config.name,
                    "student": student_config.name,
                    **row,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if best_tune is None or tune_best["tune_PearsonDelta"] > best_tune["tune_PearsonDelta"]:
            best_tune = dict(tune_best)
            best_grid = tune_grid
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in student.state_dict().items()
            }

    if best_state is None or best_tune is None:
        raise RuntimeError("student selected no checkpoint")
    return {
        "teacher": teacher_config.name,
        "student": asdict(student_config),
        "best_epoch": best_epoch,
        "best_tune": best_tune,
        "best_grid": best_grid,
        "history": history,
        "state_dict": best_state,
        "memory": memory_np,
    }


def _hold_score(
    data,
    teacher_result: dict[str, Any],
    teacher_config: TeacherConfig,
    student_result: dict[str, Any],
    truth_hold: np.ndarray,
    *,
    device: torch.device,
) -> float:
    config = StudentConfig(**student_result["student"])
    student = IdentityStudent(
        data.identity["fit"].shape[1],
        teacher_config.latent_dim,
        teacher=None,
    ).to(device)
    student.load_state_dict(student_result["state_dict"])
    student.eval()
    teacher_keys = torch.as_tensor(teacher_result["keys"], device=device)
    memory = torch.as_tensor(student_result["memory"], device=device)
    id_fit = torch.as_tensor(data.identity["fit"], device=device)
    id_hold = torch.as_tensor(data.identity["hold"], device=device)
    with torch.no_grad():
        query = student(id_hold)
        identity_similarity = F.normalize(id_hold, dim=1) @ F.normalize(id_fit, dim=1).T
        pred, _ = _dense_retrieve(
            query,
            teacher_keys,
            memory,
            temperature=float(student_result["best_tune"]["temperature"]),
            support=int(student_result["best_tune"]["support"]),
            identity_similarity=identity_similarity,
            identity_weight=float(student_result["best_tune"]["identity_weight"]),
        )
    gene = (
        pred.cpu().numpy().astype(np.float32) @ data.decoder.T
        + data.shift_hold_pred
    ).astype(np.float32)
    return float(pearson_delta(gene, truth_hold))


def execute(
    *,
    stack_root: Path,
    scoring_path: Path,
    teacher_root: Path,
    output_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("frozen-teacher MIL requires CUDA")
    device = torch.device("cuda")
    output_root.mkdir(parents=True, exist_ok=True)
    data = _load_data(
        stack_root=stack_root,
        scoring_path=scoring_path,
        teacher_root=teacher_root,
        max_cells=192,
        device=device,
    )
    _write_json(output_root / "data_contract.json", data.diagnostics)

    teacher_results: dict[str, dict[str, Any]] = {}
    for config in TEACHERS:
        result = _train_teacher(data, config, device=device)
        teacher_results[config.name] = result
        print(
            "FROZEN_MIL_TEACHER_SELECTED",
            json.dumps(
                {
                    "teacher": config.name,
                    "best_epoch": result["best_epoch"],
                    "fit_loo_coeff_rowcorr": result["best_fit_loo_coeff_rowcorr"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        torch.cuda.empty_cache()

    student_results = []
    for teacher_config in TEACHERS:
        for student_config in STUDENTS:
            result = _train_student(
                data,
                teacher_results[teacher_config.name],
                teacher_config,
                student_config,
                device=device,
            )
            student_results.append(result)
            torch.cuda.empty_cache()

    order = sorted(
        range(len(student_results)),
        key=lambda i: student_results[i]["best_tune"]["tune_PearsonDelta"],
        reverse=True,
    )
    ranking = [
        {
            "rank": rank + 1,
            "teacher": student_results[i]["teacher"],
            "student": student_results[i]["student"]["name"],
            "best_epoch": student_results[i]["best_epoch"],
            "best_tune": student_results[i]["best_tune"],
        }
        for rank, i in enumerate(order)
    ]
    _write_json(output_root / "tune_ranking.json", ranking)
    print(
        "FROZEN_MIL_TUNE_FREEZE",
        json.dumps({"top20": ranking[:20]}, sort_keys=True),
        flush=True,
    )

    truth_hold = _open_hold_truth(data)
    hold_rows = []
    for index in order[:20]:
        result = student_results[index]
        teacher_config = next(c for c in TEACHERS if c.name == result["teacher"])
        score = _hold_score(
            data,
            teacher_results[result["teacher"]],
            teacher_config,
            result,
            truth_hold,
            device=device,
        )
        row = {
            "teacher": result["teacher"],
            "student": result["student"],
            "best_epoch": result["best_epoch"],
            "best_tune": result["best_tune"],
            "hold_PearsonDelta": score,
        }
        hold_rows.append(row)
        print("FROZEN_MIL_HOLD", json.dumps(row, sort_keys=True), flush=True)

    selected_index = order[0]
    selected = student_results[selected_index]
    selected_teacher = teacher_results[selected["teacher"]]
    torch.save(
        {
            "schema_version": 1,
            "teacher_config": selected_teacher["config"],
            "teacher_state_dict": selected_teacher["state_dict"],
            "teacher_keys": selected_teacher["keys"],
            "student": selected["student"],
            "student_state_dict": selected["state_dict"],
            "memory": selected["memory"],
            "best_tune": selected["best_tune"],
        },
        output_root / "selected_model.pt",
    )
    summary = {
        "schema_version": 1,
        "experiment": "clean_mil_frozen_teacher",
        "selection": "teacher uses FIT LOO only; student uses TUNE; HOLD opened after ranking freeze",
        "selected": hold_rows[0],
        "tune_ranking": ranking,
        "hold_top20": hold_rows,
        "teachers": {
            name: {
                "config": result["config"],
                "best_epoch": result["best_epoch"],
                "best_fit_loo_coeff_rowcorr": result["best_fit_loo_coeff_rowcorr"],
            }
            for name, result in teacher_results.items()
        },
    }
    _write_json(output_root / "summary.json", summary)
    print("FROZEN_MIL_FINAL", json.dumps(summary, sort_keys=True), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stack-root", type=Path, default=DEFAULT_STACK_ROOT)
    parser.add_argument("--scoring", type=Path, default=DEFAULT_SCORING)
    parser.add_argument("--teacher-root", type=Path, default=DEFAULT_TEACHER_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    execute(
        stack_root=args.stack_root.resolve(),
        scoring_path=args.scoring.resolve(),
        teacher_root=args.teacher_root.resolve(),
        output_root=args.output.resolve(),
    )


if __name__ == "__main__":
    main()
