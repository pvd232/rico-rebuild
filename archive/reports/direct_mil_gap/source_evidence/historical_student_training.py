"""Training loops for the Step02 MIL proto builder.

Context and purpose:
This module contains the attention-MIL teacher fit, the query-row student fit,
and the proto4 student entrypoint. It keeps optimization code separate from
file IO, proto4-specific variant assembly, and the top-level runner.

Top-level functions:
`train_teacher()` fits the cell-bag MIL teacher.
`train_student()` fits the query-to-identity student.
`train_proto4_student()` fits the proto4 query student.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from experiments.v1938_sota_clean_repro.src.shared.determinism import (
    make_reproducible_torch_generator,
    reseed_torch_rng,
)
from experiments.v1938_sota_clean_repro.src.shared.logging import emit
from experiments.v1938_sota_clean_repro.src.shared.metrics import row_corr_torch
from experiments.v1938_sota_clean_repro.src.step02.mil_proto.config import (
    ProtoIdentityResolvedConfig,
)
from experiments.v1938_sota_clean_repro.src.step02.mil_proto.contract import FIT_TUNE_SPLITS
from experiments.v1938_sota_clean_repro.src.step02.mil_proto.inputs import Inputs
from experiments.v1938_sota_clean_repro.src.shared.shapes import RESPONSE_COEFF_DIM
from experiments.v1938_sota_clean_repro.src.step02.mil_proto.monitor import (
    evaluate_proto4_monitor,
    log_proto4_monitor_snapshot,
)
from experiments.v1938_sota_clean_repro.src.step02.mil_proto.models import (
    MILTeacher,
    MILPrototypeStudent,
    QueryStudent,
)
from experiments.v1938_sota_clean_repro.src.step02.mil_proto.objective import (
    build_proto4_logits,
    build_proto4_loss_terms,
    predict_proto4_coefficients,
    ranking_negatives,
    reduce_proto4_loss,
)
from experiments.v1938_sota_clean_repro.src.step02.mil_proto.prepare import Proto4TrainBundle
from experiments.v1938_sota_clean_repro.src.step02.mil_proto.prepare import (
    StudentTrainBundle,
    TeacherTrainBundle,
)
from experiments.v1938_sota_clean_repro.src.step02.mil_proto.spec import (
    Proto4VariantSpec,
    StudentTrainSpec,
    TeacherTrainSpec,
)
from experiments.v1938_sota_clean_repro.src.step02.mil_proto.transforms import (
    Proto4AuxiliaryTargets,
    build_proto4_auxiliary_targets,
)


def _monitor_query_split(split: str) -> str:
    """Map one monitor split name onto the query bundle split key."""
    if split not in FIT_TUNE_SPLITS:
        raise ValueError(f"unsupported monitor split: {split}")
    return split


def _score_coeff_metric(
    *,
    metric: str,
    pred: torch.Tensor,
    coeff: torch.Tensor,
    truth_gene: torch.Tensor,
    decoder: torch.Tensor,
) -> float:
    """Return one coefficient-space or gene-space monitor score."""
    if metric == "coeff_rowcorr":
        return float(row_corr_torch(pred, coeff).mean().detach().cpu())
    if metric == "gene_pearson_delta":
        pred_gene = pred @ decoder.T
        return float(row_corr_torch(pred_gene, truth_gene).mean().detach().cpu())
    raise ValueError(f"unsupported monitor metric: {metric}")


def _metric_log_category(prefix: str, metric: str) -> str:
    """Return one stdout category label for a configured monitor metric."""
    if metric == "coeff_rowcorr":
        return f"{prefix}_coeff_rowcorr"
    if metric == "gene_pearson_delta":
        return f"{prefix}_gene_PearsonDelta"
    return f"{prefix}_{metric}"


def _should_stop_early(*, no_improve_evals: int, patience_evals: int) -> bool:
    """Return whether one training loop should stop after repeated non-improvement."""
    return patience_evals > 0 and no_improve_evals >= patience_evals


def torch_state_dict_sha256(state: dict[str, torch.Tensor] | dict[str, object]) -> str:
    """Return a stable SHA-256 digest for one Torch state dictionary."""
    buffer = io.BytesIO()
    torch.save({str(key): value for key, value in sorted(state.items())}, buffer)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def torch_rng_state_sha256(device: torch.device) -> str:
    """Return a SHA-256 digest for the current CPU and CUDA Torch RNG state."""
    digest = hashlib.sha256()
    digest.update(torch.get_rng_state().detach().cpu().numpy().tobytes())
    if torch.cuda.is_available():
        for state in torch.cuda.get_rng_state_all():
            digest.update(state.detach().cpu().numpy().tobytes())
    digest.update(str(torch.device(device)).encode("utf-8"))
    return digest.hexdigest()


def _summarize_hold_history(
    hold_history: list[dict[str, float]],
    *,
    selected_epoch: int,
    min_delta: float = 1.0e-9,
) -> dict[str, float | bool]:
    """Summarize hold coefficient monitor behavior around one selected checkpoint."""
    if not hold_history:
        return {
            "hold_tracking_enabled": False,
            "hold_best_epoch": 0.0,
            "hold_best_value": float("nan"),
            "hold_selected_epoch_value": float("nan"),
            "hold_last_epoch": 0.0,
            "hold_last_value": float("nan"),
            "hold_improved_after_selected_epoch": False,
            "hold_still_increasing_at_final_eval": False,
        }
    best_row = max(hold_history, key=lambda row: float(row["hold_coeff_rowcorr"]))
    last_row = hold_history[-1]
    selected_rows = [row for row in hold_history if int(row["epoch"]) == int(selected_epoch)]
    selected_value = (
        float(selected_rows[-1]["hold_coeff_rowcorr"])
        if selected_rows
        else float("nan")
    )
    improved_after_selected = (
        bool(selected_rows)
        and int(best_row["epoch"]) > int(selected_epoch)
        and float(best_row["hold_coeff_rowcorr"]) > selected_value + float(min_delta)
    )
    still_increasing = (
        len(hold_history) >= 2
        and float(hold_history[-1]["hold_coeff_rowcorr"]) > float(hold_history[-2]["hold_coeff_rowcorr"]) + float(min_delta)
    )
    return {
        "hold_tracking_enabled": True,
        "hold_best_epoch": float(best_row["epoch"]),
        "hold_best_value": float(best_row["hold_coeff_rowcorr"]),
        "hold_selected_epoch_value": selected_value,
        "hold_last_epoch": float(last_row["epoch"]),
        "hold_last_value": float(last_row["hold_coeff_rowcorr"]),
        "hold_improved_after_selected_epoch": improved_after_selected,
        "hold_still_increasing_at_final_eval": bool(still_increasing),
    }


def _stage_generator(*, seed: int, device: torch.device, offset: int = 0) -> torch.Generator:
    """Return one stage-local torch generator through the shared helper."""
    return make_reproducible_torch_generator(seed=int(seed) + int(offset), device=device)


def _seed_stage_model(*, seed: int, offset: int = 0) -> None:
    """Seed torch before constructing one stage-local model."""
    reseed_torch_rng(seed=int(seed) + int(offset))


def _train_proto4_variant(
    *,
    model: MILPrototypeStudent,
    bundle: Proto4TrainBundle,
    aux: Proto4AuxiliaryTargets,
    spec: Proto4VariantSpec,
    device: torch.device,
    config: ProtoIdentityResolvedConfig,
    optimizer_weight_decay: float,
    seed: int,
    log_file: Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    """Fit one proto4 trainer variant declared by one typed spec."""
    initial_model_state_sha256 = torch_state_dict_sha256(model.state_dict())
    train_entry_rng_state_sha256 = torch_rng_state_sha256(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=spec.student_lr,
        weight_decay=float(optimizer_weight_decay),
        fused=(device.type == "cuda" and bool(config.training.optimizer_fused_on_cuda)),
    )
    n = int(bundle.q_fit.shape[0])
    best = {"score": -1.0e9, "state": None, "optimizer_state": None, "epoch": 0}
    no_improve_evals = 0
    monitor_history: list[dict[str, float]] = []
    hold_history: list[dict[str, float]] = []
    gen = _stage_generator(seed=int(seed), device=device, offset=int(config.training.proto4_batch_seed_offset))
    for epoch in range(1, spec.student_epochs + 1):
        order = torch.randperm(n, generator=gen, device=device)
        model.train()
        for start in range(0, n, spec.batch_size):
            idx = order[start : start + spec.batch_size]
            pooled, proto, pi, rho_logits = model(bundle.q_fit[idx])
            logits = build_proto4_logits(
                proto=proto,
                pi=pi,
                z_fit=bundle.z_fit,
                student_temp=spec.student_temp,
                eye_mask=bundle.eye[idx],
                structure_bias=spec.proto_structure_train_weight * aux.structure_fit[idx]
                if spec.proto_structure_train_weight != 0.0
                else None,
            )
            pred = predict_proto4_coefficients(
                logits=logits,
                base_rows=bundle.base_fit[idx],
                value_fit=bundle.value_fit,
                proto_student_value_mode=spec.proto_student_value_mode,
            )
            losses = build_proto4_loss_terms(
                pooled=pooled,
                proto=proto,
                rho_logits=rho_logits,
                logits=logits,
                pred=pred,
                idx=idx,
                bundle=bundle,
                aux=aux,
                spec=spec,
                generator=gen,
                device=device,
            )
            loss = reduce_proto4_loss(losses, spec)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
            opt.step()
        if epoch == 1 or epoch % spec.eval_every == 0 or epoch == spec.student_epochs:
            model.eval()
            with torch.no_grad():
                snapshot = evaluate_proto4_monitor(
                    model=model,
                    bundle=bundle,
                    aux=aux,
                    spec=spec,
                )
            log_proto4_monitor_snapshot(
                epoch,
                snapshot,
                log_file=log_file,
                checkpoint_selection=spec.checkpoint_selection,
            )
            monitor_history.append(
                {
                    "epoch": float(epoch),
                    "selection_score": float(snapshot.score),
                    "fit_coeff_rowcorr": float(snapshot.fit_score),
                    "tune_coeff_rowcorr": float(snapshot.tune_score) if snapshot.tune_score is not None else float("nan"),
                    "hold_coeff_rowcorr": float(snapshot.hold_score) if snapshot.hold_score is not None else float("nan"),
                }
            )
            if snapshot.hold_score is not None:
                hold_history.append(
                    {
                        "epoch": float(epoch),
                        "hold_coeff_rowcorr": float(snapshot.hold_score),
                    }
                )
            if spec.checkpoint_selection in ("terminal_last_epoch", "external_grid"):
                best = {
                    "score": snapshot.score,
                    "epoch": epoch,
                    "state": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                    "optimizer_state": opt.state_dict(),
                }
                no_improve_evals = 0
            elif snapshot.score > best["score"]:
                best = {
                    "score": snapshot.score,
                    "epoch": epoch,
                    "state": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                    "optimizer_state": opt.state_dict(),
                }
                no_improve_evals = 0
            else:
                no_improve_evals += 1
                if (
                    spec.monitor.patience_evals > 0
                    and no_improve_evals >= spec.monitor.patience_evals
                ):
                    break
    assert best["state"] is not None
    assert best["optimizer_state"] is not None
    selected_model_state_sha256 = torch_state_dict_sha256(best["state"])
    selected_optimizer_state_sha256 = torch_state_dict_sha256(best["optimizer_state"])
    hold_summary = _summarize_hold_history(hold_history, selected_epoch=int(best["epoch"]))
    hold_at_selected = float(hold_summary["hold_selected_epoch_value"])
    emit(
        log_file,
        "HOLD_TRACK experiment=mil_proto_identity variant=attention_mil_identity_proto4 "
        f"selected_epoch={int(best['epoch'])} selected_score={float(best['score']):.12f} "
        f"hold_at_selected={hold_at_selected:.12f} "
        f"hold_best_epoch={int(hold_summary['hold_best_epoch'])} hold_best={float(hold_summary['hold_best_value']):.12f} "
        f"hold_last_epoch={int(hold_summary['hold_last_epoch'])} hold_last={float(hold_summary['hold_last_value']):.12f} "
        f"hold_improved_after_selected={str(bool(hold_summary['hold_improved_after_selected_epoch'])).lower()} "
        f"hold_still_increasing_at_final_eval={str(bool(hold_summary['hold_still_increasing_at_final_eval'])).lower()}",
    )
    model.load_state_dict(best["state"])
    model.eval()
    pooled_out: dict[str, np.ndarray] = {}
    proto_out: dict[str, np.ndarray] = {}
    pi_out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for split in sorted(bundle.student_query):
            q = torch.as_tensor(bundle.student_query[split], dtype=torch.float32, device=device)
            pooled, proto, pi, _rho_logits = model(q)
            pooled_out[split] = pooled.detach().cpu().numpy().astype(np.float32)
            proto_out[split] = proto.detach().cpu().numpy().astype(np.float32)
            pi_out[split] = pi.detach().cpu().numpy().astype(np.float32)
    return pooled_out, proto_out, pi_out, {
        "best_epoch": float(best["epoch"]),
        "best_monitor_value": float(best["score"]),
        "best_monitor_split": spec.monitor.split,
        "best_monitor_metric": spec.monitor.metric,
        "initial_model_state_dict_sha256": initial_model_state_sha256,
        "train_entry_torch_rng_state_sha256": train_entry_rng_state_sha256,
        "selected_model_state_dict_sha256": selected_model_state_sha256,
        "selected_optimizer_state_dict_sha256": selected_optimizer_state_sha256,
        "monitor_history": monitor_history,
        "checkpoint_selection": spec.checkpoint_selection,
        "input_source": spec.student_input_source,
        "proto_response_graph_weight": float(aux.response_graph_weight),
        "proto_response_graph_topk": int(config.training.proto_response_graph_topk),
        "proto_response_graph_temp": float(config.training.proto_response_graph_temp),
        "proto_response_graph_block_weight": float(config.training.proto_response_graph_block_weight),
        "proto_combined_graph_weight": aux.combined_graph_weight,
        "proto_combined_graph_core_weight": float(config.training.proto_combined_graph_core_weight),
        "proto_combined_graph_family_weight": float(config.training.proto_combined_graph_family_weight),
        "proto_combined_graph_response_weight": float(config.training.proto_combined_graph_response_weight),
        "proto_family_graph_weight": aux.family_graph_weight,
        "proto_family_graph_topk": int(config.training.proto_family_graph_topk),
        "proto_family_graph_temp": float(config.training.proto_family_graph_temp),
        "proto_residual_mode_weight": aux.residual_mode_weight,
        "proto_residual_mode_target": aux.residual_mode_target_path,
        "proto_residual_mode_dim": int(aux.residual_mode_dim),
        "proto_student_value_mode": spec.proto_student_value_mode,
        **hold_summary,
    }
def train_teacher(
    inputs: Inputs,
    config: ProtoIdentityResolvedConfig,
    device: torch.device,
    *,
    log_file: Path,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    spec = TeacherTrainSpec.from_config(config)
    bundle = TeacherTrainBundle.from_inputs(inputs, spec, device)
    _seed_stage_model(seed=int(config.runtime.seed), offset=int(spec.model_seed_offset))
    teacher = MILTeacher(
        cell_dim=inputs.bags["fit"].shape[2],
        query_dim=bundle.teacher_query["fit"].shape[1],
        hidden_dim=int(config.runtime.hidden_dim),
        latent_dim=int(config.runtime.latent_dim),
        coeff_dim=RESPONSE_COEFF_DIM,
        bag_context_mode=spec.bag_context,
        context_heads=int(spec.context_heads),
        conditioning_mode=spec.conditioning_mode,
    ).to(device)
    opt = torch.optim.AdamW(
        teacher.parameters(),
        lr=spec.lr,
        weight_decay=spec.optimizer_weight_decay,
        fused=(device.type == "cuda" and spec.optimizer_fused_on_cuda),
    )
    monitor_split = spec.monitor.split
    monitor_metric = spec.monitor.metric
    patience_evals = spec.monitor.patience_evals
    n = int(bundle.query_fit.shape[0])
    best = {"score": -1.0e9, "state": None, "epoch": 0}
    no_improve_evals = 0
    gen = _stage_generator(seed=int(config.runtime.seed), device=device, offset=int(spec.batch_seed_offset))
    for epoch in range(1, spec.epochs + 1):
        order = torch.randperm(n, generator=gen, device=device)
        teacher.train()
        for start in range(0, n, spec.batch_size):
            idx = order[start : start + spec.batch_size]
            prior = (
                float(spec.attention_prior_weight) * bundle.prior_fit[idx]
                if float(spec.attention_prior_weight) != 0.0
                else None
            )
            z, pred = teacher(bundle.bag_fit[idx], bundle.mask_fit[idx], bundle.query_fit[idx], prior)
            del z
            pred_gene = pred @ bundle.decoder.T
            loss_coeff = F.mse_loss(pred, bundle.coeff_fit[idx])
            loss_corr = 1.0 - row_corr_torch(pred, bundle.coeff_fit[idx]).mean()
            truth_gene = bundle.truth_fit[idx]
            loss_gene = F.mse_loss(pred_gene, truth_gene)
            if spec.effect_gene_loss_weight != 0.0 or spec.noneffect_huber_weight != 0.0:
                topk = min(max(1, int(spec.effect_gene_topk)), int(truth_gene.shape[1]))
                effect_idx = torch.topk(torch.abs(truth_gene), k=topk, dim=1).indices
                effect_mask = torch.zeros_like(truth_gene, dtype=torch.bool)
                effect_mask.scatter_(1, effect_idx, True)
            if spec.effect_gene_loss_weight != 0.0:
                loss_effect_gene = F.mse_loss(pred_gene[effect_mask], truth_gene[effect_mask])
            else:
                loss_effect_gene = torch.zeros((), dtype=torch.float32, device=device)
            if spec.noneffect_huber_weight != 0.0:
                non_effect_pred = pred_gene[~effect_mask]
                loss_noneffect = F.smooth_l1_loss(
                    non_effect_pred,
                    torch.zeros_like(non_effect_pred),
                    beta=float(spec.noneffect_huber_delta),
                )
            else:
                loss_noneffect = torch.zeros((), dtype=torch.float32, device=device)
            loss = (
                loss_coeff
                + spec.corr_loss_weight * loss_corr
                + spec.gene_loss_weight * loss_gene
                + spec.effect_gene_loss_weight * loss_effect_gene
                + spec.noneffect_huber_weight * loss_noneffect
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), spec.grad_clip)
            opt.step()
        if epoch == 1 or epoch % int(config.training.eval_every) == 0:
            teacher.eval()
            with torch.no_grad():
                prior_monitor = (
                    float(spec.attention_prior_weight) * bundle.prior_monitor
                    if float(spec.attention_prior_weight) != 0.0
                    else None
                )
                _z_monitor, pred_monitor = teacher(
                    bundle.bag_monitor,
                    bundle.mask_monitor,
                    bundle.query_monitor,
                    prior_monitor,
                )
                score = _score_coeff_metric(
                    metric=monitor_metric,
                    pred=pred_monitor,
                    coeff=bundle.coeff_monitor,
                    truth_gene=bundle.truth_monitor,
                    decoder=bundle.decoder,
                )
            emit(
                log_file,
                "SCORE experiment=mil_proto_identity variant=attention_mil_identity "
                f"split={monitor_split} category={_metric_log_category('teacher', monitor_metric)} "
                f"epoch={epoch} value={score:.12f}",
            )
            if score > best["score"]:
                best = {
                    "score": score,
                    "epoch": epoch,
                    "state": {key: value.detach().cpu().clone() for key, value in teacher.state_dict().items()},
                }
                no_improve_evals = 0
            else:
                no_improve_evals += 1
                if _should_stop_early(no_improve_evals=no_improve_evals, patience_evals=patience_evals):
                    break
    assert best["state"] is not None
    teacher.load_state_dict(best["state"])
    teacher.eval()
    vectors: dict[str, np.ndarray] = {}
    scores: dict[str, float] = {
        "best_epoch": float(best["epoch"]),
        "best_monitor_value": float(best["score"]),
        "best_monitor_split": spec.monitor.split,
        "best_monitor_metric": spec.monitor.metric,
    }
    with torch.no_grad():
        for split in FIT_TUNE_SPLITS:
            bag = torch.as_tensor(inputs.bags[split], dtype=torch.float32, device=device)
            mask = torch.as_tensor(inputs.bag_mask[split], dtype=torch.bool, device=device)
            prior = (
                float(spec.attention_prior_weight)
                * torch.as_tensor(inputs.bag_attention_prior[split], dtype=torch.float32, device=device)
                if float(spec.attention_prior_weight) != 0.0
                else None
            )
            query = torch.as_tensor(bundle.teacher_query[split], dtype=torch.float32, device=device)
            coeff = torch.as_tensor(inputs.coeff[split], dtype=torch.float32, device=device)
            truth = torch.as_tensor(inputs.truth_gene[split], dtype=torch.float32, device=device)
            z, pred = teacher(bag, mask, query, prior)
            vectors[split] = z.detach().cpu().numpy().astype(np.float32)
            scores[f"{split}_teacher_coeff_rowcorr"] = float(row_corr_torch(pred, coeff).mean().detach().cpu())
            scores[f"{split}_teacher_gene_PearsonDelta"] = float(
                row_corr_torch(pred @ bundle.decoder.T, truth).mean().detach().cpu()
            )
    scores["teacher_query_dim"] = float(bundle.teacher_query["fit"].shape[1])
    scores["teacher_query_source"] = spec.query_source
    scores["teacher_conditioning_mode"] = spec.conditioning_mode
    scores["teacher_attention_prior_weight"] = float(spec.attention_prior_weight)
    scores["teacher_effect_gene_loss_weight"] = float(spec.effect_gene_loss_weight)
    scores["teacher_effect_gene_topk"] = float(spec.effect_gene_topk)
    scores["teacher_noneffect_huber_weight"] = float(spec.noneffect_huber_weight)
    scores["teacher_noneffect_huber_delta"] = float(spec.noneffect_huber_delta)
    return vectors, scores


def train_student(
    inputs: Inputs,
    teacher_z: dict[str, np.ndarray],
    config: ProtoIdentityResolvedConfig,
    device: torch.device,
    *,
    log_file: Path,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    spec = StudentTrainSpec.from_config(config)
    bundle = StudentTrainBundle.from_inputs(inputs, teacher_z, spec, device)
    _seed_stage_model(seed=int(config.runtime.seed), offset=int(spec.model_seed_offset))
    student = QueryStudent(
        bundle.student_query["fit"].shape[1],
        int(config.runtime.hidden_dim),
        int(config.runtime.latent_dim),
    ).to(device)
    opt = torch.optim.AdamW(
        student.parameters(),
        lr=spec.student_lr,
        weight_decay=spec.optimizer_weight_decay,
        fused=(device.type == "cuda" and spec.optimizer_fused_on_cuda),
    )
    monitor_split = spec.monitor.split
    monitor_metric = spec.monitor.metric
    patience_evals = spec.monitor.patience_evals
    proto_student_value_mode = spec.proto_student_value_mode
    n = int(bundle.q_fit.shape[0])
    negative_mode = spec.negative_mode
    best = {"score": -1.0e9, "state": None, "epoch": 0}
    no_improve_evals = 0
    gen = _stage_generator(seed=int(config.runtime.seed), device=device, offset=int(spec.batch_seed_offset))
    for epoch in range(1, spec.epochs + 1):
        order = torch.randperm(n, generator=gen, device=device)
        student.train()
        for start in range(0, n, spec.batch_size):
            idx = order[start : start + spec.batch_size]
            z = student(bundle.q_fit[idx])
            logits = z @ bundle.z_fit.T / spec.student_temp
            logits = logits.masked_fill(bundle.eye[idx], -1.0e9)
            weights = torch.softmax(logits, dim=1)
            if proto_student_value_mode != "direct_coeff":
                raise ValueError("proto_student_value_mode must be direct_coeff")
            pred = weights @ bundle.value_fit
            loss_z = F.mse_loss(z, bundle.z_fit[idx])
            loss_coeff = F.mse_loss(pred, bundle.coeff_fit[idx])
            loss_corr = 1.0 - row_corr_torch(pred, bundle.coeff_fit[idx]).mean()
            target_rows = bundle.teacher_target[idx]
            loss_attention = F.kl_div(F.log_softmax(logits, dim=1), target_rows, reduction="batchmean")
            loss_teacher_mix = F.mse_loss(pred, bundle.teacher_coeff_mix[idx])
            if spec.student_ranking_weight > 0.0:
                pos = torch.topk(
                    target_rows,
                    k=min(spec.teacher_distill_topk, target_rows.shape[1]),
                    dim=1,
                ).indices
                pos_logits = torch.gather(logits, 1, pos).mean(dim=1)
                neg = ranking_negatives(
                    mode=negative_mode,
                    idx=idx,
                    pos=pos,
                    coeff_hard_logits=bundle.coeff_hard_logits,
                    n=n,
                    negative_count=spec.negative_count,
                    generator=gen,
                    device=device,
                )
                neg_logits = torch.gather(logits, 1, neg).mean(dim=1)
                loss_rank = torch.clamp(
                    spec.student_ranking_margin - pos_logits + neg_logits,
                    min=0.0,
                ).mean()
            else:
                loss_rank = torch.zeros((), dtype=torch.float32, device=device)
            loss = (
                spec.student_z_weight * loss_z
                + loss_coeff
                + spec.corr_loss_weight * loss_corr
                + spec.student_attention_kl_weight * loss_attention
                + spec.student_teacher_mix_weight * loss_teacher_mix
                + spec.student_ranking_weight * loss_rank
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), spec.grad_clip)
            opt.step()
        if epoch == 1 or epoch % int(config.training.eval_every) == 0:
            student.eval()
            with torch.no_grad():
                z = student(bundle.q_monitor)
                sim = z @ bundle.z_fit.T / spec.student_temp
                if monitor_split == "fit":
                    sim = sim.masked_fill(bundle.eye, -1.0e9)
                pred = torch.softmax(sim, dim=1) @ bundle.value_fit
                score = _score_coeff_metric(
                    metric=monitor_metric,
                    pred=pred,
                    coeff=bundle.coeff_monitor,
                    truth_gene=bundle.truth_monitor,
                    decoder=bundle.decoder,
                )
            emit(
                log_file,
                "SCORE experiment=mil_proto_identity variant=attention_mil_identity "
                f"split={monitor_split} category={_metric_log_category('student_retrieval', monitor_metric)} "
                f"epoch={epoch} value={score:.12f}",
            )
            if score > best["score"]:
                best = {
                    "score": score,
                    "epoch": epoch,
                    "state": {key: value.detach().cpu().clone() for key, value in student.state_dict().items()},
                }
                no_improve_evals = 0
            else:
                no_improve_evals += 1
                if _should_stop_early(no_improve_evals=no_improve_evals, patience_evals=patience_evals):
                    break
    assert best["state"] is not None
    student.load_state_dict(best["state"])
    student.eval()
    out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for split in sorted(bundle.student_query):
            q = torch.as_tensor(bundle.student_query[split], dtype=torch.float32, device=device)
            out[split] = student(q).detach().cpu().numpy().astype(np.float32)
    return out, {
        "best_epoch": float(best["epoch"]),
        "best_monitor_value": float(best["score"]),
        "best_monitor_split": spec.monitor.split,
        "best_monitor_metric": spec.monitor.metric,
        "input_source": spec.input_source,
    }


def train_proto4_student(
    inputs: Inputs,
    teacher_z: dict[str, np.ndarray],
    config: ProtoIdentityResolvedConfig,
    device: torch.device,
    *,
    log_file: Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    spec = Proto4VariantSpec.from_config(config)
    bundle = Proto4TrainBundle.from_inputs(inputs, teacher_z, spec, device)
    aux = build_proto4_auxiliary_targets(
        inputs=inputs,
        config=config,
        q_fit=bundle.q_fit,
        q_tune=bundle.q_tune,
        coeff_fit=bundle.coeff_fit,
        coeff_tune=bundle.coeff_tune,
        device=device,
        eye=bundle.eye,
    )
    _seed_stage_model(seed=int(config.runtime.seed), offset=int(config.training.proto4_model_seed_offset))
    model = MILPrototypeStudent(
        bundle.student_query["fit"].shape[1],
        int(config.runtime.hidden_dim),
        int(config.runtime.latent_dim),
        int(config.runtime.proto_count),
        aux.residual_mode_dim,
    ).to(device)
    return _train_proto4_variant(
        model=model,
        bundle=bundle,
        aux=aux,
        spec=spec,
        device=device,
        config=config,
        optimizer_weight_decay=float(config.training.optimizer_weight_decay),
        seed=int(config.runtime.seed),
        log_file=log_file,
    )
