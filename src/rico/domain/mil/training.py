"""Resident alternating teacher/predictor training, independent of orchestration."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import cast

import torch

from rico.loss.mil.objective import ObjectiveInputs, compute_objective
from rico.loss.mil.teacher import teacher_terms
from rico.metrics.pearson import selection_pearson
from rico.metrics.training import LogScalar

from .config import ModelConfig
from .inference import TEMPERATURE_MULTIPLIER, predict_split, prepare, program_predict
from .inputs import PreparedResponseData, ResponseEnvironment
from .model import construct_model
from .optimization import constrain, optimizers
from .retrieval import PriorWeightedDonorRetrieval
from .serialization import seed_all, state_sha256, tensor_sha256, tensor_tree
from .stopping import learning_rate_multiplier, stop_reason
from .teacher import CellResponseTeacher, ResidentCellPool, cell_bank
from .tensors import (
    DependencyState,
    GraphDescriptor,
    PredictorEpoch,
    TeacherCheckpoint,
    TeacherEpoch,
    TrainingSnapshot,
)


@dataclass(frozen=True)
class TrainingRecipe:
    seed: int = 123464
    predictor_passes: int = 32
    teacher_initial_epochs: int = 25
    program_rank: int = 32
    propagation_depth: int = 0
    architecture: ModelConfig = field(default_factory=ModelConfig)
    minimum_passes: int = 0
    plateau_patience: int = 3
    negative_margin: float = 0.003
    reference_curve: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        """Validate budgets and the supported architecture before allocating a model."""
        if (
            self.plateau_patience <= 0
            or self.minimum_passes < 0
            or self.negative_margin < 0
        ):
            raise ValueError("Invalid MIL stopping policy")
        if (
            self.predictor_passes <= 0
            or self.predictor_passes < self.minimum_passes
            or self.teacher_initial_epochs != 25
            or self.program_rank != 32
        ):
            raise ValueError(
                "Expected 25 teacher epochs, rank 32, and passes covering the minimum budget"
            )
        self.architecture.validate(self.program_rank)
        if self.propagation_depth != 0:
            raise ValueError("The MIL predictor uses direct process activities")


def train_teacher(
    data: PreparedResponseData,
    state: DependencyState,
    pool: ResidentCellPool,
    model: CellResponseTeacher,
    optimizer: torch.optim.Optimizer,
    start: int,
    epochs: int,
    seed: int,
    progress: Callable[[Mapping[str, object]], None] | None = None,
) -> list[TeacherEpoch]:
    fit = data.fit_view(state)
    n = len(fit["memory"])
    history: list[TeacherEpoch] = []
    for epoch in range(start + 1, start + epochs + 1):
        torch.manual_seed(seed + 501771 + epoch)
        torch.cuda.manual_seed(seed + 501771 + epoch)
        model.eval()
        bank, _ = cell_bank(model, fit, pool, "all")
        model.train()
        sums = {}
        order = (
            torch.randperm(
                n,
                device="cuda",
                generator=torch.Generator(device="cuda").manual_seed(seed + 91 + epoch),
            )
            .cpu()
            .numpy()
        )
        for at in range(0, n, 128):
            batch = order[at : at + 128]
            optimizer.zero_grad(set_to_none=True)
            for ids in pool.chunks(batch, "farthest192", epoch):
                bag, mask = pool.view(ids, "farthest192", epoch)
                rows = torch.as_tensor(ids, device="cuda")
                key, coefficients = model(fit["identity"][rows], bag, mask)
                parts = teacher_terms(
                    key,
                    coefficients,
                    fit,
                    bank,
                    rows,
                    state["anchors"],
                    epoch,
                )
                (
                    cast(torch.Tensor, sum(parts.values())) * (len(ids) / len(batch))
                ).backward()
                for name, value in parts.items():
                    sums[name] = sums.get(name, 0.0) + len(ids) * float(value.detach())
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0, error_if_nonfinite=True
            )
            optimizer.step()
        history.append(
            TeacherEpoch(
                epoch=epoch, losses={name: value / n for name, value in sums.items()}
            )
        )
        if progress is not None:
            progress(history[-1])
    model.eval()
    state["keys"], _ = cell_bank(model, data.fit_view(state), pool, "all")
    return history


def objective_inputs(
    data: PreparedResponseData,
    model: PriorWeightedDonorRetrieval,
    env: ResponseEnvironment,
    rows: torch.Tensor,
    prepared: GraphDescriptor,
    hidden: torch.Tensor,
) -> ObjectiveInputs:
    """Run model forwards once; loss definitions belong to compute_objective."""
    features, fit = env.context["student_features"]["fit"], env.fit
    identity = features[rows]
    if model.training:
        noise_std = env.context.get("student_family_noise_std")
        width = model.layout.family
        if noise_std is None:
            noise_std = features[:, :width].std(0, unbiased=False)
        noise = torch.randn_like(identity[:, :width]) * noise_std * 0.6
        identity = torch.cat((identity[:, :width] + noise, identity[:, width:]), 1)
    query = model.query(identity, prepared)
    pred, weights = model.retrieve(
        query, identity, features, env.keys, fit["memory"], rows, hidden
    )
    torch.ops.aten._assert_async.msg(
        weights.detach().masked_fill(~hidden[None], 0).abs().amax() == 0,
        "Withheld donors received retrieval weight",
    )
    full = model.query(features, env.context["graph"]["fit"])
    weights = weights.pow(1.0 / TEMPERATURE_MULTIPLIER)
    weights = weights / weights.sum(1, keepdim=True)
    prediction = (
        program_predict(model, weights @ fit["memory"], rows) + env.shifts["fit"][rows]
    )
    return ObjectiveInputs(
        coefficients=pred,
        response_basis=fit["decoder"],
        matched_response=fit["matched"][rows],
        gene_prediction=prediction,
        gene_target=fit["global_truth"][rows],
        reliability=fit["reliability"][rows],
        gene_mse_scale=data.gene_mse_scale,
        query=query,
        teacher_keys=env.keys[rows],
        retrieval_matrix=model.matrix,
        full_queries=full,
        reconstruction_target=data.normalized_responses,
    )


def predictor_pass(
    data: PreparedResponseData,
    model: PriorWeightedDonorRetrieval,
    optimizer: torch.optim.Optimizer,
    gain_optimizer: torch.optim.Optimizer,
    env: ResponseEnvironment,
    epoch: int,
    seed: int,
    log_loss: LogScalar | None = None,
    lr_multiplier: float = 1.0,
) -> PredictorEpoch:
    model.train()
    n = len(env.keys)
    for group in optimizer.param_groups:
        group["lr"] = 0.001 * group.get("multiplier", 1.0) * lr_multiplier
    gain_optimizer.param_groups[0]["lr"] = 0.05 * lr_multiplier
    order = torch.randperm(
        n,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(seed + 29 + epoch),
    )
    hiding = torch.Generator(device="cuda").manual_seed(seed + 7441 + epoch)
    torch.cuda.manual_seed(343434 + epoch)
    gain = model.shared_decoder.activity_gain
    gain_sum = torch.zeros_like(gain)
    losses: dict[str, float] = {}
    stream = hashlib.sha256()
    for batch_number, rows in enumerate(order.split(128), start=1):
        hidden = env.episodes.hide(rows, hiding)
        optimizer.zero_grad(set_to_none=True)
        gain_optimizer.zero_grad(set_to_none=True)
        with model.core.reuse_evidence():
            prepared = prepare(env.episodes, env.episodes.roots["fit"][rows], hidden)
            batch = objective_inputs(data, model, env, rows, prepared, hidden)
            result = compute_objective(batch)
        if log_loss is not None:
            step = (epoch - 1) * ((n + 127) // 128) + batch_number
            log_loss(result.total.detach(), epoch=epoch, step=step)
        total, parts = result.total, result.terms
        total.backward()
        if gain.grad is not None:
            gain_sum.add_(gain.grad.detach(), alpha=len(rows))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        constrain(model)
        for name, value in parts.items():
            losses[name] = losses.get(name, 0.0) + len(rows) * float(value.detach())
        stream.update(rows.cpu().numpy().tobytes())
        stream.update(hidden.cpu().numpy().tobytes())
    gain.grad = gain_sum / n
    torch.nn.utils.clip_grad_norm_([gain], 5.0, error_if_nonfinite=True)
    gain_optimizer.step()
    constrain(model)
    return PredictorEpoch(
        losses={name: value / n for name, value in losses.items()},
        stream_sha256=stream.hexdigest(),
        learning_rate_multiplier=lr_multiplier,
    )


def initialize_teacher(
    data: PreparedResponseData,
    state: DependencyState,
    pool: ResidentCellPool,
    recipe: TrainingRecipe,
    progress: Callable[[Mapping[str, object]], None] | None = None,
) -> TeacherCheckpoint:
    """Fit the initial teacher and preserve every state needed by alternating training."""
    if recipe.teacher_initial_epochs != 25:
        raise ValueError("Initial teacher training requires 25 epochs")
    seed_all(recipe.seed)
    teacher = CellResponseTeacher.from_inputs(data, state, pool, recipe.seed)
    teacher_optimizer = torch.optim.AdamW(
        teacher.parameters(), lr=0.001, weight_decay=0.0001, fused=True
    )
    initial_teacher = state_sha256(teacher.state_dict().items())
    teacher_history = train_teacher(
        data,
        state,
        pool,
        teacher,
        teacher_optimizer,
        0,
        25,
        recipe.seed,
        progress=progress,
    )
    return TeacherCheckpoint(
        teacher=teacher.state_dict(),
        optimizer=teacher_optimizer.state_dict(),
        keys=state.pop("keys"),
        pool_seen=pool.seen.copy(),
        history=teacher_history,
        initial_sha256=initial_teacher,
        seed=recipe.seed,
        epochs=25,
    )


def restore_teacher(
    data: PreparedResponseData,
    state: DependencyState,
    pool: ResidentCellPool,
    recipe: TrainingRecipe,
    checkpoint: TeacherCheckpoint,
) -> tuple[CellResponseTeacher, torch.optim.AdamW]:
    """Restore a completed initialization before constructing the coupled predictor."""
    if checkpoint["seed"] != recipe.seed or checkpoint["epochs"] != 25:
        raise ValueError("Teacher initialization configuration differs")
    teacher = CellResponseTeacher.from_inputs(data, state, pool, recipe.seed)
    teacher.load_state_dict(checkpoint["teacher"], strict=True)
    teacher.eval()
    optimizer = torch.optim.AdamW(
        teacher.parameters(), lr=0.001, weight_decay=0.0001, fused=True
    )
    optimizer.load_state_dict(checkpoint["optimizer"])
    if checkpoint["keys"].shape != state["anchors"].shape:
        raise ValueError("Teacher checkpoint keys differ from the FIT anchor axes")
    state["keys"] = checkpoint["keys"]
    seen = checkpoint["pool_seen"]
    pool.seen = (
        seen.cpu().numpy().copy() if isinstance(seen, torch.Tensor) else seen.copy()
    )
    return teacher, optimizer


def train(
    data: PreparedResponseData,
    state: DependencyState,
    pool: ResidentCellPool,
    recipe: TrainingRecipe,
    *,
    accept: Callable[[dict[str, object], torch.Tensor, torch.Tensor], None],
    progress: Callable[[Mapping[str, object]], None] | None = None,
    log_loss: LogScalar | None = None,
    teacher_progress: Callable[[Mapping[str, object]], None] | None = None,
    teacher_checkpoint: TeacherCheckpoint | None = None,
) -> tuple[dict[str, object], TrainingSnapshot]:
    """Fit the predictor on FIT and choose the epoch with the best TUNE score.

    On a strict improvement, pass the checkpoint, its predictions and the
    measured TUNE responses to the callback together. Save them before
    the next update changes the model weights in place.
    """
    if "keys" in state or data.tune_truth is None:
        raise ValueError(
            "Training requires untrained response dependencies and TUNE targets"
        )
    origin = tensor_sha256(state["basis"])
    if teacher_checkpoint is None:
        seed_all(recipe.seed)
        teacher = CellResponseTeacher.from_inputs(data, state, pool, recipe.seed)
        teacher_optimizer = torch.optim.AdamW(
            teacher.parameters(), lr=0.001, weight_decay=0.0001, fused=True
        )
        initial_teacher = state_sha256(teacher.state_dict().items())
        teacher_history = train_teacher(
            data,
            state,
            pool,
            teacher,
            teacher_optimizer,
            0,
            25,
            recipe.seed,
            progress=teacher_progress,
        )
    else:
        teacher, teacher_optimizer = restore_teacher(
            data, state, pool, recipe, teacher_checkpoint
        )
        initial_teacher = teacher_checkpoint["initial_sha256"]
        teacher_history = list(teacher_checkpoint["history"])
    env = data.environment(state)
    model, initialization = construct_model(
        data,
        env,
        recipe.seed,
        recipe.program_rank,
        recipe.propagation_depth,
        recipe.architecture,
    )
    optimizer, gain_optimizer = optimizers(model)
    best, selected_epoch = -float("inf"), None
    history: list[PredictorEpoch] = []
    termination = None
    epoch = 0
    for epoch in range(1, recipe.predictor_passes + 1):
        tick = time.monotonic()
        row = predictor_pass(
            data,
            model,
            optimizer,
            gain_optimizer,
            env,
            epoch,
            recipe.seed,
            log_loss,
            learning_rate_multiplier(epoch, recipe.predictor_passes),
        )
        if tensor_sha256(model.shared_decoder.basis) != origin:
            raise RuntimeError("The fixed response basis changed during training")
        teacher_history += train_teacher(
            data,
            state,
            pool,
            teacher,
            teacher_optimizer,
            25 + epoch - 1,
            1,
            recipe.seed,
        )
        # Membership encodings refresh within each objective; teacher keys refresh here.
        env = replace(env, keys=state.get("keys", env.keys))
        prediction = predict_split(model, env, "tune")
        value = selection_pearson(prediction, data.tune_truth)
        row.update(
            epoch=epoch,
            metrics={"pearson_delta": value},
            split="tune",
            pass_seconds=time.monotonic() - tick,
        )
        history.append(row)
        if value > best:
            best, selected_epoch = value, epoch
            accept(
                dict(
                    schema_version=3,
                    seed=recipe.seed,
                    epoch=epoch,
                    program_rank=recipe.program_rank,
                    propagation_depth=recipe.propagation_depth,
                    architecture=asdict(recipe.architecture),
                    model=model.state_dict(),
                    dependency=state,
                ),
                prediction,
                data.tune_truth,
            )
        if progress:
            progress(row)
        termination = stop_reason(
            [r["metrics"]["pearson_delta"] for r in history if "metrics" in r], recipe
        )
        if termination:
            break
    snapshot = cast(
        TrainingSnapshot,
        tensor_tree(
            dict(
                schema_version=3,
                completed_epoch=epoch,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                gain_optimizer=gain_optimizer.state_dict(),
                teacher=teacher.state_dict(),
                teacher_optimizer=teacher_optimizer.state_dict(),
                dependency=state,
                pool_seen=pool.seen,
                seed=recipe.seed,
                propagation_depth=recipe.propagation_depth,
                architecture=asdict(recipe.architecture),
            )
        ),
    )
    report: dict[str, object] = dict(
        schema_version=3,
        architecture=asdict(recipe.architecture),
        termination=termination or "budget_exhausted",
        completed_passes=epoch,
        seed=recipe.seed,
        propagation_depth=recipe.propagation_depth,
        selected_epoch=selected_epoch,
        selection=dict(metric="pearson_delta", split="tune", value=best),
        fresh_teacher=True,
        teacher_initial_sha256=initial_teacher,
        fresh_predictor=True,
        initialization=initialization,
        history=history,
        teacher_history=teacher_history,
        basis_sha256=origin,
        deterministic_algorithms=True,
        HOLD_outcome_access=False,
    )
    if "student_family_intervention" in state:
        report["student_family_intervention"] = state["student_family_intervention"]
    return report, snapshot
