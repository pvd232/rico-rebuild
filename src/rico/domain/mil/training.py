"""Resident alternating teacher/predictor training, independent of orchestration."""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, field, replace

import torch

from rico.loss.mil.objective import ObjectiveInputs, compute_objective
from rico.loss.mil.teacher import teacher_terms

from .config import ModelConfig
from .inference import TEMPERATURE_MULTIPLIER, predict_split, prepare, program_predict
from .model import construct_model
from .optimization import constrain, optimizers
from .serialization import seed_all, state_sha256, tensor_sha256, tensor_tree
from .stopping import learning_rate_multiplier, stop_reason
from .teacher import CellResponseTeacher, cell_bank


@dataclass(frozen=True)
class TrainingRecipe:
    seed: int = 123460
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
            self.predictor_passes < self.minimum_passes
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
    data, state, pool, model, optimizer, start, epochs, seed, progress=None
):
    fit = data.fit_view(state)
    n = len(fit["memory"])
    history = []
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
                (sum(parts.values()) * (len(ids) / len(batch))).backward()
                for name, value in parts.items():
                    sums[name] = sums.get(name, 0.0) + len(ids) * float(value.detach())
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0, error_if_nonfinite=True
            )
            optimizer.step()
        history.append(
            dict(epoch=epoch, losses={name: value / n for name, value in sums.items()})
        )
        if progress is not None:
            progress(history[-1])
    model.eval()
    state["keys"], _ = cell_bank(model, data.fit_view(state), pool, "all")
    return history


def objective_inputs(data, model, env, rows, prepared, hidden):
    """Run model forwards once; loss definitions belong to compute_objective."""
    features, fit = env.context["student_features"]["fit"], env.fit
    identity = features[rows]
    if model.training:
        noise_std = env.context.get("student_family_noise_std")
        width = 64
        if noise_std is None:
            noise_std = features[:, :width].std(0, unbiased=False)
        noise = torch.randn_like(identity[:, :width]) * noise_std * 0.6
        identity = torch.cat((identity[:, :width] + noise, identity[:, width:]), 1)
    query = model.query(identity, prepared)
    pred, weights = model.retrieve(
        query, identity, features, env.keys, fit["memory"], rows, hidden
    )
    torch._assert_async(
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
    data,
    model,
    optimizer,
    gain_optimizer,
    env,
    epoch,
    seed,
    measure_objective=None,
    lr_multiplier=1.0,
):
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
    losses, stream = {}, hashlib.sha256()
    for batch_number, rows in enumerate(order.split(128), start=1):
        hidden = env.episodes.hide(rows, hiding)
        optimizer.zero_grad(set_to_none=True)
        gain_optimizer.zero_grad(set_to_none=True)
        with model.core.reuse_evidence():
            prepared = prepare(env.episodes, env.episodes.roots["fit"][rows], hidden)
            batch = objective_inputs(data, model, env, rows, prepared, hidden)
            result = compute_objective(batch)
        if measure_objective is not None:
            step = (epoch - 1) * ((n + 127) // 128) + batch_number
            measure_objective(batch.detached(), epoch, step)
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
    return dict(
        losses={name: value / n for name, value in losses.items()},
        stream_sha256=stream.hexdigest(),
        learning_rate_multiplier=lr_multiplier,
    )


def initialize_teacher(data, state, pool, recipe, progress=None):
    """Fit the initial teacher and preserve every state needed by alternating training."""
    if recipe.teacher_initial_epochs != 25:
        raise ValueError("Initial teacher training requires 25 epochs")
    seed_all(recipe.seed)
    teacher = CellResponseTeacher(128, recipe.seed)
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
    return dict(
        teacher=teacher.state_dict(),
        optimizer=teacher_optimizer.state_dict(),
        keys=state.pop("keys"),
        pool_seen=pool.seen.copy(),
        history=teacher_history,
        initial_sha256=initial_teacher,
        seed=recipe.seed,
        epochs=25,
    )


def restore_teacher(data, state, pool, recipe, checkpoint):
    """Restore a completed initialization before constructing the coupled predictor."""
    if checkpoint["seed"] != recipe.seed or checkpoint["epochs"] != 25:
        raise ValueError("Teacher initialization configuration differs")
    teacher = CellResponseTeacher(128, recipe.seed)
    teacher.load_state_dict(checkpoint["teacher"], strict=True)
    teacher.eval()
    optimizer = torch.optim.AdamW(
        teacher.parameters(), lr=0.001, weight_decay=0.0001, fused=True
    )
    optimizer.load_state_dict(checkpoint["optimizer"])
    state["keys"] = checkpoint["keys"]
    seen = checkpoint["pool_seen"]
    pool.seen = seen.cpu().numpy().copy() if torch.is_tensor(seen) else seen.copy()
    return teacher, optimizer


def train(
    data,
    state,
    pool,
    recipe,
    *,
    score,
    accept,
    progress=None,
    measure_objective=None,
    teacher_progress=None,
    teacher_checkpoint=None,
):
    """Train from fresh weights; score receives arrays and returns the TUNE metric.

    No HOLD outcomes are accepted. Callbacks own reporting and persistence;
    numerical code has no VIPER, filesystem, or experiment-runner dependency.
    """
    if state["basis"].shape[1] != 128 or "keys" in state or data.tune_truth is None:
        raise ValueError(
            "Training requires untrained response128 dependencies and TUNE targets"
        )
    origin = tensor_sha256(state["basis"])
    if teacher_checkpoint is None:
        seed_all(recipe.seed)
        teacher = CellResponseTeacher(128, recipe.seed)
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
    best, selected_epoch, history = -float("inf"), None, []
    termination = None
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
            measure_objective,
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
        env = replace(env, keys=state["keys"])
        prediction = predict_split(model, env, "tune")
        value = float(score(prediction, data.tune_truth, epoch))
        if not torch.isfinite(torch.tensor(value)):
            raise RuntimeError("Nonfinite checkpoint-selection metric")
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
                )
            )
        if progress:
            progress(row)
        termination = stop_reason(
            [r["metrics"]["pearson_delta"] for r in history], recipe
        )
        if termination:
            break
    snapshot = tensor_tree(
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
    )
    report = dict(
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
