"""Resident alternating teacher/predictor training, independent of orchestration."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import cast

import torch

from rico.loss.mil.objective import ObjectiveInputs, ObjectiveResult, compute_objective
from rico.loss.mil.teacher import teacher_terms
from rico.metrics.pearson import pearson_delta_torch
from rico.metrics.training import LogScalar

from .config import ModelConfig
from .inference import predict_split, prepare, program_predict
from .inputs import PreparedResponseData, ResponseEnvironment
from .learned_identity import (
    G_WIDTH,
    GFeatures,
    IdentityView,
    LearnedIdentity,
    identity_view,
    masked_proxy_loss,
    response_projection,
)
from .model import construct_model
from .optimization import constrain, optimizers, schedule_rates
from .process_diagnostics import field_factor_stats, fit_state_support
from .region_alignment import (
    add_gradients,
    donor_alignment,
    donor_target,
    relation_parameters,
    selected_gradients,
)
from .response64 import correct
from .retrieval import PriorWeightedDonorRetrieval
from .serialization import state_sha256, tensor_sha256, tensor_tree
from .settings import PredictorLoss, PredictorUpdates, TeacherUpdates, TuneThresholds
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

# Shuffle and masking draws vary by seed. CUDA noise and dropout use the
# same epoch seed in paired predictor runs, independent of the run seed.
TEACHER_NOISE_OFFSET = 501771
TEACHER_ORDER_OFFSET = 91
PREDICTOR_ORDER_OFFSET = 29
FIT_MASK_OFFSET = 7441
PREDICTOR_NOISE_SEED = 343434


@dataclass(frozen=True)
class TrainingRecipe:
    """Fit one teacher, then alternate predictor passes with teacher refreshes."""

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
    predictor: PredictorUpdates = PredictorUpdates()
    teacher: TeacherUpdates = TeacherUpdates()
    teacher_refresh_epochs: int = 1
    loss: PredictorLoss = PredictorLoss()
    thresholds: TuneThresholds = TuneThresholds()

    def __post_init__(self) -> None:
        """Validate budgets and the supported architecture before allocating a model."""
        if (
            self.plateau_patience <= 0
            or self.minimum_passes < 0
            or self.negative_margin < 0
            or self.predictor_passes <= 0
            or self.predictor_passes < self.minimum_passes
            or self.teacher_initial_epochs != 25
            or self.program_rank != 32
        ):
            raise ValueError(
                "Expected 25 teacher epochs, rank 32, and passes covering the minimum budget"
            )
        self.architecture.validate(self.program_rank, self.propagation_depth)
        if self.architecture.key_source == "direct" and (
            self.loss.alignment
            or self.loss.metric_regularization
            or self.loss.region_alignment
        ):
            raise ValueError("Direct prediction cannot use donor or key losses")
        if self.teacher_refresh_epochs < 1:
            raise ValueError("Each predictor pass requires a teacher refresh")


def train_teacher(
    data: PreparedResponseData,
    state: DependencyState,
    pool: ResidentCellPool,
    model: CellResponseTeacher,
    optimizer: torch.optim.Optimizer,
    start: int,
    epochs: int,
    seed: int,
    settings: TeacherUpdates,
    progress: Callable[[Mapping[str, object]], None] | None = None,
) -> list[TeacherEpoch]:
    fit = data.fit_view(state)
    n = len(fit["memory"])
    history: list[TeacherEpoch] = []
    for epoch in range(start + 1, start + epochs + 1):
        torch.manual_seed(seed + TEACHER_NOISE_OFFSET + epoch)
        torch.cuda.manual_seed(seed + TEACHER_NOISE_OFFSET + epoch)
        model.eval()
        bank, _ = cell_bank(model, fit, pool, "all")
        model.train()
        sums = {}
        order = (
            torch.randperm(
                n,
                device="cuda",
                generator=torch.Generator(device="cuda").manual_seed(
                    seed + TEACHER_ORDER_OFFSET + epoch
                ),
            )
            .cpu()
            .numpy()
        )
        for at in range(0, n, settings.batch_size):
            batch = order[at : at + settings.batch_size]
            optimizer.zero_grad(set_to_none=True)
            for ids in pool.chunks(batch, settings.sampling, epoch):
                bag, mask = pool.view(ids, settings.sampling, epoch, track=True)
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
                    settings,
                )
                (
                    cast(torch.Tensor, sum(parts.values())) * (len(ids) / len(batch))
                ).backward()
                for name, value in parts.items():
                    sums[name] = sums.get(name, 0.0) + len(ids) * float(value.detach())
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), settings.gradient_clip, error_if_nonfinite=True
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
    settings: PredictorUpdates,
    *,
    family_noise_std: torch.Tensor | None = None,
    view: IdentityView | None = None,
) -> tuple[ObjectiveInputs, torch.Tensor]:
    """Retrieve FIT responses for the coefficient and gene prediction losses."""
    view = view or identity_view(model.learned_identity, env)
    features, fit = view.features["fit"], env.fit
    identity = features[rows]
    if model.training:
        noise_std = family_noise_std
        width = model.layout.family
        if noise_std is None:
            noise_std = env.context.get("student_family_noise_std")
        if noise_std is None:
            noise_std = features[:, :width].std(0, unbiased=False)
        noise = (
            torch.randn_like(identity[:, :width]) * noise_std * settings.family_noise
        )
        identity = torch.cat((identity[:, :width] + noise, identity[:, width:]), 1)
    query = model.query(identity, view.graph(prepared))
    if model.coefficient_head is None:
        pred, weights = model.retrieve(
            query,
            identity,
            features,
            env.keys,
            fit["memory"],
            rows,
            hidden,
            gene_temperature_multiplier=settings.gene_temperature_multiplier,
        )
        torch.ops.aten._assert_async.msg(
            weights.detach().masked_fill(~hidden[None], 0).abs().amax() == 0,
            "Withheld donors received retrieval weight",
        )
        gene_coefficients = weights @ fit["memory"]
    else:
        pred = gene_coefficients = model.coefficient_head(query)
        weights = query.new_empty((len(rows), 0))
    full = model.query(features, view.graph(env.context["graph"]["fit"]))
    prediction = (
        program_predict(model, gene_coefficients, rows, query=query)
        + env.shifts["fit"][rows]
    )
    return ObjectiveInputs(
        coefficients=pred,
        response_basis=fit["decoder"],
        matched_response=fit["matched"][rows],
        gene_prediction=prediction
        if model.coefficient_head is not None
        else correct(prediction, weights, env.context.get("off_basis"), adjusted=False),
        gene_target=fit["global_truth"][rows],
        reliability=fit["reliability"][rows],
        gene_mse_scale=data.gene_mse_scale,
        query=query,
        teacher_keys=env.keys[rows]
        if model.coefficient_head is None
        else torch.zeros_like(query),
        retrieval_matrix=model.matrix
        if model.coefficient_head is None
        else query.new_ones((1, 1)),
        full_queries=full,
        reconstruction_target=data.normalized_responses,
    ), weights


def summarize_predictor_steps(
    names: tuple[str, ...],
    steps: list[torch.Tensor],
    draws: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[dict[str, float], str]:
    """Transfer observations at pass end while preserving the original sum/digest order."""
    lengths = [len(rows) for rows, _ in draws]
    rows = torch.cat([rows for rows, _ in draws]).cpu().numpy()
    hidden = torch.stack([mask for _, mask in draws]).cpu().numpy()
    values = torch.stack(steps).cpu().tolist()
    losses = dict.fromkeys(names, 0.0)
    stream = hashlib.sha256()
    offset = 0
    for i, (length, terms) in enumerate(zip(lengths, values, strict=True)):
        for name, value in zip(names, terms, strict=True):
            losses[name] += length * float(value)
        stream.update(rows[offset : offset + length].tobytes())
        stream.update(hidden[i].tobytes())
        offset += length
    return losses, stream.hexdigest()


def predictor_noise_std(
    model: PriorWeightedDonorRetrieval, env: ResponseEnvironment
) -> torch.Tensor:
    noise_std = env.context.get("student_family_noise_std")
    return (
        noise_std
        if noise_std is not None
        else env.context["student_features"]["fit"][:, : model.layout.family].std(
            0, unbiased=False
        )
    )


def initial_process_report(
    model: PriorWeightedDonorRetrieval, fit_count: int
) -> dict[str, object]:
    return (
        {"process_fields": fit_state_support(model, fit_count)}
        if model.activity.fields == 6
        else {}
    )


def predictor_objective(
    model: PriorWeightedDonorRetrieval,
    batch: ObjectiveInputs,
    recipe: TrainingRecipe,
    view: IdentityView,
    env: ResponseEnvironment,
    rows: torch.Tensor,
    hidden: torch.Tensor,
) -> ObjectiveResult:
    if model.learned_identity is None:
        if recipe.loss.masked_proxy_reliability:
            raise ValueError("Masked-proxy weighting requires learned G identity")
        return compute_objective(batch, recipe.loss)
    if view.similarity is None:
        raise ValueError("Missing live G proxy geometry")
    return compute_objective(
        batch,
        recipe.loss,
        direct_head=model.learned_identity.reconstruction,
        proxy_penalty=masked_proxy_loss(
            view.similarity,
            env.episodes.roots["fit"],
            env.episodes.values,
            rows,
            hidden,
            reliability=batch.reliability
            if recipe.loss.masked_proxy_reliability
            else None,
        ),
    )


def accumulate_program_gain(
    gain: torch.Tensor, total: torch.Tensor, batch_size: int, enabled: bool
) -> None:
    """Exclude locked-zero gain gradients from both optimization and clipping."""
    if not enabled:
        gain.grad = None
    elif gain.grad is not None:
        total.add_(gain.grad.detach(), alpha=batch_size)


def finish_program_gain(
    model: PriorWeightedDonorRetrieval,
    optimizer: torch.optim.Optimizer,
    gradient: torch.Tensor,
    clip: float,
    enabled: bool,
) -> None:
    """Apply the normal gain step, or verify the matched control stayed zero."""
    gain = model.shared_decoder.activity_gain
    if enabled:
        gain.grad = gradient
        torch.nn.utils.clip_grad_norm_([gain], clip, error_if_nonfinite=True)
        optimizer.step()
    constrain(model)
    if not enabled and bool(gain.count_nonzero()):
        raise RuntimeError("Locked-zero process gain changed")


def region_gradient(
    parameters: tuple[tuple[torch.nn.Parameter, bool], ...],
    weights: torch.Tensor,
    env: ResponseEnvironment,
    rows: torch.Tensor,
    hidden: torch.Tensor,
    weight: float,
    result: ObjectiveResult,
) -> tuple[tuple[torch.nn.Parameter, torch.Tensor], ...]:
    if not parameters:
        return ()
    residual = env.context.get("off_basis")
    if residual is None:
        raise ValueError("Region alignment requires FIT reliability")
    adjusted = weights * residual["reliability"]
    adjusted = adjusted / adjusted.sum(1, keepdim=True)
    alignment = weight * donor_alignment(
        adjusted, donor_target(env.fit["global_truth"], rows, hidden)
    )
    result.terms["region_alignment"] = alignment
    return selected_gradients(alignment, parameters)


def predictor_pass(
    data: PreparedResponseData,
    model: PriorWeightedDonorRetrieval,
    optimizer: torch.optim.Optimizer,
    gain_optimizer: torch.optim.Optimizer,
    env: ResponseEnvironment,
    epoch: int,
    recipe: TrainingRecipe,
    log_loss: LogScalar | None = None,
    lr_multiplier: float = 1.0,
) -> PredictorEpoch:
    model.train()
    if model.activity.fields == 6:
        torch.cuda.reset_peak_memory_stats()
    sampled_grad: torch.Tensor | None = None
    n = len(env.keys)
    settings = recipe.predictor
    seed = recipe.seed

    schedule_rates(optimizer, lr_multiplier)
    schedule_rates(gain_optimizer, lr_multiplier)
    order = torch.randperm(
        n,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(
            seed + PREDICTOR_ORDER_OFFSET + epoch
        ),
    )
    hiding = torch.Generator(device="cuda").manual_seed(seed + FIT_MASK_OFFSET + epoch)
    torch.cuda.manual_seed(PREDICTOR_NOISE_SEED + epoch)
    gain = model.shared_decoder.activity_gain
    gain_sum = torch.zeros_like(gain)
    # Noise remains calibrated to the fixed teacher identity for learned G.
    noise_std = predictor_noise_std(model, env)
    loss_names: tuple[str, ...] | None = None
    steps: list[torch.Tensor] = []
    draws: list[tuple[torch.Tensor, torch.Tensor]] = []
    batches = order.split(settings.batch_size)
    alignment_parameters = (
        relation_parameters(model.core) if recipe.loss.region_alignment else ()
    )
    for batch_number, rows in enumerate(batches, start=1):
        hidden = env.episodes.hide(rows, hiding)
        optimizer.zero_grad(set_to_none=True)
        gain_optimizer.zero_grad(set_to_none=True)
        with model.core.reuse_evidence():
            view = identity_view(model.learned_identity, env)
            prepared = prepare(env.episodes, env.episodes.roots["fit"][rows], hidden)
            batch, weights = objective_inputs(
                data,
                model,
                env,
                rows,
                prepared,
                hidden,
                settings,
                family_noise_std=noise_std,
                view=view,
            )
            result = predictor_objective(model, batch, recipe, view, env, rows, hidden)
            aux_gradients = region_gradient(
                alignment_parameters,
                weights,
                env,
                rows,
                hidden,
                recipe.loss.region_alignment,
                result,
            )
        if log_loss is not None:
            step = (epoch - 1) * len(batches) + batch_number
            log_loss(result.total.detach(), epoch=epoch, step=step)
        total, parts = result.total, result.terms
        total.backward()
        add_gradients(aux_gradients)
        if model.activity.fields == 6 and batch_number == 1:
            sampled_grad = field_factor_stats(model, gradients=True)
        accumulate_program_gain(
            gain, gain_sum, len(rows), recipe.architecture.program_enabled
        )
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), settings.gradient_clip, error_if_nonfinite=True
        )
        optimizer.step()
        constrain(model)
        if loss_names is None:
            loss_names = tuple(parts)
        elif loss_names != tuple(parts):
            raise ValueError("Predictor loss schema changed within the pass")
        steps.append(torch.stack([value.detach() for value in parts.values()]))
        draws.append((rows, hidden))
    if loss_names is None:
        raise ValueError("Empty predictor pass")
    finish_program_gain(
        model,
        gain_optimizer,
        gain_sum / n,
        settings.gradient_clip,
        recipe.architecture.program_enabled,
    )
    losses, stream_sha256 = summarize_predictor_steps(loss_names, steps, draws)
    record = PredictorEpoch(
        losses={name: value / n for name, value in losses.items()},
        stream_sha256=stream_sha256,
        learning_rate_multiplier=lr_multiplier,
    )
    if sampled_grad is not None:
        record["field_gradient_norm_first_batch"] = sampled_grad.cpu().tolist()
        record["predictor_peak_vram_bytes"] = torch.cuda.max_memory_allocated()
    return record


def _new_teacher(
    data: PreparedResponseData,
    state: DependencyState,
    pool: ResidentCellPool,
    recipe: TrainingRecipe,
) -> tuple[CellResponseTeacher, torch.optim.AdamW]:
    """Use identical layer initialization and optimizer groups for new and restored teachers."""
    teacher = CellResponseTeacher.from_inputs(data, state, pool, recipe.seed)
    optimizer = torch.optim.AdamW(
        teacher.parameters(),
        lr=recipe.teacher.learning_rate,
        weight_decay=recipe.teacher.weight_decay,
        fused=True,
    )
    return teacher, optimizer


def initialize_teacher(
    data: PreparedResponseData,
    state: DependencyState,
    pool: ResidentCellPool,
    recipe: TrainingRecipe,
    progress: Callable[[Mapping[str, object]], None] | None = None,
) -> TeacherCheckpoint:
    """Fit the initial teacher and preserve every state needed by alternating training."""
    teacher, teacher_optimizer = _new_teacher(data, state, pool, recipe)
    initial_teacher = state_sha256(teacher.state_dict().items())
    teacher_history = train_teacher(
        data,
        state,
        pool,
        teacher,
        teacher_optimizer,
        0,
        recipe.teacher_initial_epochs,
        recipe.seed,
        recipe.teacher,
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
        epochs=len(teacher_history),
        settings=recipe.teacher.model_dump(),
    )


def restore_teacher(
    data: PreparedResponseData,
    state: DependencyState,
    pool: ResidentCellPool,
    recipe: TrainingRecipe,
    checkpoint: TeacherCheckpoint,
) -> tuple[CellResponseTeacher, torch.optim.AdamW]:
    """Restore a completed initialization before constructing the coupled predictor."""
    if (
        checkpoint["seed"] != recipe.seed
        or checkpoint["epochs"] != recipe.teacher_initial_epochs
        or checkpoint.get("settings") != recipe.teacher.model_dump()
    ):
        raise ValueError("Teacher initialization configuration differs")
    teacher, optimizer = _new_teacher(data, state, pool, recipe)
    teacher.load_state_dict(checkpoint["teacher"], strict=True)
    teacher.eval()
    optimizer.load_state_dict(checkpoint["optimizer"])
    if checkpoint["keys"].shape != state["anchors"].shape:
        raise ValueError("Teacher checkpoint keys differ from the FIT anchor axes")
    state["keys"] = checkpoint["keys"]
    seen = checkpoint["pool_seen"]
    pool.seen = (
        seen.cpu().numpy().copy() if isinstance(seen, torch.Tensor) else seen.copy()
    )
    return teacher, optimizer


def learned_identity_report(learned: LearnedIdentity | None) -> dict[str, object]:
    return (
        {}
        if learned is None
        else {"learned_identity_sha256": tensor_sha256(learned.projection)}
    )


def initialize_learned_g(
    data: PreparedResponseData, env: ResponseEnvironment, g_features: GFeatures | None
) -> LearnedIdentity | None:
    if g_features is None:
        return None
    fit = data.split_rows["fit"]
    x = g_features["annotations"]
    weight = response_projection(x[fit], env.targets["fit"], G_WIDTH)
    return LearnedIdentity(x, fit, weight, env.keys.shape[1], len(data.gene_ids))


def validate_learned_g(recipe: TrainingRecipe, features: GFeatures | None) -> None:
    if (recipe.architecture.identity_encoder == "learned_g") != (features is not None):
        raise ValueError("G training requires exact declared identity source")


@dataclass
class TeacherSession:
    history: list[TeacherEpoch] = field(default_factory=list)
    initial_sha256: str | None = None
    model: CellResponseTeacher | None = None
    optimizer: torch.optim.AdamW | None = None

    def refresh(
        self,
        data: PreparedResponseData,
        state: DependencyState,
        pool: ResidentCellPool | None,
        recipe: TrainingRecipe,
    ) -> None:
        if recipe.architecture.key_source != "alternating":
            return
        if self.model is None or self.optimizer is None or pool is None:
            raise ValueError("Alternating training requires a restored teacher")
        self.history += train_teacher(
            data,
            state,
            pool,
            self.model,
            self.optimizer,
            len(self.history),
            recipe.teacher_refresh_epochs,
            recipe.seed,
            recipe.teacher,
        )


def start_teacher(
    data: PreparedResponseData,
    state: DependencyState,
    pool: ResidentCellPool | None,
    recipe: TrainingRecipe,
    checkpoint: TeacherCheckpoint | None,
    progress: Callable[[Mapping[str, object]], None] | None = None,
) -> TeacherSession:
    """Bind each source once before calibrating the prediction decoder."""
    if not recipe.architecture.uses_teacher:
        if pool is not None or checkpoint is not None:
            raise ValueError("Teacher-free controls cannot consume cells or a teacher")
        # The shared environment uses these axes for the query width and FIT size.
        # A direct student has no alignment target or donor lookup.
        state["keys"] = (
            state["anchors"]
            if recipe.architecture.key_source == "anchors"
            else torch.zeros_like(state["anchors"])
        )
        return TeacherSession()
    if pool is None:
        raise ValueError("Teacher training requires the FIT cell pool")
    if checkpoint is None:
        checkpoint = initialize_teacher(data, state, pool, recipe, progress=progress)
    teacher, optimizer = restore_teacher(data, state, pool, recipe, checkpoint)
    return TeacherSession(
        list(checkpoint["history"]), checkpoint["initial_sha256"], teacher, optimizer
    )


def train(
    data: PreparedResponseData,
    state: DependencyState,
    pool: ResidentCellPool | None,
    recipe: TrainingRecipe,
    *,
    accept: Callable[[dict[str, object], torch.Tensor, torch.Tensor], None],
    progress: Callable[[Mapping[str, object]], None] | None = None,
    log_loss: LogScalar | None = None,
    log_selection: LogScalar | None = None,
    teacher_progress: Callable[[Mapping[str, object]], None] | None = None,
    teacher_checkpoint: TeacherCheckpoint | None = None,
    g_features: GFeatures | None = None,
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
    validate_learned_g(recipe, g_features)
    origin = tensor_sha256(state["basis"])
    teacher = start_teacher(
        data, state, pool, recipe, teacher_checkpoint, teacher_progress
    )
    env = data.environment(state)
    learned = initialize_learned_g(data, env, g_features)
    model, initialization = construct_model(
        data,
        env,
        recipe.seed,
        recipe.program_rank,
        recipe.propagation_depth,
        recipe.architecture,
        gene_temperature_multiplier=recipe.predictor.gene_temperature_multiplier,
        learned_identity=learned,
    )
    initialization.update(learned_identity_report(learned))
    initialization.update(initial_process_report(model, len(env.keys)))
    optimizer, gain_optimizer = optimizers(model, recipe.predictor)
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
            recipe,
            log_loss,
            learning_rate_multiplier(epoch, recipe.predictor_passes, recipe.predictor),
        )
        if tensor_sha256(model.shared_decoder.basis) != origin:
            raise RuntimeError("The fixed response basis changed during training")
        teacher.refresh(data, state, pool, recipe)
        # Membership encodings refresh within each objective; teacher keys refresh here.
        env = replace(env, keys=state.get("keys", env.keys))
        prediction = predict_split(
            model,
            env,
            "tune",
            gene_temperature_multiplier=recipe.predictor.gene_temperature_multiplier,
        )
        value = pearson_delta_torch(prediction, data.tune_truth)
        if log_selection is not None:
            log_selection(value, epoch=epoch, step=epoch)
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
                    gene_temperature_multiplier=recipe.predictor.gene_temperature_multiplier,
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
            [r["metrics"]["pearson_delta"] for r in history if "metrics" in r],
            recipe,
            recipe.thresholds,
        )
        if termination:
            break
    snapshot = cast(
        TrainingSnapshot,
        tensor_tree(
            dict(
                schema_version=3,
                completed_epoch=epoch,
                completed_teacher_epochs=len(teacher.history),
                gene_temperature_multiplier=recipe.predictor.gene_temperature_multiplier,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                gain_optimizer=gain_optimizer.state_dict(),
                teacher=teacher.model.state_dict() if teacher.model is not None else {},
                teacher_optimizer=teacher.optimizer.state_dict()
                if teacher.optimizer is not None
                else {},
                dependency=state,
                pool_seen=pool.seen
                if pool is not None
                else torch.empty(0, dtype=torch.bool),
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
        fresh_teacher=recipe.architecture.uses_teacher,
        teacher_initial_sha256=teacher.initial_sha256,
        teacher_objective=recipe.teacher.objective
        if recipe.architecture.uses_teacher
        else None,
        fresh_predictor=True,
        initialization=initialization,
        history=history,
        teacher_history=teacher.history,
        basis_sha256=origin,
        deterministic_algorithms=True,
        HOLD_outcome_access=False,
    )
    if "student_family_intervention" in state:
        report["student_family_intervention"] = state["student_family_intervention"]
    return report, snapshot
