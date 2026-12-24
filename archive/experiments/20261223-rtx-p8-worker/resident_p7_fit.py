"""Run the actual P7 variants with one resident teacher and student per arm."""

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
from torch import Tensor, nn

from resident_calibration import (
    calibrate_gain,
    constrain_program,
    initialize_decoder,
    initialize_program,
    install_constraint,
)
from resident_decoder import spectral_clip
from resident_experiment import ArmFit, NoCudaDownload, SplitPrediction, run_paired
from resident_initialization import prepare_annotations
from resident_inputs import P7Inputs
from resident_objective import P7Readout, Routing, recover_response, resident_objective
from resident_query import ResidentQuery, proxy_similarity
from resident_score import residual_bank
from resident_teacher import all_cell_bank, train_farthest192
from rico.domain.mil.context import configure_context
from rico.domain.mil.decoder import FixedBasisDecoder
from rico.domain.mil.graph_encoder import RegulatoryGraphEncoder
from rico.domain.mil.inference import TEMPERATURE_MULTIPLIER
from rico.domain.mil.optimization import optimizers
from rico.domain.mil.programs import ProcessProgramEncoder
from rico.domain.mil.query import QueryBackbone
from rico.domain.mil.retrieval import PriorWeightedDonorRetrieval
from rico.domain.mil.serialization import seed_all
from rico.domain.mil.spectral_constraints import evidence_maps
from rico.domain.mil.stopping import learning_rate_multiplier
from rico.domain.mil.teacher import CellResponseTeacher
from rico.loss.mil.objective import ObjectiveInputs
from rico.loss.mil.teacher import teacher_terms

PEAK = (0.001, 0.0003, 0.0001, 0.001, 0.001, 0.03)
SPLITS = ("fit", "tune", "hold")


@dataclass(frozen=True)
class FitAssets:
    inputs: P7Inputs
    design: Tensor
    step_weight: Tensor
    fit: dict[str, Tensor]
    residuals: Tensor
    all_roots: Tensor
    teacher_model: dict[str, Tensor]
    teacher_optimizer: dict[str, object]
    teacher_keys: Tensor
    student_model: dict[str, Tensor]


class P7Arm:
    """A live arm using the original P7 modules with resident query and score paths."""

    def __init__(
        self, inputs: P7Inputs, design: Tensor, initial: Tensor, fit: dict[str, Tensor],
        residuals: Tensor, roots: Tensor, seed: int, arm: str, keys: Tensor,
    ) -> None:
        self.inputs, self.design, self.fit, self.residuals = inputs, design, fit, residuals
        self.roots, self.seed, self.keys = roots, seed, keys
        self.anchors = inputs.state["anchors"]
        self.gene_mse_scale = inputs.data.gene_mse_scale.new_tensor(12.667215347290039)
        seed_all(seed + 23)
        device = design.device
        # The worker imports the frozen generated constructor, ahead of the checkout.
        legacy_backbone = cast(Callable[..., QueryBackbone], QueryBackbone)
        backbone = legacy_backbone(368, device=device)
        with torch.no_grad():
            cast(nn.Linear, backbone.student.body[0]).weight[:, 256:].div_(
                inputs.data.interaction_scalar
            )
        core = RegulatoryGraphEncoder(
            backbone, inputs.data.episodes, seed, "regulatory", 64, 0.05, cis_gate="learned",
        )
        configure_context(core, "affine")
        core.active[0] = False
        model = PriorWeightedDonorRetrieval(core)
        with torch.random.fork_rng(devices=[device.index or 0]):
            torch.manual_seed(771199)
            torch.cuda.manual_seed(771199)
            basis = fit["decoder"]
            model.shared_decoder = FixedBasisDecoder(basis, 6)
            model.activity = ProcessProgramEncoder(inputs.data.mechanism_graph, basis, 32, fields=6)
        self.model = model
        self.routing = Routing(
            cast(P7Readout, model.activity), model.shared_decoder,
            cross=arm in ("cross", "cross_dropout"),
            dropout=arm in ("dropout", "cross_dropout"),
        )
        self.query = ResidentQuery(core, inputs.data.episodes, inputs.graph_capacity)
        self.optimizer, _ = optimizers(model)
        self.gain = model.shared_decoder.activity_gain
        self.gain_optimizer = torch.optim.Adam([self.gain], lr=0.05, fused=True)
        self.step_weight = nn.Parameter(initial.clone())
        self.step_head = nn.Parameter(initial.new_zeros((128, 5000)))
        model.register_parameter("step_weight", self.step_weight)
        model.register_parameter("step_head", self.step_head)
        inactive = design[:1703].abs().amax(0) == 0

        def keep_inactive_zero(gradient: Tensor) -> Tensor:
            return gradient.masked_fill(inactive[:, None], 0)

        self.step_weight.register_hook(keep_inactive_zero)
        for parameter in (self.step_weight, self.step_head):
            self.optimizer.add_param_group({"params": [parameter], "lr": 0.001, "weight_decay": 0.0})
        self.teacher, self.teacher_optimizer = create_teacher(device, seed)

    def features(self) -> tuple[Tensor, Tensor]:
        projected = self.design @ self.step_weight
        fit_rows = projected[:1703]
        projection = (projected - fit_rows.mean(0)) / fit_rows.std(0, unbiased=False).clamp_min(1e-6)
        return torch.cat((projection, self.inputs.data.identity), 1), projection

    def constrain(self) -> None:
        self.model.core.constrain()
        with torch.no_grad():
            for weight in evidence_maps(self.model.core):
                original = weight.double()
                projected, _ = spectral_clip(original, 1.0)
                weight.sub_((original - projected).to(weight.dtype))
            self.model.shared_decoder.constrain()
            constrain_program(self.model.activity)

    def set_learning_rates(self, epoch: int) -> None:
        multiplier = learning_rate_multiplier(epoch, 32)
        for group, peak in zip(self.optimizer.param_groups, (*PEAK, 0.001, 0.001), strict=True):
            group["lr"] = peak * multiplier
        self.gain_optimizer.param_groups[0]["lr"] = 0.05 * multiplier

    def update_teacher(self, epoch: int) -> None:
        self.keys = teacher_epoch(
            self.inputs, self.fit, self.teacher, self.teacher_optimizer, self.seed, 25 + epoch,
        )

    def objective(self, rows: Tensor, hidden: Tensor, step: int) -> Tensor:
        data = self.inputs.data
        features, projection = self.features()
        fit_features = features[:1703]
        fit_roots = data.episodes.roots["fit"]
        similarity = proxy_similarity(projection, self.roots, fit_roots, data.episodes.gene_count)
        identity = fit_features[rows]
        noise = torch.randn_like(identity[:, :256]) * self.inputs.state["family"][:1703].std(
            dim=0, unbiased=False,
        ) * 0.6
        identity = torch.cat((identity[:, :256] + noise, identity[:, 256:]), dim=1)
        with self.model.core.reuse_evidence():
            query = self.query.run(identity, fit_roots[rows], similarity, hidden)
            full = self.query.run(fit_features, fit_roots, similarity)
        coefficients, weights = self.model.retrieve(
            query, identity, fit_features, self.keys, self.fit["memory"], rows, hidden,
        )
        weights = weights.pow(1.0 / TEMPERATURE_MULTIPLIER)
        weights = weights / weights.sum(1, keepdim=True)
        base = self.routing.predict(weights @ self.fit["memory"], rows, query, step)
        batch = ObjectiveInputs(
            coefficients=coefficients, response_basis=self.fit["decoder"],
            matched_response=self.fit["matched"][rows],
            gene_prediction=recover_response(base + self.fit["shift"][rows], weights, self.residuals, None),
            gene_target=self.fit["global_truth"][rows], reliability=self.fit["reliability"][rows],
            gene_mse_scale=self.gene_mse_scale, query=query, teacher_keys=self.keys[rows],
            retrieval_matrix=self.model.matrix, full_queries=full,
            reconstruction_target=data.normalized_responses,
        )
        return resident_objective(
            batch, self.step_head, similarity, fit_roots, data.episodes.values, rows, hidden,
        )

    @torch.no_grad()
    def predict(self, split: str) -> SplitPrediction:
        data = self.inputs.data
        features, projection = self.features()
        fit_rows = data.split_rows["fit"]
        fit_features = features[fit_rows]
        similarity = proxy_similarity(projection, self.roots, data.episodes.roots["fit"], data.episodes.gene_count)
        log_temperature = self.model.log_temperature.clone()
        try:
            self.model.log_temperature.add_(math.log(TEMPERATURE_MULTIPLIER))
            with self.model.core.reuse_evidence():
                identity = features[data.split_rows[split]]
                query = self.query.run(identity, data.episodes.roots[split], similarity)
            coefficients, weights = self.model.retrieve(
                query, identity, fit_features, self.keys, self.fit["memory"],
            )
            rows = data.split_rows[split]
            base = self.routing.predict(coefficients, rows, query, None)
            result = base + self.inputs.state["shift"][split]
            values = recover_response(result, weights, self.residuals, self.inputs.reliability)
            return SplitPrediction(values, tuple(data.perturbations[split]), tuple(data.gene_ids))
        finally:
            self.model.log_temperature.copy_(log_temperature)


def create_teacher(
    device: torch.device, seed: int,
) -> tuple[CellResponseTeacher, torch.optim.AdamW]:
    seed_all(seed)
    legacy_teacher = cast(Callable[..., CellResponseTeacher], CellResponseTeacher)
    teacher = legacy_teacher(128, seed, 368, 0).to(device)
    return teacher, torch.optim.AdamW(teacher.parameters(), lr=0.001, weight_decay=0.0001, fused=True)


def teacher_epoch(
    inputs: P7Inputs, fit: dict[str, Tensor], teacher: CellResponseTeacher,
    optimizer: torch.optim.AdamW, seed: int, epoch: int,
) -> Tensor:
    bank = all_cell_bank(fit["identity"], inputs.cells, inputs.offsets, teacher, inputs.bank_schedule)

    def loss(key: Tensor, response: Tensor, rows: Tensor) -> Tensor:
        parts = teacher_terms(key, response, fit, bank, rows, inputs.state["anchors"], epoch)
        return cast(Tensor, sum(parts.values()))

    train_farthest192(
        fit["identity"], inputs.cells, inputs.offsets, inputs.farthest,
        teacher, optimizer, loss, seed, epoch,
    )
    return all_cell_bank(fit["identity"], inputs.cells, inputs.offsets, teacher, inputs.bank_schedule)


def prepare_seed(inputs: P7Inputs, seed: int) -> FitAssets:
    """Freeze one common CUDA initialization before building independent arms."""
    data = inputs.data
    design, family, weights = prepare_annotations(inputs.annotations, data.fit_truth)
    state = inputs.state
    state["family"] = family
    state["control"] = {"fit": family[:1703, :0]}
    fit = data.fit_view(state)
    # The prepared response data carries interaction coordinates only.
    fit["identity"] = torch.cat((family[:1703], data.identity[:1703]), dim=1)
    roots = torch.cat([data.episodes.roots[split] for split in SPLITS])
    bank = residual_bank(data.fit_truth, state["basis"])
    teacher, optimizer = create_teacher(design.device, seed)
    keys = all_cell_bank(fit["identity"], inputs.cells, inputs.offsets, teacher, inputs.bank_schedule)
    for epoch in range(1, 26):
        keys = teacher_epoch(inputs, fit, teacher, optimizer, seed, epoch)
    start = P7Arm(inputs, design, weights, fit, bank, roots, seed, "p7", keys)
    freeze_student(initial=start, teacher_family=family)
    return FitAssets(
        inputs, design, weights, fit, bank, roots, copy.deepcopy(teacher.state_dict()),
        copy.deepcopy(optimizer.state_dict()), keys, copy.deepcopy(start.model.state_dict()),
    )


@torch.no_grad()
def freeze_student(initial: P7Arm, teacher_family: Tensor) -> None:
    initial.model.eval()
    data = initial.inputs.data
    roots = data.episodes.roots["fit"]
    features = torch.cat((teacher_family[:1703], data.identity[:1703]), dim=1)
    similarity = proxy_similarity(teacher_family, initial.roots, roots, data.episodes.gene_count)
    rows = torch.randperm(
        len(roots), device=roots.device,
        generator=torch.Generator(device=roots.device).manual_seed(142161),
    )[:128]
    query = initial.query.run(features[rows], roots[rows], similarity)
    saved = initial.model.log_temperature.clone()
    initial.model.log_temperature.add_(math.log(TEMPERATURE_MULTIPLIER))
    try:
        coefficients, _ = initial.model.retrieve(
            query, features[rows], features, initial.keys, initial.fit["memory"], rows,
        )
    finally:
        initial.model.log_temperature.copy_(saved)
    head, program = initial.model.shared_decoder, initial.model.activity
    initialize_decoder(head, coefficients)
    initialize_program(program, data.fit_truth, initial.fit["decoder"][:, :32])
    calibrate_gain(head, coefficients, program(rows) * 0.9)


def train_seed(seed: int, inputs: P7Inputs, references: dict[str, Path]) -> dict[str, float]:
    install_constraint()
    with torch.profiler.record_function("p8_preparation"), NoCudaDownload():
        assets = prepare_seed(inputs, seed)
        torch.cuda.synchronize()

    def make_arm(name: str, arm_seed: int) -> ArmFit:
        arm = P7Arm(
            inputs, assets.design, assets.step_weight, assets.fit, assets.residuals,
            assets.all_roots, arm_seed, name, assets.teacher_keys,
        )

        def reset() -> None:
            arm.model.load_state_dict(assets.student_model, strict=True)
            arm.teacher.load_state_dict(assets.teacher_model, strict=True)
            arm.teacher_optimizer.load_state_dict(copy.deepcopy(assets.teacher_optimizer))

        return ArmFit(
            arm.model, arm.optimizer, arm.gain_optimizer, arm.gain, len(assets.fit["memory"]),
            reset, arm.update_teacher, arm.objective, arm.constrain, arm.predict,
            arm.set_learning_rates,
        )

    labels = {split: tuple(inputs.data.perturbations[split]) for split in ("tune", "hold")}
    return run_paired(seed, make_arm, references, labels, tuple(inputs.data.gene_ids))
