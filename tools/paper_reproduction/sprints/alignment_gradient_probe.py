"""Probe AdaPert alignment-target diversity and loss-gradient scale on frozen FIT rows.

This is a conditional gradient diagnostic of two saved GAT checkpoints. It performs
no optimizer step, buffer update, validation/test selection, or checkpoint mutation.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from tools.paper_reproduction.native_data import save_json, sha
from tools.paper_reproduction.selector_experiment.diagnostics import load_parent
from tools.paper_reproduction.v1_fidelity.data import prepare
from tools.paper_reproduction.v1_fidelity.model import normalized_square_distance

SAMPLE_SEED = 424242
NOISE_SEED = 20260926
SAMPLE_ROWS = 256


def choose_rows(
    nodes: torch.Tensor, ctrl_id: int, count: int = SAMPLE_ROWS
) -> torch.Tensor:
    """Choose a fixed response-independent treated-cell sample and preserve row IDs."""
    treated = torch.nonzero(nodes != ctrl_id, as_tuple=False).flatten()
    if len(treated) < count:
        raise ValueError("Not enough treated FIT rows")
    generator = torch.Generator().manual_seed(SAMPLE_SEED)
    order = torch.randperm(len(treated), generator=generator)[:count]
    return treated[order].sort().values


def geometry(values: torch.Tensor) -> dict[str, float | int]:
    """Summarize row diversity with stable rank and cosine geometry."""
    values = values.detach().double()
    centered = values - values.mean(0, keepdim=True)
    gram = centered @ centered.T
    eigen = torch.linalg.eigvalsh(gram).clamp_min(0)
    largest = float(eigen.max())
    stable_rank = float(eigen.sum() / largest) if largest > 1e-24 else 0.0
    normalized = F.normalize(values, dim=-1)
    similarity = normalized @ normalized.T
    mask = ~torch.eye(len(values), dtype=torch.bool, device=values.device)
    off = similarity[mask]
    norms = values.norm(dim=-1)
    return {
        "rows": len(values),
        "dimensions": values.shape[1],
        "centered_stable_rank": stable_rank,
        "centered_RMS": float(centered.square().mean().sqrt()),
        "row_norm_mean": float(norms.mean()),
        "row_norm_std": float(norms.std(unbiased=False)),
        "offdiag_cosine_mean": float(off.mean()),
        "offdiag_cosine_std": float(off.std(unbiased=False)),
    }


def parameter_group(name: str) -> str:
    """Map each trainable tensor to the mechanism that consumes its gradient."""
    if name.startswith("structural."):
        return "structural"
    if name.startswith(
        ("semantic_projection.", "score_node.", "score_query.", "score_output.")
    ):
        return "selector"
    if name.startswith(("basal.", "decoder.")):
        return "predictor"
    if name.startswith("response_projection."):
        return "response_projection"
    raise ValueError(f"Unclassified parameter: {name}")


def fixed_gumbel(rows: int, nodes: int, device: torch.device) -> torch.Tensor:
    """Generate one reproducible selector-noise tensor without touching model RNG."""
    generator = torch.Generator(device=device).manual_seed(NOISE_SEED)
    uniform = torch.rand((rows, nodes), generator=generator, device=device).clamp(
        1e-7, 1 - 1e-7
    )
    return -torch.log(-torch.log(uniform))


def fixed_permutation(size: int, device: torch.device) -> torch.Tensor:
    """Return one deterministic derangement for target-shuffle diagnostics."""
    generator = torch.Generator().manual_seed(271828)
    permutation = torch.randperm(size, generator=generator)
    identity = torch.arange(size)
    for _ in range(size):
        if not bool((permutation == identity).any()):
            return permutation.to(device)
        permutation = permutation.roll(1)
    raise RuntimeError("Could not construct a derangement")


def gradient_map(
    term: torch.Tensor,
    named: list[tuple[str, torch.nn.Parameter]],
    retain: bool,
) -> dict[str, torch.Tensor | None]:
    """Differentiate one scalar term without writing parameter .grad buffers."""
    gradients = torch.autograd.grad(
        term,
        [parameter for _, parameter in named],
        retain_graph=retain,
        allow_unused=True,
    )
    return {
        name: gradient for (name, _), gradient in zip(named, gradients, strict=True)
    }


def gradient_summary(
    named: list[tuple[str, torch.nn.Parameter]],
    gradients: dict[str, torch.Tensor | None],
) -> dict[str, dict[str, float]]:
    """Report groupwise gradient and relative-gradient norms."""
    result: dict[str, dict[str, float]] = {}
    for group in ("structural", "selector", "predictor", "response_projection"):
        grad_sq = 0.0
        param_sq = 0.0
        for name, parameter in named:
            if parameter_group(name) != group:
                continue
            param_sq += float(parameter.detach().double().square().sum())
            gradient = gradients[name]
            if gradient is not None:
                grad_sq += float(gradient.detach().double().square().sum())
        grad_norm = math.sqrt(grad_sq)
        param_norm = math.sqrt(param_sq)
        result[group] = {
            "gradient_L2": grad_norm,
            "parameter_L2": param_norm,
            "gradient_over_parameter": grad_norm / max(param_norm, 1e-30),
        }
    return result


def combine_gradients(
    left: dict[str, torch.Tensor | None],
    right: dict[str, torch.Tensor | None],
    left_scale: float = 1.0,
    right_scale: float = 1.0,
) -> dict[str, torch.Tensor | None]:
    """Combine two term gradients exactly for vector-norm and cosine diagnostics."""
    result: dict[str, torch.Tensor | None] = {}
    for name in left:
        a, b = left[name], right[name]
        if a is None and b is None:
            result[name] = None
        elif a is None:
            result[name] = b * right_scale
        elif b is None:
            result[name] = a * left_scale
        else:
            result[name] = a * left_scale + b * right_scale
    return result


def group_cosine(
    named: list[tuple[str, torch.nn.Parameter]],
    first: dict[str, torch.Tensor | None],
    second: dict[str, torch.Tensor | None],
) -> dict[str, float | None]:
    """Compute cosine between two full group gradients without flattening them."""
    output: dict[str, float | None] = {}
    for group in ("structural", "selector", "predictor", "response_projection"):
        dot = left_sq = right_sq = 0.0
        for name, _ in named:
            if parameter_group(name) != group:
                continue
            left, right = first[name], second[name]
            if left is not None:
                left_sq += float(left.detach().double().square().sum())
            if right is not None:
                right_sq += float(right.detach().double().square().sum())
            if left is not None and right is not None:
                dot += float((left.detach().double() * right.detach().double()).sum())
        denom = math.sqrt(left_sq * right_sq)
        output[group] = dot / denom if denom > 0 else None
    return output


def historical_row(parent: Path, epoch: int) -> dict[str, Any] | None:
    """Read the persisted training row for context without using it for selection."""
    state = torch.load(parent / "last.pt", map_location="cpu", weights_only=False)
    return next(
        (row for row in state.get("history", []) if row["epoch"] == epoch),
        None,
    )


def probe_checkpoint(
    data: dict[str, Any],
    parent: Path,
    checkpoint: Path,
    rows: torch.Tensor,
) -> dict[str, Any]:
    """Measure target/context geometry and term gradients with all state frozen."""
    digest = sha(checkpoint)
    model, saved = load_parent(checkpoint, data)
    model.eval()
    before = {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }
    train = data["datasets"]["train"]
    device = torch.device("cuda")
    ids = train["node"][rows].to(device)
    controls = train["controls"][train["control_index"][rows]].to(device)
    truth = train["x"][rows].to(device)
    deg = data["deg"][ids.cpu()].to(device)
    noise = fixed_gumbel(len(rows), data["metadata"]["graph_nodes"], device)

    nodes = model.node_states()
    fields = model.components(
        ids,
        nodes,
        noise=noise,
        force_noise=True,
    )
    prediction = model.decode(controls, fields["context"])
    masked = (truth - controls) * deg
    target = model.response_projection(masked)
    valid = deg.any(-1)
    reconstruction = (prediction - truth).square().sum(-1).mean()
    nondeg = (
        (
            F.huber_loss(
                prediction - controls,
                torch.zeros_like(prediction),
                delta=data["huber_delta"],
                reduction="none",
            )
            * (~deg)
        )
        .sum(-1)
        .mean()
    )
    align_rows = normalized_square_distance(fields["context"], target)
    alignment = (align_rows * valid).sum() / valid.sum().clamp_min(1)
    target_permutation = fixed_permutation(len(rows), device)
    permuted_target = target[target_permutation]
    permuted_alignment = (
        normalized_square_distance(fields["context"], permuted_target) * valid
    ).sum() / valid.sum().clamp_min(1)
    same_perturbation_fraction = float((ids == ids[target_permutation]).float().mean())

    reference_loss, _ = model.loss(
        prediction, truth, controls, deg, fields, data["huber_delta"]
    )
    reconstructed = (
        reconstruction
        + model.config.lambda_non * nondeg
        + model.config.lambda_align * alignment
    )
    torch.testing.assert_close(reference_loss, reconstructed, rtol=1e-6, atol=1e-6)
    named = list(model.named_parameters())
    recon_grad = gradient_map(reconstruction, named, retain=True)
    non_grad = gradient_map(
        model.config.lambda_non * nondeg,
        named,
        retain=True,
    )
    align_grad = gradient_map(
        model.config.lambda_align * alignment,
        named,
        retain=False,
    )
    aux_grad = combine_gradients(non_grad, align_grad)
    recon_mean_grad = {
        name: None if grad is None else grad / truth.shape[1]
        for name, grad in recon_grad.items()
    }

    hard = fields["gates"].detach() > 0
    weighted_aux = (
        model.config.lambda_non * nondeg + model.config.lambda_align * alignment
    )
    with torch.no_grad():
        zero_target = model.response_projection(torch.zeros_like(masked))
        bias_alignment = normalized_square_distance(target, zero_target).mean()
    report = {
        "model_loss_recomposition_absolute_error": float(
            (reference_loss - reconstructed).detach().abs()
        ),
        "target_vs_zero_input_projection_normalized_distance": float(bias_alignment),
        "checkpoint_sha256": digest,
        "checkpoint_epoch": saved["epoch"],
        "sample_rows": rows.tolist(),
        "sample_unique_perturbations": int(torch.unique(ids).numel()),
        "sample_valid_alignment_fraction": float(valid.float().mean()),
        "permuted_target_same_perturbation_fraction": same_perturbation_fraction,
        "inference": (
            "eval-mode BatchNorm/dropout with fixed forced Gumbel selector noise"
        ),
        "loss_values": {
            "reconstruction_gene_sum": float(reconstruction.detach()),
            "reconstruction_per_gene_MSE": float(
                reconstruction.detach() / truth.shape[1]
            ),
            "nonDEG_Huber_sum": float(nondeg.detach()),
            "weighted_nonDEG": float((model.config.lambda_non * nondeg).detach()),
            "response_alignment": float(alignment.detach()),
            "weighted_alignment": float(
                (model.config.lambda_align * alignment).detach()
            ),
            "permuted_response_alignment": float(permuted_alignment.detach()),
            "weighted_aux_over_reconstruction_sum": float(
                weighted_aux.detach() / reconstruction.detach()
            ),
            "weighted_aux_over_reconstruction_mean": float(
                weighted_aux.detach() / (reconstruction.detach() / truth.shape[1])
            ),
        },
        "geometry": {
            "raw_masked_response": geometry(masked),
            "projected_target": geometry(target),
            "normalized_projected_target": geometry(F.normalize(target, dim=-1)),
            "context": geometry(fields["context"]),
            "normalized_context": geometry(F.normalize(fields["context"], dim=-1)),
        },
        "selector": {
            "unique_hard_supports": int(torch.unique(hard, dim=0).shape[0]),
            "selected_count_min": int(hard.sum(-1).min()),
            "selected_count_max": int(hard.sum(-1).max()),
            "selected_count_mean": float(hard.sum(-1).float().mean()),
        },
        "gradients": {
            "reconstruction_gene_sum": gradient_summary(named, recon_grad),
            "reconstruction_gene_mean_arithmetic": gradient_summary(
                named, recon_mean_grad
            ),
            "weighted_nonDEG": gradient_summary(named, non_grad),
            "weighted_alignment": gradient_summary(named, align_grad),
            "weighted_auxiliary_combined": gradient_summary(named, aux_grad),
            "cosine_reconstruction_sum_vs_auxiliary": group_cosine(
                named, recon_grad, aux_grad
            ),
            "cosine_reconstruction_mean_vs_auxiliary": group_cosine(
                named, recon_mean_grad, aux_grad
            ),
        },
        "historical_training_row": historical_row(parent, saved["epoch"]),
    }
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError(
            "autograd.grad unexpectedly wrote a parameter gradient buffer"
        )
    for name, value in model.state_dict().items():
        if not torch.equal(value.detach().cpu(), before[name]):
            raise RuntimeError(f"Model state changed during gradient probe: {name}")
    if sha(checkpoint) != digest:
        raise RuntimeError("Source checkpoint changed")
    report["all_parameters_and_buffers_unchanged"] = True
    return report


def main() -> None:
    """Run one bounded FIT-only gradient probe over best and terminal GAT states."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Authorized L4 is required")
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    data = prepare(args.root, args.out)
    ctrl_id = len(data["names"]) - 1
    rows = choose_rows(data["datasets"]["train"]["node"], ctrl_id)
    protocol = {
        "question": (
            "Does the trainable alignment target preserve distinct FIT responses "
            "and send material gradients to the selector?"
        ),
        "split": "FIT only",
        "sample": (
            f"{SAMPLE_ROWS} treated cell rows chosen without response access; "
            f"seed {SAMPLE_SEED}"
        ),
        "row_ids": rows.tolist(),
        "checkpoints": [
            "v2_gat_control/best.pt",
            "v2_gat_control/last.pt",
        ],
        "selector_noise_seed": NOISE_SEED,
        "normalization_mode": "eval",
        "training_updates": 0,
        "buffer_updates": 0,
        "validation_evaluated": False,
        "test_evaluated": False,
        "gene_mean_is_arithmetic_gradient_rescaling_only": True,
        "script_sha256": sha(Path(__file__)),
    }
    save_json(args.out / "protocol.json", protocol)
    parent = args.root / "v1_fidelity/36266994314/v2_gat_control"
    for name in ("best.pt", "last.pt"):
        result = probe_checkpoint(data, parent, parent / name, rows)
        save_json(
            args.out / f"{Path(name).stem}.json",
            result,
        )
        print(
            "ALIGNMENT_GRADIENT_PROBE",
            name,
            json.dumps(result),
            flush=True,
        )
        torch.cuda.empty_cache()
    save_json(
        args.out / "completed.json",
        {
            "completed": True,
            "seconds": time.monotonic() - started,
            "training_updates": 0,
            "validation_evaluated": False,
            "test_evaluated": False,
            "RICO_target_passed": False,
        },
    )


if __name__ == "__main__":
    main()
