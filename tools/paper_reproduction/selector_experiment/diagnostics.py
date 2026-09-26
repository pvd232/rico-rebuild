"""Read-only selector counterfactuals; stochastic noise is not semantic evidence.

Prediction generation takes no response labels. Metric calculation is a separate
operation on a declared split. Monte Carlo averages decoder outputs, using the
same noise per draw across queries. Native global and batch controls stay named.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from tools.paper_reproduction.native_data import save_json, sha
from tools.paper_reproduction.selector_experiment.model import (
    SelectorModel,
    draw_gumbel,
)
from tools.paper_reproduction.v1_fidelity.model import ModelConfig

PARENT_SHA = "cae528159da70bfe5101ab98821a82c1d6906cb4dddd55864fe80f2dd84aa1fe"
PRIMARY = "global_control_gene_PD"


class Predictor(Protocol):
    """Input-only prediction interface, including label-free nonlinear test fixtures."""

    def eval(self) -> "Predictor":
        """Disable training-only normalization and dropout."""
        ...

    def node_states(self) -> torch.Tensor:
        """Return the static graph representation."""
        ...

    def components(
        self,
        ids: torch.Tensor,
        nodes: torch.Tensor,
        noise: torch.Tensor | None = None,
        force_noise: bool = False,
        pooling: str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Map target identity and declared noise to predictor context."""
        ...

    def decode(self, control: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Generate expression without target-label access."""
        ...


def matrix_report(x: torch.Tensor) -> dict[str, Any]:
    """Describe variation without mistaking equal cardinalities for equal vectors."""
    x = x.detach().double()
    centered = x - x.mean(0, keepdim=True)
    singular = torch.linalg.svdvals(centered)
    top = singular.square().max()
    rank = float(singular.square().sum() / top) if float(top) > 1e-24 else 0.0
    return {
        "unique_rows": int(torch.unique(x, dim=0).shape[0]),
        "max_difference_from_first": float((x - x[:1]).abs().max()),
        "centered_RMS": float(centered.square().mean().sqrt()),
        "centered_stable_rank": rank,
    }


@torch.no_grad()
def conditioning_report(
    model: SelectorModel, ids: torch.Tensor, control: torch.Tensor
) -> dict[str, Any]:
    """Trace score to probability to actual support, context and fixed-control output."""
    model.eval()
    nodes = model.node_states()
    ids = ids.to(nodes.device)
    fields = model.components(ids, nodes)
    baseline = control.to(nodes.device).reshape(1, -1).expand(len(ids), -1)
    predictions = model.decode(baseline, fields["context"])
    context = fields["context"]
    active = fields["gates"] > 0
    count = active.sum(-1)
    report = {
        "queries": len(ids),
        "nodes": len(nodes),
        "unique_selected_sets": int(torch.unique(active, dim=0).shape[0]),
        "selected_count_min": int(count.min()),
        "selected_count_max": int(count.max()),
        "selected_count_mean": float(count.float().mean()),
        "empty_fraction": float((count == 0).float().mean()),
        "scores": matrix_report(fields["scores"]),
        "probabilities": matrix_report(fields["probability"]),
        "contexts": matrix_report(context),
        "fixed_control_predictions": matrix_report(predictions),
        "context_shuffle_prediction_RMS": float(
            (predictions - predictions.roll(1, 0)).square().mean().sqrt()
        ),
        "nonzero_semantic_rows": int((model.semantics[ids].norm(dim=1) > 0).sum()),
        "pool_mass_max_error": float((fields["weights"].sum(-1) - count).abs().max()),
        "probability_threshold_margin_min": float(
            (fields["probability"] - model.threshold).abs().min()
        ),
    }
    return report


def query_groups(
    dataset: dict[str, torch.Tensor], ctrl_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return only predictor inputs and aggregation weights; no expression targets."""
    valid = dataset["group_node"] != ctrl_id
    ids = dataset["group_node"][valid].to(device)
    control = dataset["controls"][dataset["group_control"][valid]].to(device)
    counts = dataset["group_count"][valid].to(device).double()
    unique, inverse = torch.unique(ids, sorted=True, return_inverse=True)
    return valid, unique, inverse, control, counts


def reduce_groups(
    values: torch.Tensor, inverse: torch.Tensor, counts: torch.Tensor, size: int
) -> torch.Tensor:
    """Average control-batch groups with the original observed cell multiplicities."""
    sums = torch.zeros(size, values.shape[1], device=values.device, dtype=torch.float64)
    sums.index_add_(0, inverse, values.double() * counts[:, None])
    denominator = torch.zeros(size, device=values.device, dtype=torch.float64)
    denominator.index_add_(0, inverse, counts)
    return sums / denominator[:, None]


def decode_groups(
    model: Predictor,
    control: torch.Tensor,
    context: torch.Tensor,
    inverse: torch.Tensor,
) -> torch.Tensor:
    """Bound decoder memory while retaining one context per perturbation identity."""
    predictions = []
    for start in range(0, len(control), 64):
        rows = slice(start, start + 64)
        predictions.append(model.decode(control[rows], context[inverse[rows]]).double())
    return torch.cat(predictions)


def row_correlations(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pearson over all expression genes, assigning zero to a constant response."""
    x = x.double() - x.double().mean(1, keepdim=True)
    y = y.double() - y.double().mean(1, keepdim=True)
    return (x * y).sum(1) / (x.norm(dim=1) * y.norm(dim=1)).clamp_min(1e-30)


@torch.no_grad()
def score_predictions(
    predictions: torch.Tensor,
    dataset: dict[str, torch.Tensor],
    global_control: torch.Tensor,
    ctrl_id: int,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Score a fixed prediction without changing it or consulting another split."""
    device = predictions.device
    valid, unique, inverse, control, counts = query_groups(dataset, ctrl_id, device)
    truth = reduce_groups(
        dataset["group_truth"][valid].to(device), inverse, counts, len(unique)
    )
    matched = reduce_groups(control, inverse, counts, len(unique))
    metrics, rows = {}, {}
    for label, baseline in [
        ("global_control", global_control.to(device).double()[None]),
        ("batch_matched", matched),
    ]:
        scores = row_correlations(predictions - baseline, truth - baseline)
        if not bool(torch.isfinite(scores).all()):
            raise ValueError("Nonfinite gene Pearson Delta")
        key = label + "_gene_PD"
        metrics[key] = float(scores.mean())
        rows[key] = scores.cpu().numpy()
    return metrics, rows


@torch.no_grad()
def predict(
    model: Predictor,
    dataset: dict[str, torch.Tensor],
    ctrl_id: int,
    draws: int = 0,
    seed: int = 20260926,
    shuffle: bool = False,
    pooling: str | None = None,
    keep_prefixes: bool = False,
) -> tuple[dict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Average predictions, NOT contexts, for fixed deterministic or MC inference.

    One shared noise vector per draw is broadcast to every query. This preserves
    each query's marginal Gumbel distribution while coupling query comparisons.
    A separate generator never advances training RNG. Prefix16 and64 are nested.
    """
    model.eval()
    nodes = model.node_states()
    _, unique, inverse, control, counts = query_groups(dataset, ctrl_id, nodes.device)
    query_ids = unique.roll(1) if shuffle else unique
    generator = torch.Generator(device=nodes.device)
    generator.manual_seed(seed)
    running, snapshots, context_running = None, {}, None
    for index in range(max(1, draws)):
        noise = draw_gumbel((1, len(nodes)), nodes, generator) if draws else None
        fields = model.components(
            query_ids, nodes, noise=noise, force_noise=draws > 0, pooling=pooling
        )
        decoded = decode_groups(model, control, fields["context"], inverse)
        running = decoded if running is None else running + decoded
        context_running = (
            fields["context"].double()
            if context_running is None
            else context_running + fields["context"].double()
        )
        number = index + 1
        if number == max(1, draws) or (keep_prefixes and number == 16):
            snapshots[number] = reduce_groups(
                running / number, inverse, counts, len(unique)
            )
    assert context_running is not None
    return snapshots, unique, context_running / max(1, draws)


@torch.no_grad()
def evaluate(
    model: SelectorModel, data: dict[str, Any], split: str
) -> tuple[dict[str, float], torch.Tensor, torch.Tensor, dict[str, np.ndarray]]:
    """Deterministic primary selection; no Monte Carlo or alternate metric selection."""
    predictions, ids, _ = predict(
        model, data["datasets"][split], len(data["names"]) - 1
    )
    metrics, rows = score_predictions(
        predictions[1],
        data["datasets"][split],
        data["global_control"],
        len(data["names"]) - 1,
    )
    return metrics, predictions[1], ids, rows


def expected_source_digest(manifest: dict[str, str], relative: Path) -> str:
    """Resolve one canonical source role across absolute or relative receipt paths."""
    key = relative.as_posix()
    matches = [
        digest
        for name, digest in manifest.items()
        if Path(name).as_posix() == key or Path(name).as_posix().endswith("/" + key)
    ]
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous parent model source role")
    return matches[0]


def load_parent(
    checkpoint: Path, data: dict[str, Any]
) -> tuple[SelectorModel, dict[str, Any]]:
    """Restore only saved model tensors; never mutate parent checkpoint or optimizer."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    parent_source = Path("tools/paper_reproduction/v1_fidelity/model.py")
    expected = expected_source_digest(
        state["provenance"]["source_sha256"], parent_source
    )
    if sha(parent_source) != expected:
        raise ValueError("Parent model source changed")
    if state["provenance"]["input_source_sha256"] != data["metadata"]["source_sha256"]:
        raise ValueError("Parent input sources changed")
    if (
        state["provenance"]["GenePT_sha256"]
        != data["metadata"]["semantics"]["archive_sha256"]
    ):
        raise ValueError("Parent semantic source changed")
    config = ModelConfig(**state["config"]["model"])
    model = SelectorModel(
        data["edge"].cuda(),
        data["metadata"]["graph_nodes"],
        data["semantics"].cuda(),
        len(data["metadata"]["genes"]),
        config,
        "hard_deterministic",
        1,
    ).cuda()
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, state


@torch.no_grad()
def frozen_replay(data: dict[str, Any], parent: Path, output: Path) -> None:  # noqa: C901
    """Evaluate preregistered counterfactuals on VALIDATION only for both parent arms."""
    output.mkdir(parents=True, exist_ok=True)
    finished = output / "replay_complete.json"
    if finished.exists():
        receipt = json.loads(finished.read_text())
        for encoder, digest in receipt["parent_checkpoints"].items():
            if sha(parent / encoder / "best.pt") != digest:
                raise ValueError("Cannot reuse a replay after its parent changed")
        return
    reports = {}
    for encoder in ("equation6_mean", "v2_gat_control"):
        folder = parent / encoder
        if not (folder / "result.json").exists():
            raise RuntimeError("Parent experiment is not complete: " + encoder)
        path = folder / "best.pt"
        digest = sha(path)
        if encoder == "equation6_mean" and digest != PARENT_SHA:
            raise ValueError("The fixed collapsed checkpoint changed")
        model, saved = load_parent(path, data)
        metric, pred, ids, _ = evaluate(model, data, "val")
        error = max(abs(metric[k] - saved["validation"][k]) for k in metric)
        if error > 1e-6:
            raise ValueError(f"Parent validation score replay differs: {error}")
        report = {
            "checkpoint_sha256": digest,
            "checkpoint_epoch": saved["epoch"],
            "surface": "native_validation_only",
            "replay_PD_error": error,
            "deterministic_binary": metric,
            "conditioning": conditioning_report(model, ids, data["global_control"]),
            "counterfactuals_are_not_trained_models": True,
        }
        predictions: dict[str, Any] = {
            "perturbation_ids": ids.cpu().numpy(),
            "deterministic_binary": pred.cpu().numpy(),
        }
        mc_predictions = []
        for trial, seed in enumerate((20260926, 20260927)):
            values, _, context = predict(
                model,
                data["datasets"]["val"],
                len(data["names"]) - 1,
                draws=64,
                seed=seed,
                keep_prefixes=True,
            )
            for draws, estimate in values.items():
                label = f"MC_trial{trial}_draws{draws}"
                report[label], _ = score_predictions(
                    estimate,
                    data["datasets"]["val"],
                    data["global_control"],
                    len(data["names"]) - 1,
                )
                predictions[label] = estimate.cpu().numpy()
            fixed_input = {
                "group_node": ids.cpu(),
                "group_control": torch.zeros(len(ids), dtype=torch.long),
                "controls": data["global_control"][None].cpu(),
                "group_count": torch.ones(len(ids), dtype=torch.long),
            }
            fixed_predictions, _, _ = predict(
                model, fixed_input, len(data["names"]) - 1, draws=64, seed=seed
            )
            report[f"MC_trial{trial}_mean_context"] = matrix_report(context)
            report[f"MC_trial{trial}_mean_fixed_control_prediction"] = matrix_report(
                fixed_predictions[64]
            )
            mc_predictions.append(values[64])
        report["MC_repeat_prediction_RMS"] = float(
            (mc_predictions[0] - mc_predictions[1]).square().mean().sqrt()
        )
        weighted, _, _ = predict(
            model, data["datasets"]["val"], len(data["names"]) - 1, pooling="weighted"
        )
        report["deterministic_weighted_OOD"], _ = score_predictions(
            weighted[1],
            data["datasets"]["val"],
            data["global_control"],
            len(data["names"]) - 1,
        )
        predictions["deterministic_weighted_OOD"] = weighted[1].cpu().numpy()
        for mode, draws in (("binary", 0), ("binary", 64), ("weighted", 0)):
            shuffled, _, _ = predict(
                model,
                data["datasets"]["val"],
                len(data["names"]) - 1,
                draws=draws,
                seed=20260926,
                shuffle=True,
                pooling=mode,
            )
            report[f"shuffled_{mode}_draws{draws}"], _ = score_predictions(
                shuffled[max(1, draws)],
                data["datasets"]["val"],
                data["global_control"],
                len(data["names"]) - 1,
            )
        model.pooling = "weighted"
        report["weighted_conditioning_OOD"] = conditioning_report(
            model, ids, data["global_control"]
        )
        save_json(output / f"{encoder}.json", report)
        np.savez_compressed(
            output / f"{encoder}_validation_predictions.npz", **predictions
        )
        reports[encoder] = report
        print(
            "SELECTOR_REPLAY",
            encoder,
            metric,
            "MC64",
            report["MC_trial0_draws64"],
            flush=True,
        )
        del model, saved, pred, mc_predictions
        torch.cuda.empty_cache()
    save_json(
        finished,
        {
            "completed": True,
            "test_evaluated": False,
            "parent_checkpoints": {
                k: v["checkpoint_sha256"] for k, v in reports.items()
            },
        },
    )
