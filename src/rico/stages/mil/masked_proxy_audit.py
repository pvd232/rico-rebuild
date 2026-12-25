"""Frozen-checkpoint cohort gradients for the masked-proxy reliability experiment."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Literal, cast

import torch
from pydantic import Field
from torch import Tensor
from torch.nn import functional as F
from viper.config import DiagnosticConfig
from viper.stages import StageContext, diagnostic

from rico.domain.mil.config import ResponseProxy
from rico.domain.mil.fit_folds import SEEDS, fold_partition
from rico.domain.mil.inference import prepare
from rico.domain.mil.inputs import load_response_data, read_manifest
from rico.domain.mil.learned_identity import (
    GFeatures,
    LearnedIdentity,
    identity_view,
    masked_proxy_squared_error,
    normalize_fit,
)
from rico.domain.mil.model import restore_selected_model
from rico.domain.mil.serialization import file_sha256, load_tensor_file
from rico.domain.mil.settings import PredictorUpdates
from rico.domain.mil.training import (
    FIT_MASK_OFFSET,
    PREDICTOR_NOISE_SEED,
    PREDICTOR_ORDER_OFFSET,
    objective_inputs,
    predictor_noise_std,
)
from rico.loss.mil.objective import compute_objective


class GradientAuditConfig(DiagnosticConfig):
    """Audit one historical selected control without any optimizer operation."""

    fold: Literal[0, 1, 2]
    seed: Literal[123464, 123465, 123466]
    checkpoint_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    device: Literal["cpu", "cuda"] = "cpu"
    scope: Literal["proxy", "full"] = "proxy"


def cohort_terms(
    value: Tensor, cohort: Tensor, prefix: str, *, weight: Tensor | None = None
) -> tuple[dict[str, Tensor], dict[str, int]]:
    """Use the production all-query reduction denominator, not cohort count."""
    if value.ndim != 1 or value.shape != cohort.shape:
        raise ValueError("Query/cohort axes differ")
    if weight is not None:
        value = value * weight
    terms = {
        f"{prefix}_published": 0.1 * value[cohort].sum() / len(value),
        f"{prefix}_extra": 0.1 * value[~cohort].sum() / len(value),
    }
    return terms, {
        f"{prefix}_published": int(cohort.sum()),
        f"{prefix}_extra": int((~cohort).sum()),
    }


def group_gradients(
    terms: dict[str, Tensor], groups: dict[str, tuple[Tensor, ...]]
) -> dict[str, dict[str, Tensor]]:
    """Differentiate each scalar on the same graph, preserving unused zeros."""
    groups = {
        name: tuple(p for p in group if p.requires_grad)
        for name, group in groups.items()
    }
    if any(not group for group in groups.values()):
        raise ValueError("Shared gradient parameter group is empty")
    params = tuple(p for group in groups.values() for p in group)
    output: dict[str, dict[str, Tensor]] = {}
    for name, loss in terms.items():
        gradients = torch.autograd.grad(
            loss, params, allow_unused=True, retain_graph=True
        )
        i = 0
        output[name] = {}
        for group, members in groups.items():
            pieces = gradients[i : i + len(members)]
            output[name][group] = torch.cat(
                [
                    (torch.zeros_like(p) if g is None else g.detach()).flatten().cpu()
                    for p, g in zip(members, pieces, strict=True)
                ]
            )
            i += len(members)
    return output


def cosine(a: Tensor, b: Tensor) -> float | None:
    denominator = float(a.norm() * b.norm())
    return float(torch.dot(a, b)) / denominator if denominator else None


def summarize_gradients(
    terms: dict[str, Tensor],
    gradient: dict[str, dict[str, Tensor]],
    counts: dict[str, int],
    denominators: dict[str, int],
) -> dict[str, Any]:
    """Separate actual vector contributions, cohort means and gradient alignment."""
    report: dict[str, Any] = {}
    for group in next(iter(gradient.values())):
        g = {name: values[group] for name, values in gradient.items()}
        norms = {name: float(v.norm()) for name, v in g.items()}
        mean = {
            name: (norms[name] * denominators[name] / count if count else None)
            for name, count in counts.items()
        }
        sums: dict[str, Tensor] = {}
        interactions = {}
        for prefix in ("direct", "proxy", "weighted_proxy"):
            a, b = f"{prefix}_published", f"{prefix}_extra"
            if a not in g:
                continue
            sums[prefix] = g[a] + g[b]
            interactions[prefix] = cosine(g[a], g[b])
        comparisons: dict[str, Any] = dict(
            cohort_cosines=interactions,
            sum_norms={k: float(v.norm()) for k, v in sums.items()},
        )
        if "existing" in g:
            comparisons["existing_norm"] = norms["existing"]
            comparisons["relative_to_existing"] = {
                k: float(v.norm()) / norms["existing"] if norms["existing"] else None
                for k, v in sums.items()
            }
            comparisons["cosine_to_existing"] = {
                k: cosine(v, g["existing"]) for k, v in sums.items()
            }
        comparisons["proxy_weighted_cosine"] = cosine(
            sums["proxy"], sums["weighted_proxy"]
        )
        report[group] = dict(
            contribution_norms=norms, cohort_mean_norms=mean, **comparisons
        )
    return dict(
        loss_contributions={name: float(loss.detach()) for name, loss in terms.items()},
        cohorts=counts,
        groups=report,
    )


def audit_draw(n: int, seed: int, epoch: int, device: str) -> tuple[Tensor, Tensor]:
    """First batch/hidden set from the production seeded draw on this device."""
    rows = torch.randperm(
        n,
        device=device,
        generator=torch.Generator(device=device).manual_seed(
            seed + PREDICTOR_ORDER_OFFSET + epoch
        ),
    )[:128]
    hidden = torch.zeros(n, device=device, dtype=torch.bool)
    hidden[rows] = True
    pool = torch.where(~hidden)[0]
    order = torch.randperm(
        len(pool),
        device=device,
        generator=torch.Generator(device=device).manual_seed(
            seed + FIT_MASK_OFFSET + epoch
        ),
    )
    count = max(len(rows), math.ceil(ResponseProxy().hidden_fraction * n))
    hidden[pool[order[: count - len(rows)]]] = True
    return rows, hidden


def proxy_terms(
    similarity: Tensor,
    roots: Tensor,
    values: Tensor,
    rows: Tensor,
    hidden: Tensor,
    cohort: Tensor,
    reliability: Tensor,
) -> tuple[dict[str, Tensor], dict[str, int]]:
    squared, power = masked_proxy_squared_error(similarity, roots, values, rows, hidden)
    error = squared.mean(1) / power
    current, counts = cohort_terms(error, cohort[rows], "proxy")
    weighted, weighted_counts = cohort_terms(
        error, cohort[rows], "weighted_proxy", weight=reliability[rows]
    )
    return {**current, **weighted}, {**counts, **weighted_counts}


def proxy_only(
    saved: dict[str, Any],
    features: GFeatures,
    cohort: Tensor,
    config: GradientAuditConfig,
) -> dict[str, Any]:
    """Exact FIT-row geometry restriction: only query and FIT donor rows are needed."""
    n = len(cohort)
    fit = torch.arange(n, device=config.device)
    projection = saved["model"]["learned_identity.projection"]
    identity = LearnedIdentity(
        features["annotations"],
        fit,
        projection,
        saved["dependency"]["keys"].shape[1],
        5000,
    )
    z = identity()
    # proxy_similarity standardizes learned identity a second time over FIT roots;
    # only FIT rows participate in this loss, so the unused global graph is not materialized.
    u = F.normalize(normalize_fit(z[fit], fit), dim=1)
    similarity = u @ u.T
    state = saved["dependency"]
    values, reliability = state["graph_values"], state["reliability"]
    if values.shape != (n, 64) or reliability.shape != (n,):
        raise ValueError("Checkpoint FIT axes differ")
    rows, hidden = audit_draw(n, config.seed, int(saved["epoch"]), config.device)
    terms, counts = proxy_terms(
        similarity, fit, values, rows, hidden, cohort, reliability
    )
    gradient = group_gradients(terms, {"learned_identity": (identity.projection,)})
    report = summarize_gradients(
        terms, gradient, counts, dict.fromkeys(counts, len(rows))
    )
    report["query_graph_gradients"] = (
        "Exactly disconnected from masked-proxy objective; direct and main objective unavailable in proxy-only audit"
    )
    return report | {
        "draw_sha256": hashlib.sha256(
            rows.cpu().numpy().tobytes() + hidden.cpu().numpy().tobytes()
        ).hexdigest(),
        "batch_count": len(rows),
    }


def full_audit(
    context: StageContext[GradientAuditConfig],
    saved: dict[str, Any],
    features: GFeatures,
    cohort: Tensor,
) -> dict[str, Any]:
    """Measure direct, masked-proxy and remaining objective on one shared graph."""
    config = context.config
    data = load_response_data(
        context.input_file("response_data"),
        read_manifest(context.input_file("manifest")),
        device=config.device,
    )
    if data.fit_fold != config.fold:
        raise ValueError("Full audit fold differs")
    model, env = restore_selected_model(data, saved, features)
    if (
        model.learned_identity is None
        or model.shared_decoder.activity_gain.count_nonzero()
    ):
        raise ValueError("Expected exact locked-zero learned G control")
    model.train()
    rows, hidden = audit_draw(
        len(cohort), config.seed, int(saved["epoch"]), config.device
    )
    torch.manual_seed(PREDICTOR_NOISE_SEED + int(saved["epoch"]))
    if config.device == "cuda":
        torch.cuda.manual_seed(PREDICTOR_NOISE_SEED + int(saved["epoch"]))
    settings = PredictorUpdates()
    with model.core.reuse_evidence():
        view = identity_view(model.learned_identity, env)
        assert view.similarity is not None
        batch, _ = objective_inputs(
            data,
            model,
            env,
            rows,
            prepare(env.episodes, env.episodes.roots["fit"][rows], hidden),
            hidden,
            settings,
            family_noise_std=predictor_noise_std(model, env),
            view=view,
        )
        direct = (
            (
                batch.full_queries @ model.learned_identity.reconstruction
                - batch.reconstruction_target
            )
            .square()
            .mean(1)
        )
        terms, counts = cohort_terms(direct, cohort, "direct")
        proxy, proxy_counts = proxy_terms(
            view.similarity,
            env.episodes.roots["fit"],
            env.episodes.values,
            rows,
            hidden,
            cohort,
            env.fit["reliability"],
        )
        terms.update(proxy)
        result = compute_objective(
            batch,
            direct_head=model.learned_identity.reconstruction,
            proxy_penalty=(proxy["proxy_published"] + proxy["proxy_extra"]) / 0.1,
        )
        terms["existing"] = torch.stack(
            [
                value
                for name, value in result.terms.items()
                if name not in ("reconstruction", "masked_proxy")
            ]
        ).sum()
    group: dict[str, tuple[Tensor, ...]] = {
        "learned_identity": (model.learned_identity.projection,),
        "query": tuple(model.core.student.parameters()),
        "graph": tuple(
            p
            for name, p in model.core.named_parameters()
            if not name.startswith("student.")
        ),
    }
    gradient = group_gradients(terms, group)
    denominators = {
        **dict.fromkeys(counts, len(cohort)),
        **dict.fromkeys(proxy_counts, len(rows)),
    }
    report = summarize_gradients(terms, gradient, counts | proxy_counts, denominators)
    return report | {
        "draw_sha256": hashlib.sha256(
            rows.cpu().numpy().tobytes() + hidden.cpu().numpy().tobytes()
        ).hexdigest(),
        "batch_count": len(rows),
    }


@diagnostic(config=GradientAuditConfig)
def gradient_audit(context: StageContext[GradientAuditConfig]) -> None:
    config = context.config
    if config.seed not in SEEDS:
        raise ValueError("Unregistered seed")
    axis = json.loads(context.input_file("axis").read_text())
    published = set(json.loads(context.input_file("membership").read_text())["fit"])
    partition = fold_partition(axis, config.fold)
    cohort = torch.as_tensor(
        [name in published for name in partition["fit"]], device=config.device
    )
    sources = json.loads(context.input_file("source_receipt").read_text())
    expected_inputs = {"model", "features", "manifest"} | (
        {"response_data"} if config.scope == "full" else set()
    )
    if set(sources) != expected_inputs or any(
        file_sha256(context.input_file(name)) != ref["sha256"]
        for name, ref in sources.items()
    ):
        raise ValueError("Verified historical diagnostic inputs differ")
    saved = load_tensor_file(
        context.input_file("model"),
        device=config.device,
        expected_sha256=config.checkpoint_sha256,
    )
    if (
        saved["seed"] != config.seed
        or saved["input_manifest_sha256"] != file_sha256(context.input_file("manifest"))
        or saved["architecture"]["identity_encoder"] != "learned_g"
        or saved["architecture"]["program_enabled"]
    ):
        raise ValueError("Frozen control identity differs")
    manifest = read_manifest(context.input_file("manifest"))
    if (
        manifest["scope"].get("fit_fold") != config.fold
        or manifest["scope"].get("original_tune_hold_outcomes_access") is not False
    ):
        raise ValueError("Audit is not FIT-only")
    features = cast(
        GFeatures,
        load_tensor_file(context.input_file("features"), device=config.device),
    )
    result = (
        proxy_only(saved, features, cohort, config)
        if config.scope == "proxy"
        else full_audit(context, saved, features, cohort)
    )
    result.update(
        fold=config.fold,
        seed=config.seed,
        selected_epoch=saved["epoch"],
        checkpoint_sha256=config.checkpoint_sha256,
        device=config.device,
        scope=config.scope,
        original_tune_hold_access=False,
        no_optimizer_step=True,
        input_sources=sources,
    )
    context.outputs["report"].write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
