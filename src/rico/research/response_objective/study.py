"""Run the registered donor-key comparison with an epoch-by-epoch loss ledger.

This first stage trains only the shared Hopfield encoder; upstream supervised
Family64 and graph preprocessing remain fixed and are explicitly outside autograd.
The stored dataset includes TUNE truth for observation, never HOLD response truth.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from rico.domain.asymmetric_hopfield import REGIMES, TOPKS, views
from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.research.architecture_sweep.io import publish, read, sha, write
from rico.research.matched_identity.inputs import DATA_SHA, SEEDS
from rico.research.matched_identity.runner import corr64

from .objectives import (
    LossWeights,
    donor_reference,
    loss_terms,
    row_correlation,
    weighted_loss,
)
from .retrieval import calibrated_weights
from .tracing import EncoderTrace, derivative_ledger, graph_record
from .training_settings import TrainingSettings, scheduled_weights

SOURCES = ("matched_control_svd64", "observed_effect_svd64", "identity_only")
BUNDLE_SHA = "ca774eef180eeb5f906d454adfa09a3a3b37a19b4b569dc95c8bfcdb64845a7c"
INFERENCE_SHA = "75bd57e1dd1706274640ad92e1bd81d6942df053baa61b644ecccf107f7394a0"
EPOCHS = 180
WEIGHTS = LossWeights()


def array_sha(value: np.ndarray) -> str:
    """Hash array shape, dtype and C-order bytes without relying on archive metadata."""
    digest = hashlib.sha256()
    digest.update(str(value.shape).encode())
    digest.update(str(value.dtype).encode())
    digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def key_projection(
    coefficients: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Fit the declared uncentered SVD64 and column normalization on FIT rows only."""
    x = np.asarray(coefficients, dtype=np.float32)
    if x.ndim != 2 or min(x.shape) < 64 or not np.isfinite(x).all():
        raise ValueError(
            "Need finite FIT coefficients with at least 64 rows and columns"
        )
    _, singular, vh = np.linalg.svd(x, full_matrices=False)
    basis = vh[:64].T.astype(np.float32)
    projected = x @ basis
    mean = projected.mean(0, keepdims=True)
    scale = np.maximum(projected.std(0, keepdims=True), 1e-6)
    key = (0.25 * (0.8 * (projected - mean) / scale)).astype(np.float32)
    return key, {
        "basis": basis,
        "mean": mean,
        "scale": scale,
        "singular_values": singular,
    }


def prepare(source: Path, out: Path) -> None:
    """Build a minimal, hash-locked dataset and explicit source-specific donor keys."""
    if (out / "spec.json").exists():
        raise ValueError("Existing study directory: preserve it and use a new run ID")
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "prepared": source / "data/prepared.pt",
        "bundle": source / "incumbent/shared_mil/response_target_bundle.npz",
        "inference": source / "incumbent/inference.npz",
    }
    expected = {"prepared": DATA_SHA, "bundle": BUNDLE_SHA, "inference": INFERENCE_SHA}
    for name, path in files.items():
        if sha(path) != expected[name]:
            raise ValueError("Source contract differs: " + name)
    prepared = torch.load(files["prepared"], map_location="cpu", weights_only=False)
    data: dict[str, Any] = {}
    with np.load(files["bundle"], allow_pickle=False) as bundle:
        for split in ("fit", "tune"):
            data["coefficient_" + split] = torch.from_numpy(
                bundle["coefficient_targets_" + split].copy()
            )
            data["matched_" + split] = torch.from_numpy(
                bundle["matched_delta_" + split].copy()
            )
        data["values"] = data["matched_fit"]
        observed = bundle["coefficient_targets_fit"].copy()
        controls = bundle["control_coefficients_fit"].copy()
        data["decoder"] = torch.from_numpy(bundle["response_decoder"].copy())
        for split in ("fit", "tune", "hold"):
            np.testing.assert_array_equal(
                prepared["axes"][split], bundle["perts_" + split]
            )
            data["ids_" + split] = bundle["perts_" + split].astype(str).tolist()
        data["gene_ids"] = bundle["response_gene_ids"].astype(str).tolist()
    for split in ("fit", "tune", "hold"):
        data["family_" + split] = prepared["clean_identity"][
            prepared["rows"][split]
        ].clone()
        data["shift_" + split] = prepared[split + "_shift"].clone()
        if split != "hold":
            data["truth_" + split] = prepared[split + "_truth"].clone()
    data["policies"] = {}
    for seed in SEEDS:
        cp = torch.load(
            source / f"incumbent/checkpoints/response_x0.25/{seed}.pt",
            map_location="cpu",
            weights_only=True,
        )
        data["policies"][str(seed)] = cp["policy"]
    np.testing.assert_array_equal(prepared["fit_coefficient"].numpy(), observed)
    keys: dict[str, Tensor] = {}
    contracts = {}
    for name, coefficients, field in (
        (SOURCES[0], controls, "control_coefficients_fit"),
        (SOURCES[1], observed, "coefficient_targets_fit"),
    ):
        key, transform = key_projection(coefficients)
        if name == SOURCES[0]:
            with np.load(files["inference"], allow_pickle=False) as original:
                np.testing.assert_array_equal(
                    key, 0.25 * original["key_fit"][:, 64:128]
                )
        keys[name] = torch.from_numpy(key)
        np.savez_compressed(
            out / (name + "_transform.npz"),
            basis=transform["basis"],
            mean=transform["mean"],
            scale=transform["scale"],
            singular_values=transform["singular_values"],
        )
        contracts[name] = {
            "field": field,
            "coefficient_sha256": array_sha(coefficients),
            "key_sha256": array_sha(key),
            "key_shape": list(key.shape),
            "transform_sha256": sha(out / (name + "_transform.npz")),
        }
    keys["identity_only"] = torch.zeros_like(keys[SOURCES[0]])
    contracts["identity_only"] = {
        "field": None,
        "key_shape": list(keys["identity_only"].shape),
        "key_sha256": array_sha(keys["identity_only"].numpy()),
    }
    data["keys"] = keys
    torch.save(data, out / "data.pt")
    write(out / "key_contracts.json", contracts)
    shutil.copy2(source / "data/scoring_source.json", out / "scoring_source.json")
    shutil.copy2(
        source / "results/cloud_snapshot.ref.json", out / "parent_cloud.ref.json"
    )
    spec = {
        "schema": "rico.response-objective.stage1.v1",
        "loss_id": "response-loss-v0",
        "weights": WEIGHTS.model_dump(),
        "weights_schema": LossWeights.model_json_schema(),
        "epochs": EPOCHS,
        "seeds": list(SEEDS),
        "key_sources": list(SOURCES),
        "source_files": {
            k: {"path": str(v), "sha256": expected[k]} for k, v in files.items()
        },
        "dataset_sha256": sha(out / "data.pt"),
        "code_commit": os.environ.get("GITHUB_SHA"),
        "run_id": os.environ.get("GITHUB_RUN_ID"),
        "selection": "mean TUNE after per-seed checkpoint selection at 1,10,...,180; HOLD after selections",
        "fresh_encoder_each_arm": True,
        "record_state": "same post-update FIT and TUNE; epoch zero is initialization",
        "numpy": np.__version__,
        "torch": torch.__version__,
        "python": platform.python_version(),
    }
    write(out / "spec.json", spec)
    code = out / "code"
    shutil.copytree(
        Path(__file__).parent, code, ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copytree(Path("docs/experiments/response_objective"), out / "journal")


def load_data(out: Path) -> dict[str, Any]:
    """Authenticate and load the study dataset into the original L4's CUDA memory."""
    spec = read(out / "spec.json")
    if sha(out / "data.pt") != spec["dataset_sha256"]:
        raise ValueError("Study data changed")
    data = torch.load(out / "data.pt", map_location="cpu", weights_only=True)
    for name, value in data.items():
        if isinstance(value, Tensor):
            data[name] = value.cuda()
    data["keys"] = {name: value.cuda() for name, value in data["keys"].items()}
    if "query_family_by_arm" in data:
        data["query_family_by_arm"] = {
            name: value.cuda() for name, value in data["query_family_by_arm"].items()
        }
    if "fold_donor_by_arm" in data:
        data["fold_donor_by_arm"] = {
            name: value.cuda() for name, value in data["fold_donor_by_arm"].items()
        }
    return data


def feature_arm(data: dict[str, Any], name: str) -> dict[str, Any]:
    """Bind registered training query/donor features without changing unseen-query routes."""
    result = dict(data)
    if "query_family_by_arm" in data:
        result["query_family_fit"] = data["query_family_by_arm"][name]
        replacement = result["query_family_fit"]
        if replacement.shape != data["family_fit"].shape or not bool(
            torch.isfinite(replacement).all()
        ):
            raise ValueError("Query identity override is not aligned and finite")
    if "fold_donor_by_arm" in data:
        result.pop("fold_donor_family", None)
    if name in data.get("fold_donor_by_arm", {}):
        result["fold_donor_family"] = data["fold_donor_by_arm"][name]
        bank = result["fold_donor_family"]
        if bank.ndim != 3 or bank.shape[1:] != data["family_fit"].shape:
            raise ValueError("Fold donor features must align with the FIT family bank")
        if "query_fold_assignment" not in data or not bool(torch.isfinite(bank).all()):
            raise ValueError("Missing fold assignment or nonfinite donor bank")
    return result


def fold_similarity(
    query: Tensor, keys: Tensor, assignment: Tensor | None = None
) -> Tensor:
    """Score each FIT query against donor identities generated without its fold."""
    if assignment is None:
        return query @ keys.T
    if assignment.shape != (len(query),) or assignment.dtype != torch.long:
        raise ValueError("Fold assignment must align with FIT queries")
    folds = int(assignment.max()) + 1
    if keys.shape[0] != folds * len(query) or int(assignment.min()) != 0:
        raise ValueError("Fold-specific donor bank does not align")
    bank = keys.reshape(folds, len(query), keys.shape[1])
    pieces, indices = [], []
    for fold in range(folds):
        rows = torch.nonzero(assignment == fold).flatten()
        if not len(rows):
            raise ValueError("Every registered fold must have queries")
        pieces.append(query.index_select(0, rows) @ bank[fold].T)
        indices.append(rows)
    return torch.cat(pieces).index_select(0, torch.cat(indices).argsort())


def forward_trace(
    model: HopfieldEncoder, data: dict[str, Any], key: Tensor, split: str
) -> tuple[Tensor, dict[str, Tensor]]:
    """Return scores and named query/key activation paths, including input sensitivities."""
    tracker = EncoderTrace(model)
    query_family = data.get("query_family_" + split, data["family_" + split])
    query_input = views(query_family).detach().requires_grad_(True)
    folded = data.get("fold_donor_family") if split == "fit" else None
    assignment = data.get("query_fold_assignment") if folded is not None else None
    if folded is None:
        key_family, key_response = data.get("donor_family_fit", data["family_fit"]), key
    else:
        key_family = folded.reshape(-1, 64)
        key_response = key.repeat(len(folded), 1)
    key_input = views(key_family, key_response).detach().requires_grad_(True)
    tracker.phase = "query"
    query_embedding = model(query_input)
    tracker.phase = "key"
    key_embedding = model(key_input)
    nodes = dict(tracker.nodes)
    tracker.close()
    nodes.update(
        {
            "query_input": query_input,
            "key_input": key_input,
            "query_embedding": query_embedding,
            "key_embedding": key_embedding,
        }
    )
    for name, value in model.named_parameters():
        nodes["parameter." + name] = value
    return fold_similarity(query_embedding, key_embedding, assignment), nodes


def observe(
    model: HopfieldEncoder,
    data: dict[str, Any],
    key: Tensor,
    split: str,
    reference: Tensor,
    policy: dict[str, Any],
    graph_path: Path | None,
    weights: LossWeights = WEIGHTS,
) -> tuple[Tensor, dict[str, Any], Tensor, Tensor, Tensor]:
    """Evaluate five losses and derivatives at one state without changing .grad buffers."""
    similarity, nodes = forward_trace(model, data, key, split)
    terms, boundaries, metrics = loss_terms(similarity, reference, data, split, policy)
    nodes.update(boundaries)
    ledger, vectors = derivative_ledger(terms, nodes, weights)
    total = weighted_loss(terms, weights)
    weighted_vectors = [
        vectors[name] * weight
        for name, weight in weights.model_dump().items()
        if weight
    ]
    summed_gradient = torch.stack(weighted_vectors).sum(0)
    parameters = [
        value for name, value in nodes.items() if name.startswith("parameter.")
    ]
    direct = torch.autograd.grad(total, parameters, retain_graph=True)
    total_gradient = torch.cat([value.reshape(-1) for value in direct]).detach()
    error = (total_gradient - summed_gradient).norm()
    component_norm = torch.stack([vector.norm() for vector in weighted_vectors]).sum()
    if float(error) > 1e-5 * float(component_norm) + 1e-8:
        raise ValueError("Term gradients disagree with the actual weighted objective")
    accounting = {
        "direct_vs_term_sum_norm": float(error),
        "component_norm_sum": float(component_norm),
        "relative_additivity_error": float(error / component_norm.clamp_min(1e-30)),
    }
    if graph_path is not None:
        write(graph_path, graph_record({**terms, "total_loss": total}, nodes))
    raw_metrics = {
        name: value.detach().cpu().tolist() for name, value in metrics.items()
    }
    record = {
        "total_loss": float(total.detach()),
        "metrics": raw_metrics,
        "gradient_accounting": accounting,
        **ledger,
    }
    return total, record, total_gradient, similarity.detach(), vectors["donor_kl"]


@torch.no_grad()
def choose_policy(
    similarity: Tensor, data: dict[str, Any], epoch: int
) -> dict[str, Any]:
    """Select only by global TUNE PD using the unchanged retrieval grid."""
    best: dict[str, Any] = {"tune_PD": -float("inf")}
    grid = data.get("retrieval_grid")
    if grid is None:
        grid = [{"topk": k, "regime": r[0]} for k in TOPKS for r in REGIMES]
    for choice in grid:
        policy = {"epoch": epoch, **choice}
        prediction = (
            calibrated_weights(similarity, policy) @ data["values"] + data["shift_tune"]
        )
        score = float(row_correlation(prediction, data["truth_tune"]).mean())
        if score > best["tune_PD"]:
            best = {**policy, "tune_PD": score}
    return best


@torch.no_grad()
def predict(
    model: HopfieldEncoder,
    data: dict[str, Any],
    key: Tensor,
    split: str,
    policy: dict[str, Any],
) -> Tensor:
    """Decode a query with the candidate's fixed donor features and selected policy."""
    queries = model(views(data.get("query_family_" + split, data["family_" + split])))
    folded = data.get("fold_donor_family") if split == "fit" else None
    assignment = data.get("query_fold_assignment") if folded is not None else None
    if folded is None:
        keys = model(views(data.get("donor_family_fit", data["family_fit"]), key))
    else:
        keys = model(views(folded.reshape(-1, 64), key.repeat(len(folded), 1)))
    similarity = fold_similarity(queries, keys, assignment)
    if split == "fit":
        similarity.fill_diagonal_(-1e9)
    return (
        calibrated_weights(similarity, policy) @ data["values"] + data["shift_" + split]
    )


def run_one(
    out: Path,
    data: dict[str, Any],
    name: str,
    seed: int,
    references: dict[str, Tensor] | None = None,
    output_name: str | None = None,
    loss_id: str = "response-loss-v0",
    weights: LossWeights = WEIGHTS,
    settings: TrainingSettings = TrainingSettings(),
) -> dict[str, Any]:
    """Train one paired fresh encoder and stream complete same-state diagnostic rows."""
    data = feature_arm(data, name if output_name is None else output_name)
    configure_reproducible_torch(seed, torch.device("cuda"), fast_cuda=False)
    data["training_temperature"] = settings.training_temperature
    model = HopfieldEncoder(192, settings.hidden_dim, settings.latent_dim).cuda()
    initial = (
        torch.cat([p.detach().flatten() for p in model.parameters()]).cpu().numpy()
    )
    key = data["keys"][name]
    refs = {
        split: donor_reference(
            data["coefficient_" + split], data["coefficient_fit"], split == "fit"
        )
        for split in ("fit", "tune")
    }
    if references is not None:
        refs = references
    arm = name if output_name is None else output_name
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
        fused=True,
    )
    folder = out / arm / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    fixed = data["policies"][str(seed)]
    best: dict[str, Any] = {"tune_PD": -float("inf")}
    best_state: dict[str, Tensor] = {}
    start = time.monotonic()
    with (folder / "epochs.jsonl").open("w") as stream:
        for epoch in range(settings.epochs + 1):
            current_weights = scheduled_weights(weights, settings, epoch)
            optimizer.zero_grad(set_to_none=True)
            fit_loss, fit_record, fit_gradient, _, fit_kl_gradient = observe(
                model,
                data,
                key,
                "fit",
                refs["fit"],
                fixed,
                folder / "fit_graph.json" if epoch == 0 else None,
                current_weights,
            )
            tune_loss, tune_record, tune_gradient, tune_similarity, tune_kl_gradient = (
                observe(
                    model,
                    data,
                    key,
                    "tune",
                    refs["tune"],
                    fixed,
                    folder / "tune_graph.json" if epoch == 0 else None,
                    current_weights,
                )
            )
            if any(p.grad is not None for p in model.parameters()):
                raise ValueError("Observer polluted optimizer gradient buffers")
            denominator = fit_kl_gradient.norm() * tune_kl_gradient.norm()
            alignment = (
                None
                if float(denominator) == 0
                else float(fit_kl_gradient @ tune_kl_gradient / denominator)
            )
            if epoch == 1 or (epoch > 0 and epoch % 10 == 0):
                policy = choose_policy(tune_similarity, data, epoch)
                if policy["tune_PD"] > best["tune_PD"]:
                    best = policy
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    }
            record = {
                "epoch": epoch,
                "fit": fit_record,
                "tune": tune_record,
                "FIT_TUNE_KL_gradient_cosine": alignment,
            }
            total_denominator = fit_gradient.norm() * tune_gradient.norm()
            record["FIT_TUNE_total_gradient_cosine"] = (
                None
                if float(total_denominator) == 0
                else float(fit_gradient @ tune_gradient / total_denominator)
            )
            del (
                tune_loss,
                tune_gradient,
                tune_similarity,
                tune_kl_gradient,
                fit_kl_gradient,
            )
            if epoch < settings.epochs:
                before = torch.cat(
                    [p.detach().flatten() for p in model.parameters()]
                ).clone()
                fit_loss.backward()
                gradients = []
                for parameter_name, parameter in model.named_parameters():
                    if parameter.grad is None:
                        raise ValueError(
                            "Disconnected trainable parameter: " + parameter_name
                        )
                    gradients.append(parameter.grad.flatten())
                actual_gradient = torch.cat(gradients)
                torch.testing.assert_close(
                    actual_gradient, fit_gradient, rtol=1e-5, atol=1e-7
                )
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                if not bool(torch.isfinite(norm)) or not bool(torch.isfinite(fit_loss)):
                    raise ValueError("Nonfinite update")
                optimizer.step()
                after = torch.cat([p.detach().flatten() for p in model.parameters()])
                change = after - before
                decay = -settings.learning_rate * settings.weight_decay * before
                record["next_update"] = {
                    "raw_gradient_norm": float(norm),
                    "clip_multiplier": min(1.0, 5.0 / (float(norm) + 1e-6)),
                    "parameter_change_norm": float(change.norm()),
                    "decoupled_decay_norm": float(decay.norm()),
                    "adaptive_update_residual_norm": float((change - decay).norm()),
                }
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            if epoch % 30 == 0:
                print(
                    "LOSS_STUDY_EPOCH",
                    name,
                    seed,
                    epoch,
                    json.dumps(
                        {
                            "FIT_KL": fit_record["terms"]["donor_kl"]["raw"],
                            "TUNE_KL": tune_record["terms"]["donor_kl"]["raw"],
                            "FIT_PD": fit_record["metrics"]["deployment_global_PD"],
                            "TUNE_PD": tune_record["metrics"]["deployment_global_PD"],
                        }
                    ),
                    flush=True,
                )
            del fit_loss, fit_gradient
    torch.save(
        {
            "state_dict": best_state,
            "policy": best,
            "seed": seed,
            "key_source": name,
            "loss_id": loss_id,
            "loss_weights": weights.model_dump(),
            "training_settings": settings.model_dump(),
        },
        folder / "checkpoint.pt",
    )
    model.load_state_dict(best_state)
    predictions = {
        split: predict(model, data, key, split, best).cpu().numpy()
        for split in ("tune", "hold")
    }
    np.savez_compressed(
        folder / "predictions.npz", tune=predictions["tune"], hold=predictions["hold"]
    )
    row = {
        "source": name,
        "arm": arm,
        "loss_id": loss_id,
        "loss_weights": weights.model_dump(),
        "training_settings": settings.model_dump(),
        "seed": seed,
        "policy": best,
        "seconds": time.monotonic() - start,
        "initial_parameters_sha256": array_sha(initial),
        "checkpoint_sha256": sha(folder / "checkpoint.pt"),
        "predictions_sha256": sha(folder / "predictions.npz"),
        "epochs_sha256": sha(folder / "epochs.jsonl"),
    }
    write(folder / "complete.json", row)
    del model, optimizer, data, predictions
    gc.collect()
    torch.cuda.empty_cache()
    return row


def run(source: Path, out: Path) -> None:
    """Execute nine fixed-budget fits and freeze choices before reading HOLD outcomes."""
    prepare(source, out)
    data = load_data(out)
    rows = []
    for name in SOURCES:
        for seed in SEEDS:
            rows.append(run_one(out, data, name, seed))
            write(out / "progress.json", rows)
    for seed in SEEDS:
        initial = {
            row["initial_parameters_sha256"] for row in rows if row["seed"] == seed
        }
        if len(initial) != 1:
            raise ValueError("Candidate initializations are not paired")
    ranking = sorted(
        SOURCES,
        key=lambda name: np.mean(
            [row["policy"]["tune_PD"] for row in rows if row["source"] == name]
        ),
        reverse=True,
    )
    write(
        out / "selection_frozen.json",
        {"ranking": ranking, "rows": rows, "HOLD_labels_read": False},
    )
    scoring = read(out / "scoring_source.json")
    if sha(scoring["scoring_path"]) != scoring["scoring_sha256"]:
        raise ValueError("Scoring source changed")
    with np.load(scoring["scoring_path"], allow_pickle=False) as archive:
        truth = archive["global_delta_hold"].copy()
        np.testing.assert_array_equal(archive["perts_hold"], data["ids_hold"])
    aggregates = []
    for name in ranking:
        selected_rows = [row for row in rows if row["source"] == name]
        for row in selected_rows:
            with np.load(out / name / str(row["seed"]) / "predictions.npz") as pred:
                hold = corr64(pred["hold"], truth)
                tune = corr64(pred["tune"], data["truth_tune"].cpu().numpy())
            row["hold_PD"] = float(hold.mean())
            row["tune_PD"] = float(tune.mean())
            np.savez_compressed(
                out / name / str(row["seed"]) / "scores.npz", hold=hold, tune=tune
            )
        aggregates.append(
            {
                "source": name,
                "mean_tune_PD": float(np.mean([r["tune_PD"] for r in selected_rows])),
                "canonical_hold_PD": selected_rows[0]["hold_PD"],
                "mean_hold_PD": float(np.mean([r["hold_PD"] for r in selected_rows])),
                "selected_epochs": [r["policy"]["epoch"] for r in selected_rows],
            }
        )
    summary = {
        "fits": len(rows),
        "epochs_per_fit": EPOCHS,
        "aggregate": aggregates,
        "rows": rows,
        "winner_by_TUNE": ranking[0],
        "scope": "key-source screen under one fixed loss and feature regime; not a final architecture or objective verdict",
    }
    write(out / "summary.json", summary)
    print("LOSS_STUDY_SCORED", json.dumps(aggregates), flush=True)


def verify(out: Path) -> None:
    """Replay every selected checkpoint and authenticate epoch counts before publication."""
    data = load_data(out)
    summary = read(out / "summary.json")
    records = []
    for row in summary["rows"]:
        local_data = feature_arm(data, row.get("arm", row["source"]))
        folder = out / row.get("arm", row["source"]) / str(row["seed"])
        for name, field in (
            ("checkpoint.pt", "checkpoint_sha256"),
            ("predictions.npz", "predictions_sha256"),
            ("epochs.jsonl", "epochs_sha256"),
        ):
            if sha(folder / name) != row[field]:
                raise ValueError("Evidence changed: " + str(folder / name))
        with (folder / "epochs.jsonl").open() as stream:
            epochs = [json.loads(line)["epoch"] for line in stream]
        if epochs != list(range(EPOCHS + 1)):
            raise ValueError("Missing epoch diagnostics")
        configure_reproducible_torch(row["seed"], torch.device("cuda"), fast_cuda=False)
        model = HopfieldEncoder(192, 384, 128).cuda()
        cp = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(cp["state_dict"])
        with np.load(folder / "predictions.npz") as expected:
            for split in ("tune", "hold"):
                actual = (
                    predict(
                        model,
                        local_data,
                        data["keys"][row["source"]],
                        split,
                        row["policy"],
                    )
                    .cpu()
                    .numpy()
                )
                np.testing.assert_array_equal(actual, expected[split])
        records.append(
            {
                "source": row["source"],
                "arm": row.get("arm", row["source"]),
                "seed": row["seed"],
                "epochs": len(epochs),
                "prediction_replay_max_abs": 0.0,
            }
        )
    write(
        out / "verified.json",
        {
            "fresh_process": True,
            "prediction_matrices": 2 * len(records),
            "records": records,
            "summary_sha256": sha(out / "summary.json"),
        },
    )
    ref = publish(
        out,
        "experiments/response_objective/"
        + read(out / "spec.json").get("stage", "stage1")
        + "/"
        + read(out / "spec.json")["run_id"],
    )
    print("LOSS_STUDY_PINNED", json.dumps(ref["snapshot"]), flush=True)


def main() -> None:
    """Resolve only the registered stage and reject execution on another runner."""
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "verify"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("RUNNER_NAME") != "mantra-rico-l4":
        raise RuntimeError("This study requires the original mantra-rico-l4 runner")
    if args.phase == "run":
        if args.source is None:
            parser.error("--source is required for run")
        run(args.source, args.out)
    else:
        verify(args.out)


if __name__ == "__main__":
    main()
