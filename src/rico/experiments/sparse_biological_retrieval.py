"""Proof-of-concept biologically restricted sparse retrieval for RICO.

This experiment intentionally stops before the residual PPI GNN. It tests whether:
1) a multiview biological encoder can replace grouped-ridge Family64 for addressing,
2) a fixed biology-only candidate graph reduces retrieval non-identifiability, and
3) sparse differentiable weights improve over softmax on the same candidate graph.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rico.config import ResponseTargetBundleConfig
from rico.domain.cluster64 import load_cluster64_hopfield_arrays
from rico.domain.graph_svd_impute import frozen_descriptor_blocks
from rico.domain.hopfield import configure_reproducible_torch
from rico.domain.response_targets import _ridge_predict, _row_correlation_mean
from rico.identifiers import load_gene_catalog
from rico.priors.family64 import load_prior_build


SOURCE_NAMES = ("gene_family", "ppi_spectral", "grn_ppr_src", "corum")
SOURCE_K = {"gene_family": 8, "ppi_spectral": 16, "grn_ppr_src": 8, "corum": 8}


@dataclass(frozen=True)
class CandidateGraph:
    index: np.ndarray
    mask: np.ndarray
    edge: np.ndarray
    membership: np.ndarray


def row_l2(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    denom = np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1.0e-8)
    return (values / denom).astype(np.float32)


def rowcorr_np(a: np.ndarray, b: np.ndarray) -> float:
    aa = a - a.mean(axis=1, keepdims=True)
    bb = b - b.mean(axis=1, keepdims=True)
    den = np.maximum(np.linalg.norm(aa, axis=1) * np.linalg.norm(bb, axis=1), 1.0e-8)
    return float(np.mean(np.sum(aa * bb, axis=1) / den))


def kernel_coordinates(values: np.ndarray, dimensions: int = 32) -> np.ndarray:
    """Fixed biology-only coordinates used as masked-view reconstruction targets."""
    x = row_l2(values).astype(np.float64)
    gram = x @ x.T
    gram = (gram + gram.T) * 0.5
    evals, evecs = np.linalg.eigh(gram)
    order = np.argsort(evals)[::-1][: min(dimensions, len(evals))]
    evals = np.maximum(evals[order], 0.0)
    coords = evecs[:, order] * np.sqrt(evals[None, :])
    if coords.shape[1] < dimensions:
        coords = np.pad(coords, ((0, 0), (0, dimensions - coords.shape[1])))
    coords = coords.astype(np.float32)
    mean = coords.mean(axis=0, keepdims=True)
    std = np.maximum(coords.std(axis=0, keepdims=True), 1.0e-5)
    return ((coords - mean) / std).astype(np.float32)


def build_candidate_graph(
    query_views: dict[str, np.ndarray],
    fit_views: dict[str, np.ndarray],
    *,
    fit_self: bool,
    minimum_candidates: int = 16,
) -> CandidateGraph:
    n_query = next(iter(query_views.values())).shape[0]
    n_fit = next(iter(fit_views.values())).shape[0]
    sims: dict[str, np.ndarray] = {}
    top_by_source: dict[str, np.ndarray] = {}

    for source in SOURCE_NAMES:
        q = row_l2(query_views[source])
        k = row_l2(fit_views[source])
        sim = (q @ k.T).astype(np.float32)
        if fit_self:
            if n_query != n_fit:
                raise ValueError("fit_self requires square query/memory axes")
            np.fill_diagonal(sim, -np.inf)
        sims[source] = sim
        kk = min(SOURCE_K[source], n_fit - (1 if fit_self else 0))
        idx = np.argpartition(-sim, kth=max(0, kk - 1), axis=1)[:, :kk]
        top_by_source[source] = idx

    rows: list[list[int]] = []
    memberships: list[dict[int, np.ndarray]] = []
    edge_rows: list[dict[int, np.ndarray]] = []
    max_width = 0

    combined = np.zeros((n_query, n_fit), dtype=np.float32)
    valid_count = np.zeros((n_query, n_fit), dtype=np.float32)
    for source in SOURCE_NAMES:
        finite = np.isfinite(sims[source])
        combined += np.where(finite, sims[source], 0.0)
        valid_count += finite.astype(np.float32)
    combined /= np.maximum(valid_count, 1.0)
    if fit_self:
        np.fill_diagonal(combined, -np.inf)

    for i in range(n_query):
        chosen: dict[int, np.ndarray] = {}
        for sidx, source in enumerate(SOURCE_NAMES):
            for j in top_by_source[source][i].tolist():
                if fit_self and j == i:
                    continue
                m = chosen.setdefault(int(j), np.zeros(len(SOURCE_NAMES), dtype=np.float32))
                m[sidx] = 1.0

        if len(chosen) < minimum_candidates:
            order = np.argsort(-combined[i])
            for j in order.tolist():
                if not np.isfinite(combined[i, j]):
                    continue
                if fit_self and j == i:
                    continue
                chosen.setdefault(int(j), np.zeros(len(SOURCE_NAMES), dtype=np.float32))
                if len(chosen) >= minimum_candidates:
                    break

        ordered = sorted(chosen, key=lambda j: (-float(combined[i, j]), j))
        rows.append(ordered)
        memberships.append(chosen)
        edge_rows.append(
            {
                j: np.asarray([sims[source][i, j] for source in SOURCE_NAMES], dtype=np.float32)
                for j in ordered
            }
        )
        max_width = max(max_width, len(ordered))

    index = np.full((n_query, max_width), -1, dtype=np.int64)
    mask = np.zeros((n_query, max_width), dtype=bool)
    edge = np.zeros((n_query, max_width, len(SOURCE_NAMES)), dtype=np.float32)
    membership = np.zeros_like(edge)

    for i, ordered in enumerate(rows):
        for c, j in enumerate(ordered):
            index[i, c] = j
            mask[i, c] = True
            edge[i, c] = edge_rows[i][j]
            membership[i, c] = memberships[i][j]

    return CandidateGraph(index=index, mask=mask, edge=edge, membership=membership)


def sparsemax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    z = scores.masked_fill(~mask, -1.0e9)
    z_sorted, _ = torch.sort(z, descending=True, dim=1)
    cssv = torch.cumsum(z_sorted, dim=1) - 1.0
    r = torch.arange(1, z.shape[1] + 1, device=z.device, dtype=z.dtype)[None, :]
    support = z_sorted - cssv / r > 0
    k = support.sum(dim=1).clamp_min(1)
    tau = cssv.gather(1, (k - 1)[:, None]) / k[:, None].to(z.dtype)
    p = torch.clamp(z - tau, min=0.0)
    p = p * mask.to(p.dtype)
    return p / p.sum(dim=1, keepdim=True).clamp_min(1.0e-12)


class SourceEncoder(nn.Module):
    def __init__(self, input_width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_width, 64),
            nn.SiLU(),
            nn.LayerNorm(64),
            nn.Linear(64, 32),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BiologicalEncoder(nn.Module):
    def __init__(self, widths: dict[str, int]) -> None:
        super().__init__()
        self.encoders = nn.ModuleDict({s: SourceEncoder(widths[s]) for s in SOURCE_NAMES})
        self.fuse = nn.Sequential(
            nn.Linear(32 * len(SOURCE_NAMES), 128),
            nn.SiLU(),
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        self.decoders = nn.ModuleDict({s: nn.Linear(64, 32) for s in SOURCE_NAMES})

    def forward(
        self,
        views: dict[str, torch.Tensor],
        *,
        masked_source: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = []
        for sidx, source in enumerate(SOURCE_NAMES):
            h = self.encoders[source](views[source])
            if masked_source is not None:
                h = h * (masked_source != sidx)[:, None].to(h.dtype)
            hidden.append(h)
        return self.fuse(torch.cat(hidden, dim=1))


class SparseBiologicalRetriever(nn.Module):
    def __init__(self, widths: dict[str, int], *, edge_enabled: bool) -> None:
        super().__init__()
        self.bio = BiologicalEncoder(widths)
        self.bio_proj = nn.Linear(64, 128)
        self.response_proj = nn.Linear(64, 128, bias=False)
        nn.init.normal_(self.response_proj.weight, mean=0.0, std=0.005)
        self.raw_alpha = nn.Parameter(torch.tensor(math.log(math.exp(0.10) - 1.0), dtype=torch.float32))
        self.edge_enabled = edge_enabled
        self.raw_beta = nn.Parameter(torch.full((len(SOURCE_NAMES),), -3.0, dtype=torch.float32))

    @property
    def alpha(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha)

    @property
    def beta(self) -> torch.Tensor:
        return F.softplus(self.raw_beta)

    def embedding(
        self, views: dict[str, torch.Tensor], response: torch.Tensor | None = None
    ) -> torch.Tensor:
        z = self.bio(views)
        base = self.bio_proj(z)
        if response is not None:
            base = base + self.alpha * self.response_proj(response)
        return F.normalize(base, dim=1)

    def weights(
        self,
        query_views: dict[str, torch.Tensor],
        fit_views: dict[str, torch.Tensor],
        fit_response: torch.Tensor,
        candidate_index: torch.Tensor,
        candidate_mask: torch.Tensor,
        edge_features: torch.Tensor,
        *,
        mode: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.embedding(query_views)
        k = self.embedding(fit_views, fit_response)
        safe_index = candidate_index.clamp_min(0)
        kc = k[safe_index]
        scores = torch.einsum("qd,qkd->qk", q, kc) / 0.05
        if self.edge_enabled:
            scores = scores + torch.einsum("qks,s->qk", edge_features, self.beta)
        if mode == "sparsemax":
            w = sparsemax(scores, candidate_mask)
        elif mode == "softmax":
            w = F.softmax(scores.masked_fill(~candidate_mask, -1.0e9), dim=1)
        else:
            raise ValueError(mode)
        return w, scores


def prediction_loss(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pa = pred - pred.mean(dim=1, keepdim=True)
    ta = target - target.mean(dim=1, keepdim=True)
    corr = (pa * ta).sum(dim=1) / (pa.norm(dim=1) * ta.norm(dim=1)).clamp_min(1.0e-8)
    nmse = F.mse_loss(pred, target) / target.pow(2).mean().clamp_min(1.0e-8)
    return (1.0 - corr.mean()) + 0.10 * nmse, corr.mean(), nmse


def scatter_weights(weights: torch.Tensor, index: torch.Tensor, mask: torch.Tensor, n_fit: int) -> torch.Tensor:
    full = torch.zeros(weights.shape[0], n_fit, device=weights.device, dtype=weights.dtype)
    safe = index.clamp_min(0)
    full.scatter_add_(1, safe, weights * mask.to(weights.dtype))
    return full


def support_stats(weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    entropy = -(weights * torch.log(weights.clamp_min(1.0e-12))).sum(dim=1)
    effective = torch.exp(entropy)
    exact = (weights > 1.0e-8).sum(dim=1).to(weights.dtype)
    return entropy.mean(), effective.mean(), exact.mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-root", type=Path, default=Path("/home/machina/rico-controlstate-stopping-experiment"))
    parser.add_argument("--prod-root", type=Path, default=Path("/home/machina/rico"))
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()

    seed = 123457
    exp = args.exp_root
    prod = args.prod_root
    root = exp / "family64_compact_retune" / "r1e5_p0125"
    out = exp / "sparse_biological_retrieval_poc"
    out.mkdir(parents=True, exist_ok=True)

    final_desc = root / "cluster64_gnn.npz"
    base_desc = root / "cluster64.npz"
    targets = root / "response_target_bundle.npz"
    meta = root / "response_target_bundle.json"
    ctrl = root / "ctrl19_holdout.npz"
    family_path = root / "family64.npz"
    scoring = exp / "strict_fit_only_1500" / "global_control_scoring_truth.npz"
    catalog_path = prod / "inputs/regenerated/gene_catalog.json"
    graph_dir = Path("/home/machina/rico-fullstack-controlstate-ablation/correct_0580_shared")

    prior_paths = {
        "gene_family": prod / "inputs/regenerated/priors/gene_family.npz",
        "ppi_spectral": prod / "inputs/regenerated/priors/ppi_spectral.npz",
        "grn_ppr_src": graph_dir / "grn_ppr_src.npz",
        "corum": prod / "inputs/regenerated/priors/corum.npz",
    }
    for p in (final_desc, base_desc, targets, meta, ctrl, family_path, scoring, catalog_path, *prior_paths.values()):
        if not p.exists():
            raise FileNotFoundError(p)

    arrays = load_cluster64_hopfield_arrays(
        cluster64_descriptors_path=final_desc,
        response_targets_path=targets,
        response_targets_metadata_path=meta,
    )
    feat_base, _ = frozen_descriptor_blocks(base_desc)
    catalog = load_gene_catalog(catalog_path)
    priors = {s: load_prior_build(prior_paths[s], catalog=catalog) for s in SOURCE_NAMES}
    catalog_row = {g.hgnc_id: i for i, g in enumerate(catalog.genes)}

    with np.load(family_path, allow_pickle=False) as z:
        split_ids = {
            "fit": np.asarray(z["hgnc_ids_fit"]).astype(str),
            "tune": np.asarray(z["hgnc_ids_tune"]).astype(str),
            "hold": np.asarray(z["hgnc_ids_hold_proxy"]).astype(str),
        }

    views_np: dict[str, dict[str, np.ndarray]] = {}
    for split, ids in split_ids.items():
        rows = np.asarray([catalog_row[x] for x in ids], dtype=np.int64)
        views_np[split] = {
            s: row_l2(np.asarray(priors[s].matrix[rows], dtype=np.float32))
            for s in SOURCE_NAMES
        }

    graphs = {
        split: build_candidate_graph(
            views_np[split],
            views_np["fit"],
            fit_self=(split == "fit"),
        )
        for split in ("fit", "tune", "hold")
    }
    np.savez_compressed(
        out / "candidate_graph.npz",
        **{
            f"{split}_{field}": getattr(graphs[split], field)
            for split in graphs
            for field in ("index", "mask", "edge", "membership")
        },
        source_names=np.asarray(SOURCE_NAMES),
    )

    # Standardize explicit edge evidence using FIT candidate edges only.
    fit_edges = graphs["fit"].edge[graphs["fit"].mask]
    edge_mean = fit_edges.mean(axis=0, keepdims=True)
    edge_std = np.maximum(fit_edges.std(axis=0, keepdims=True), 1.0e-5)
    for split in graphs:
        graphs[split].edge[...] = ((graphs[split].edge - edge_mean) / edge_std).astype(np.float32)

    R = {
        "fit": np.asarray(feat_base["fit"][:, 64:128], dtype=np.float32),
        "tune": np.asarray(feat_base["tune"][:, 64:128], dtype=np.float32),
    }
    coeff = {
        s: np.asarray(arrays.coefficient[s], dtype=np.float32)
        for s in ("fit", "tune")
    }
    delta = {
        s: np.asarray(arrays.matched_delta[s], dtype=np.float32)
        for s in ("fit", "tune")
    }

    with np.load(ctrl, allow_pickle=False) as z:
        ctrl_fit = np.asarray(z["ctrl19_fit"], dtype=np.float32)
        decoder = np.asarray(z["cluster_decoder"], dtype=np.float32)
        p_tune = np.asarray(z["cluster_probability_tune"], dtype=np.float32)
        p_hold = np.asarray(z["cluster_probability_hold"], dtype=np.float32)
    pred_ctrl_tune = (p_tune @ decoder).astype(np.float32)
    pred_ctrl_hold = (p_hold @ decoder).astype(np.float32)
    fit_shift = np.asarray(arrays.gene_shift["fit"], dtype=np.float32)
    tune_shift_truth = np.asarray(arrays.gene_shift["tune"], dtype=np.float32)
    shift_rows = []
    for lam in ResponseTargetBundleConfig().ridge_penalties:
        pred = _ridge_predict(ctrl_fit, fit_shift, pred_ctrl_tune, float(lam))
        shift_rows.append((float(lam), _row_correlation_mean(pred, tune_shift_truth)))
    shift_penalty = max(shift_rows, key=lambda x: x[1])[0]
    tune_shift_np = _ridge_predict(ctrl_fit, fit_shift, pred_ctrl_tune, shift_penalty)
    hold_shift_np = _ridge_predict(ctrl_fit, fit_shift, pred_ctrl_hold, shift_penalty)

    with np.load(scoring, allow_pickle=False) as z:
        tune_truth_np = np.asarray(z["global_delta_tune"], dtype=np.float32)
        hold_truth_np = np.asarray(z["global_delta_hold"], dtype=np.float32)

    widths = {s: views_np["fit"][s].shape[1] for s in SOURCE_NAMES}
    bio_targets_np = {s: kernel_coordinates(views_np["fit"][s], 32) for s in SOURCE_NAMES}

    device = torch.device("cuda")
    configure_reproducible_torch(seed, device, fast_cuda=True)

    views = {
        split: {s: torch.as_tensor(views_np[split][s], device=device) for s in SOURCE_NAMES}
        for split in ("fit", "tune", "hold")
    }
    graph_t = {
        split: {
            "index": torch.as_tensor(graphs[split].index, device=device),
            "mask": torch.as_tensor(graphs[split].mask, device=device),
            "edge": torch.as_tensor(graphs[split].edge, device=device),
            "membership": torch.as_tensor(graphs[split].membership, device=device),
        }
        for split in graphs
    }
    R_fit = torch.as_tensor(R["fit"], device=device)
    R_tune = torch.as_tensor(R["tune"], device=device)
    coeff_fit = torch.as_tensor(coeff["fit"], device=device)
    coeff_tune = torch.as_tensor(coeff["tune"], device=device)
    delta_fit = torch.as_tensor(delta["fit"], device=device)
    delta_tune = torch.as_tensor(delta["tune"], device=device)
    tune_shift = torch.as_tensor(tune_shift_np, device=device)
    hold_shift = torch.as_tensor(hold_shift_np, device=device)
    tune_truth = torch.as_tensor(tune_truth_np, device=device)
    hold_truth = torch.as_tensor(hold_truth_np, device=device)
    bio_targets = {s: torch.as_tensor(bio_targets_np[s], device=device) for s in SOURCE_NAMES}

    variants = [
        {"name": "softmax_noedge_bio", "mode": "softmax", "edge": False, "bio": 0.05, "support": 0.0},
        {"name": "softmax_edge_bio", "mode": "softmax", "edge": True, "bio": 0.05, "support": 0.0},
        {"name": "sparse_noedge_bio", "mode": "sparsemax", "edge": False, "bio": 0.05, "support": 0.0},
        {"name": "sparse_edge_nobio", "mode": "sparsemax", "edge": True, "bio": 0.0, "support": 0.0},
        {"name": "sparse_edge_bio", "mode": "sparsemax", "edge": True, "bio": 0.05, "support": 0.0},
        {"name": "sparse_edge_bio_support8", "mode": "sparsemax", "edge": True, "bio": 0.05, "support": 0.01},
    ]

    results = []
    frozen_states: dict[str, dict[str, torch.Tensor]] = {}
    for vidx, cfg in enumerate(variants):
        configure_reproducible_torch(seed + vidx, device, fast_cuda=True)
        model = SparseBiologicalRetriever(widths, edge_enabled=bool(cfg["edge"])).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3.0e-4, weight_decay=1.0e-4, fused=True)
        best = None
        best_state = None
        history = []

        for epoch in range(1, args.epochs + 1):
            model.train()
            w, _ = model.weights(
                views["fit"],
                views["fit"],
                R_fit,
                graph_t["fit"]["index"],
                graph_t["fit"]["mask"],
                graph_t["fit"]["edge"],
                mode=str(cfg["mode"]),
            )
            full_w = scatter_weights(w, graph_t["fit"]["index"], graph_t["fit"]["mask"], len(R_fit))
            pred_R = full_w @ R_fit
            pred_c = full_w @ coeff_fit
            pred_d = full_w @ delta_fit

            loss_d, corr_d, _ = prediction_loss(pred_d, delta_fit)
            loss_c, corr_c, _ = prediction_loss(pred_c, coeff_fit)
            loss_r, corr_r, _ = prediction_loss(pred_R, R_fit)

            # One masked source per FIT row; fixed targets come from biology-only kernel coordinates.
            mask_source = torch.randint(0, len(SOURCE_NAMES), (len(R_fit),), device=device)
            z_masked = model.bio(views["fit"], masked_source=mask_source)
            bio_loss = torch.zeros((), device=device)
            for sidx, source in enumerate(SOURCE_NAMES):
                rows = mask_source == sidx
                if rows.any():
                    bio_loss = bio_loss + F.mse_loss(model.bio.decoders[source](z_masked[rows]), bio_targets[source][rows])
            bio_loss = bio_loss / len(SOURCE_NAMES)

            entropy, effective, exact_support = support_stats(w)
            support_loss = (entropy - math.log(8.0)) ** 2

            loss = loss_d + 0.25 * loss_c + 0.25 * loss_r + float(cfg["bio"]) * bio_loss + float(cfg["support"]) * support_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                model.eval()
                with torch.no_grad():
                    tw, _ = model.weights(
                        views["tune"],
                        views["fit"],
                        R_fit,
                        graph_t["tune"]["index"],
                        graph_t["tune"]["mask"],
                        graph_t["tune"]["edge"],
                        mode=str(cfg["mode"]),
                    )
                    tune_full = scatter_weights(tw, graph_t["tune"]["index"], graph_t["tune"]["mask"], len(R_fit))
                    tune_R_pred = tune_full @ R_fit
                    tune_c_pred = tune_full @ coeff_fit
                    tune_d_pred = tune_full @ delta_fit
                    global_pred = tune_d_pred + tune_shift
                    global_corr = rowcorr_np(global_pred.cpu().numpy(), tune_truth_np)
                    tr_ent, tr_eff, tr_exact = support_stats(tw)
                    tune_row = {
                        "epoch": epoch,
                        "loss": float(loss.detach().cpu()),
                        "tune_pd": global_corr,
                        "tune_response_rowcorr": rowcorr_np(tune_R_pred.cpu().numpy(), R["tune"]),
                        "tune_coeff_rowcorr": rowcorr_np(tune_c_pred.cpu().numpy(), coeff["tune"]),
                        "tune_delta_rowcorr": rowcorr_np(tune_d_pred.cpu().numpy(), delta["tune"]),
                        "train_delta_corr": float(corr_d.detach().cpu()),
                        "train_coeff_corr": float(corr_c.detach().cpu()),
                        "train_response_corr": float(corr_r.detach().cpu()),
                        "bio_loss": float(bio_loss.detach().cpu()),
                        "alpha": float(model.alpha.detach().cpu()),
                        "beta": model.beta.detach().cpu().numpy().tolist(),
                        "tune_entropy": float(tr_ent.cpu()),
                        "tune_effective_support": float(tr_eff.cpu()),
                        "tune_exact_support": float(tr_exact.cpu()),
                    }
                history.append(tune_row)
                if best is None or tune_row["tune_pd"] > best["tune_pd"]:
                    best = tune_row.copy()
                    best_state = {n: p.detach().cpu().clone() for n, p in model.state_dict().items()}

        if best_state is None:
            raise RuntimeError(f"{cfg['name']} produced no checkpoint")
        frozen_states[str(cfg["name"])] = best_state
        result = {"config": cfg, "best": best, "history": history}
        results.append(result)
        print("SPARSE_BIO_VARIANT", json.dumps({"config": cfg, "best": best}, sort_keys=True), flush=True)
        del model, optimizer
        torch.cuda.empty_cache()

    results.sort(key=lambda x: x["best"]["tune_pd"], reverse=True)
    winner = results[0]
    winner_name = str(winner["config"]["name"])
    configure_reproducible_torch(seed, device, fast_cuda=True)
    model = SparseBiologicalRetriever(widths, edge_enabled=bool(winner["config"]["edge"])).to(device)
    model.load_state_dict(frozen_states[winner_name])
    model.eval()

    # HOLD is read only after TUNE freezes the variant and checkpoint.
    with torch.no_grad():
        hw, _ = model.weights(
            views["hold"],
            views["fit"],
            R_fit,
            graph_t["hold"]["index"],
            graph_t["hold"]["mask"],
            graph_t["hold"]["edge"],
            mode=str(winner["config"]["mode"]),
        )
        hold_full = scatter_weights(hw, graph_t["hold"]["index"], graph_t["hold"]["mask"], len(R_fit))
        hold_delta = hold_full @ delta_fit
        hold_global = hold_delta + hold_shift
        hold_pd = rowcorr_np(hold_global.cpu().numpy(), hold_truth_np)
        h_ent, h_eff, h_exact = support_stats(hw)

        membership = graph_t["hold"]["membership"]
        source_mass = (hw[:, :, None] * membership).sum(dim=(0, 1))
        source_mass = source_mass / source_mass.sum().clamp_min(1.0e-12)

    summary = {
        "winner": winner,
        "results": results,
        "hold_pd": hold_pd,
        "hold_entropy": float(h_ent.cpu()),
        "hold_effective_support": float(h_eff.cpu()),
        "hold_exact_support": float(h_exact.cpu()),
        "hold_source_mass": {s: float(v) for s, v in zip(SOURCE_NAMES, source_mass.cpu().numpy(), strict=True)},
        "candidate_widths": {split: int(graphs[split].index.shape[1]) for split in graphs},
        "candidate_mean_counts": {split: float(graphs[split].mask.sum(axis=1).mean()) for split in graphs},
        "shift_penalty": shift_penalty,
        "raw_symmetric_reference_hold": 0.5728126425146555,
        "frozen_corrected_reference_hold": 0.5742265340441273,
        "note": (
            "POC stops before PPI residual GNN. Candidate graph is response-free and FIT-memory-only. "
            "Biological encoder is trained end-to-end with masked-view reconstruction; retrieval weights "
            "jointly reconstruct Response64, response coefficients, and matched-control gene delta."
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    torch.save(
        {"state_dict": frozen_states[winner_name], "winner": winner, "widths": widths},
        out / "winner.pt",
    )
    print("SPARSE_BIO_FINAL", json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
