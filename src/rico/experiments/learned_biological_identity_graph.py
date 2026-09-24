"""End-to-end biological identity experiment with soft graph bias and PPI message passing.

This implements the staged comparison from the graph-encoder proposal:
  raw prior blocks -> per-prior MLPs -> Fusion MLP -> perturbation identity Z
and holds the downstream retrieval objective fixed.

Arms:
  1. grouped-ridge Family64 identity baseline
  2. learned fusion identity, no graph
  3. learned fusion identity + soft biological edge bias over the full FIT bank
  4. learned fusion identity + one-hop PPI message passing (K=10,20,40)
  5. learned fusion identity + one-hop PPI + soft edge bias

No hard candidate mask is used. HOLD is read only after TUNE selects a variant/checkpoint/inference regime.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from torch import nn
import torch.nn.functional as F

from rico.config import ResponseTargetBundleConfig
from rico.domain.cluster64 import load_cluster64_hopfield_arrays
from rico.domain.hopfield import HopfieldEncoder, configure_reproducible_torch
from rico.domain.response_targets import _ridge_predict, _row_correlation_mean
from rico.identifiers import load_gene_catalog
from rico.priors.family64 import load_prior_build

SOURCE_NAMES = ("gene_family", "ppi_spectral", "grn_ppr_src", "corum")
SEED = 123457


def row_l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)).astype(np.float32)


def rowcorr_np(a: np.ndarray, b: np.ndarray) -> float:
    aa = a - a.mean(axis=1, keepdims=True)
    bb = b - b.mean(axis=1, keepdims=True)
    den = np.maximum(np.linalg.norm(aa, axis=1) * np.linalg.norm(bb, axis=1), 1e-8)
    return float(np.mean(np.sum(aa * bb, axis=1) / den))


def centered_l2_t(x: torch.Tensor) -> torch.Tensor:
    y = x - x.mean(dim=1, keepdim=True)
    return F.normalize(y, dim=1)


def pd_torch(pred: torch.Tensor, truth: torch.Tensor) -> float:
    return float((centered_l2_t(pred) * centered_l2_t(truth)).sum(dim=1).mean().detach().cpu())


class SourceEncoder(nn.Module):
    def __init__(self, width: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BiologicalIdentity(nn.Module):
    def __init__(self, widths: dict[str, int], dropout: float = 0.10) -> None:
        super().__init__()
        self.sources = nn.ModuleDict({name: SourceEncoder(widths[name], dropout) for name in SOURCE_NAMES})
        self.fuse = nn.Sequential(
            nn.Linear(32 * len(SOURCE_NAMES), 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
        )

    def forward(self, views: dict[str, torch.Tensor]) -> torch.Tensor:
        pieces = [self.sources[name](views[name]) for name in SOURCE_NAMES]
        return self.fuse(torch.cat(pieces, dim=1))


class PPIMeanLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.update = nn.Sequential(
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )

    def forward(
        self,
        z: torch.Tensor,
        neighbor_index: torch.Tensor,
        neighbor_mask: torch.Tensor,
    ) -> torch.Tensor:
        safe = neighbor_index.clamp_min(0)
        nbr = z[safe]
        mask = neighbor_mask[:, :, None].to(z.dtype)
        msg = (nbr * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.update(torch.cat([z, msg], dim=1))


class LearnedSystem(nn.Module):
    def __init__(
        self,
        widths: dict[str, int],
        *,
        ppi_k: int | None,
        soft_bias: bool,
    ) -> None:
        super().__init__()
        self.identity = BiologicalIdentity(widths)
        self.graph = PPIMeanLayer() if ppi_k is not None else None
        self.adapter = HopfieldEncoder(64, 384, 128)
        self.ppi_k = ppi_k
        self.soft_bias = soft_bias
        if soft_bias:
            self.bias_logits = nn.Parameter(torch.zeros(len(SOURCE_NAMES)))
            self.raw_bias_scale = nn.Parameter(torch.tensor(math.log(math.exp(0.10) - 1.0), dtype=torch.float32))

    def z_all(
        self,
        views_all: dict[str, torch.Tensor],
        graph_by_k: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        z = self.identity(views_all)
        if self.graph is not None:
            idx, mask = graph_by_k[int(self.ppi_k)]
            z = self.graph(z, idx, mask)
        return z

    def embedding(
        self,
        views_all: dict[str, torch.Tensor],
        rows: torch.Tensor,
        graph_by_k: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        return self.adapter(self.z_all(views_all, graph_by_k)[rows])

    def bias(self, features: torch.Tensor) -> torch.Tensor:
        if not self.soft_bias:
            return torch.zeros(features.shape[:2], device=features.device, dtype=features.dtype)
        weights = F.softmax(self.bias_logits, dim=0)
        scale = F.softplus(self.raw_bias_scale)
        return scale * torch.einsum("qks,s->qk", features, weights)

    def bias_state(self) -> dict[str, object]:
        if not self.soft_bias:
            return {"scale": 0.0, "weights": [0.0] * len(SOURCE_NAMES)}
        return {
            "scale": float(F.softplus(self.raw_bias_scale).detach().cpu()),
            "weights": F.softmax(self.bias_logits, dim=0).detach().cpu().numpy().tolist(),
        }


class RidgeIdentitySystem(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.adapter = HopfieldEncoder(64, 384, 128)

    def embedding(self, identity: torch.Tensor) -> torch.Tensor:
        return self.adapter(identity)


@dataclass(frozen=True)
class Variant:
    name: str
    kind: str
    ppi_k: int | None = None
    soft_bias: bool = False


def build_ppi_neighbors(edges_path: Path, node_count: int, ks: tuple[int, ...]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    with np.load(edges_path, allow_pickle=False) as z:
        a = np.asarray(z["row_a"], dtype=np.int64)
        b = np.asarray(z["row_b"], dtype=np.int64)
        w = np.asarray(z["weight"], dtype=np.float64)
    valid = (a >= 0) & (b >= 0) & (a != b) & np.isfinite(w)
    a, b, w = a[valid], b[valid], np.maximum(w[valid], 0.0)
    # Aggregate provider evidence for ranking; message passing itself is binary mean aggregation.
    rows = np.concatenate([a, b])
    cols = np.concatenate([b, a])
    vals = np.concatenate([w + 1e-6, w + 1e-6])
    adj = sparse.coo_matrix((vals, (rows, cols)), shape=(node_count, node_count)).tocsr()
    adj.sum_duplicates()

    result: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for k in ks:
        index = np.full((node_count, k), -1, dtype=np.int64)
        mask = np.zeros((node_count, k), dtype=bool)
        for i in range(node_count):
            st, en = adj.indptr[i], adj.indptr[i + 1]
            nbr = adj.indices[st:en]
            val = adj.data[st:en]
            if len(nbr) == 0:
                continue
            take = min(k, len(nbr))
            sel = np.argpartition(-val, kth=take - 1)[:take]
            order = sel[np.argsort(-val[sel], kind="stable")]
            index[i, :take] = nbr[order]
            mask[i, :take] = True
        result[k] = (index, mask)
    return result


def biological_bias_features(
    query_views: dict[str, np.ndarray],
    fit_views: dict[str, np.ndarray],
) -> np.ndarray:
    return np.stack(
        [row_l2(query_views[s]) @ row_l2(fit_views[s]).T for s in SOURCE_NAMES],
        axis=2,
    ).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--exp-root", type=Path, default=Path("/home/machina/rico-controlstate-stopping-experiment"))
    parser.add_argument("--prod-root", type=Path, default=Path("/home/machina/rico"))
    args = parser.parse_args()

    exp = args.exp_root
    prod = args.prod_root
    root = exp / "family64_compact_retune" / "r1e5_p0125"
    out = exp / "learned_biological_identity_graph"
    out.mkdir(parents=True, exist_ok=True)

    family_path = root / "family64.npz"
    desc = root / "cluster64_gnn.npz"
    targets = root / "response_target_bundle.npz"
    meta = root / "response_target_bundle.json"
    ctrl = root / "ctrl19_holdout.npz"
    scoring = exp / "strict_fit_only_1500" / "global_control_scoring_truth.npz"
    catalog_path = prod / "inputs/regenerated/gene_catalog.json"
    graph_dir = Path("/home/machina/rico-fullstack-controlstate-ablation/correct_0580_shared")
    edge_candidates = [\n        prod / ".viper/workspaces/01M2R0CPTFWHVPE9AMJ3ZQ4BBV/attempt-2/outputs/build_ppi_union/edges/interactions/ppi_union/edges.npz",\n        prod / ".viper/workspaces/01M2VYJ0XRZX3AST61RT9VY7ZX/attempt-1/outputs/build_ppi_union/edges/interactions/ppi_union/edges.npz",\n    ]\n    edge_path = next((p for p in edge_candidates if p.exists()), edge_candidates[0])
    prior_paths = {
        "gene_family": prod / "inputs/regenerated/priors/gene_family.npz",
        "ppi_spectral": prod / "inputs/regenerated/priors/ppi_spectral.npz",
        "grn_ppr_src": graph_dir / "grn_ppr_src.npz",
        "corum": prod / "inputs/regenerated/priors/corum.npz",
    }
    for p in (family_path, desc, targets, meta, ctrl, scoring, catalog_path, edge_path, *prior_paths.values()):
        if not p.exists():
            raise FileNotFoundError(p)

    arrays = load_cluster64_hopfield_arrays(
        cluster64_descriptors_path=desc,
        response_targets_path=targets,
        response_targets_metadata_path=meta,
    )
    catalog = load_gene_catalog(catalog_path)
    priors = {s: load_prior_build(prior_paths[s], catalog=catalog) for s in SOURCE_NAMES}
    row_by_id = {g.hgnc_id: i for i, g in enumerate(catalog.genes)}

    with np.load(family_path, allow_pickle=False) as z:
        split_ids = {
            "fit": np.asarray(z["hgnc_ids_fit"]).astype(str),
            "tune": np.asarray(z["hgnc_ids_tune"]).astype(str),
            "hold": np.asarray(z["hgnc_ids_hold_proxy"]).astype(str),
        }
        ridge_identity_np = {
            "fit": np.asarray(z["family64_fit"], dtype=np.float32),
            "tune": np.asarray(z["family64_tune"], dtype=np.float32),
            "hold": np.asarray(z["family64_hold_proxy"], dtype=np.float32),
        }

    # Canonical all-node order is the gene catalog / prior row order.
    all_ids = np.asarray([g.hgnc_id for g in catalog.genes])
    split_rows_np = {
        split: np.asarray([row_by_id[x] for x in ids], dtype=np.int64)
        for split, ids in split_ids.items()
    }
    views_all_np = {
        s: row_l2(np.asarray(priors[s].matrix, dtype=np.float32))
        for s in SOURCE_NAMES
    }
    views_split_np = {
        split: {s: views_all_np[s][split_rows_np[split]] for s in SOURCE_NAMES}
        for split in ("fit", "tune", "hold")
    }
    widths = {s: int(views_all_np[s].shape[1]) for s in SOURCE_NAMES}

    # Full-bank biological evidence: no hard candidate restriction.
    bias_np = {
        split: biological_bias_features(views_split_np[split], views_split_np["fit"])
        for split in ("fit", "tune", "hold")
    }
    # Standardize each edge-evidence channel on FIT off-diagonal values.
    nfit = len(split_rows_np["fit"])
    offdiag = ~np.eye(nfit, dtype=bool)
    fit_flat = bias_np["fit"][offdiag]
    bmean = fit_flat.mean(axis=0, keepdims=True)
    bstd = np.maximum(fit_flat.std(axis=0, keepdims=True), 1e-5)
    for split in bias_np:
        bias_np[split] = ((bias_np[split] - bmean) / bstd).astype(np.float32)

    # Actual PPI union topology, one-hop top-K by aggregated provider evidence.
    graph_np = build_ppi_neighbors(edge_path, len(catalog.genes), (10, 20, 40))

    device = torch.device("cuda")
    configure_reproducible_torch(SEED, device, fast_cuda=True)
    views_all = {s: torch.as_tensor(v, device=device) for s, v in views_all_np.items()}
    split_rows = {s: torch.as_tensor(v, device=device) for s, v in split_rows_np.items()}
    graph_t = {
        k: (
            torch.as_tensor(idx, device=device),
            torch.as_tensor(mask, device=device),
        )
        for k, (idx, mask) in graph_np.items()
    }
    bias_t = {s: torch.as_tensor(v, device=device) for s, v in bias_np.items()}
    ridge_identity = {s: torch.as_tensor(v, device=device) for s, v in ridge_identity_np.items()}

    coeff_fit = torch.as_tensor(np.asarray(arrays.coefficient["fit"], dtype=np.float32), device=device)
    values = torch.as_tensor(np.asarray(arrays.matched_delta["fit"], dtype=np.float32), device=device)

    # Legacy Hopfield coefficient-neighborhood target, unchanged.
    util = centered_l2_t(coeff_fit) @ centered_l2_t(coeff_fit).T
    util.fill_diagonal_(-1e9)
    top = torch.topk(util, k=min(1600, nfit - 1), dim=1)
    target = torch.zeros_like(util)
    target.scatter_(1, top.indices, F.softmax(top.values / 0.043, dim=1))
    target = target.detach()

    # Deployment-faithful downstream gene shift, unchanged.
    with np.load(ctrl, allow_pickle=False) as z:
        ctrl_fit = np.asarray(z["ctrl19_fit"], dtype=np.float32)
        decoder = np.asarray(z["cluster_decoder"], dtype=np.float32)
        pt = np.asarray(z["cluster_probability_tune"], dtype=np.float32)
        ph = np.asarray(z["cluster_probability_hold"], dtype=np.float32)
    pred_ctrl_tune = (pt @ decoder).astype(np.float32)
    pred_ctrl_hold = (ph @ decoder).astype(np.float32)
    fit_shift = np.asarray(arrays.gene_shift["fit"], dtype=np.float32)
    tune_shift_truth = np.asarray(arrays.gene_shift["tune"], dtype=np.float32)
    shift_rows = []
    for lam in ResponseTargetBundleConfig().ridge_penalties:
        p = _ridge_predict(ctrl_fit, fit_shift, pred_ctrl_tune, float(lam))
        shift_rows.append((float(lam), _row_correlation_mean(p, tune_shift_truth)))
    shift_penalty = max(shift_rows, key=lambda x: x[1])[0]
    tune_shift = torch.as_tensor(_ridge_predict(ctrl_fit, fit_shift, pred_ctrl_tune, shift_penalty), device=device)
    hold_shift = torch.as_tensor(_ridge_predict(ctrl_fit, fit_shift, pred_ctrl_hold, shift_penalty), device=device)
    with np.load(scoring, allow_pickle=False) as z:
        tune_truth = torch.as_tensor(np.asarray(z["global_delta_tune"], dtype=np.float32), device=device)
        hold_truth = torch.as_tensor(np.asarray(z["global_delta_hold"], dtype=np.float32), device=device)

    variants = [
        Variant("ridge_family64", "ridge"),
        Variant("fusion_mlp", "learned"),
        Variant("fusion_mlp_soft_bias", "learned", soft_bias=True),
        Variant("fusion_mlp_ppi10", "learned", ppi_k=10),
        Variant("fusion_mlp_ppi20", "learned", ppi_k=20),
        Variant("fusion_mlp_ppi40", "learned", ppi_k=40),
        Variant("fusion_mlp_ppi20_soft_bias", "learned", ppi_k=20, soft_bias=True),
    ]

    regimes = [
        ("adaptive_current", True, .055, .05, .40, .70),
        ("adaptive_moderate", True, .055, .04, .30, .70),
        ("fixed_035", False, .035, .05, .40, .70),
        ("fixed_040", False, .040, .05, .40, .70),
        ("fixed_055", False, .055, .05, .40, .70),
    ]
    infer_topks = (200, 300, 400, 600, 800, 960, 1200, 1600)

    def retrieve(
        q: torch.Tensor,
        k: torch.Tensor,
        edge_bias: torch.Tensor,
        *,
        topk: int,
        adaptive: bool,
        temp: float,
        tmin: float,
        tmax: float,
        theta: float,
        fit_self: bool,
    ) -> torch.Tensor:
        scores = q @ k.T + edge_bias
        if fit_self:
            rows = torch.arange(scores.shape[0], device=device)
            scores[rows, rows] = -1e9
        selected = torch.topk(scores, k=min(topk, scores.shape[1]), dim=1)
        if adaptive:
            mx = selected.values.max(dim=1, keepdim=True).values
            tau = tmin + (tmax - tmin) * torch.sigmoid(25.0 * (theta - mx))
        else:
            tau = torch.full((selected.values.shape[0], 1), temp, device=device)
        w = F.softmax(selected.values / tau, dim=1)
        dense = torch.zeros_like(scores)
        dense.scatter_(1, selected.indices, w)
        return dense

    def embeddings_for(
        variant: Variant,
        system: nn.Module,
        split: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if variant.kind == "ridge":
            assert isinstance(system, RidgeIdentitySystem)
            mem = system.embedding(ridge_identity["fit"])
            qry = system.embedding(ridge_identity[split])
            return mem, qry
        assert isinstance(system, LearnedSystem)
        zall = system.z_all(views_all, graph_t)
        mem = system.adapter(zall[split_rows["fit"]])
        qry = system.adapter(zall[split_rows[split]])
        return mem, qry

    results = []
    states: dict[str, dict[str, torch.Tensor]] = {}
    for vidx, variant in enumerate(variants):
        configure_reproducible_torch(SEED + vidx, device, fast_cuda=True)
        if variant.kind == "ridge":
            system: nn.Module = RidgeIdentitySystem().to(device)
        else:
            system = LearnedSystem(widths, ppi_k=variant.ppi_k, soft_bias=variant.soft_bias).to(device)

        opt = torch.optim.AdamW(system.parameters(), lr=2e-4, weight_decay=1e-3, fused=True)
        checkpoints: dict[int, dict[str, torch.Tensor]] = {}
        losses = []

        for epoch in range(1, args.epochs + 1):
            system.train()
            mem, qry = embeddings_for(variant, system, "fit")
            if variant.kind == "learned":
                assert isinstance(system, LearnedSystem)
                eb = system.bias(bias_t["fit"])
            else:
                eb = torch.zeros((nfit, nfit), device=device)
            logits = qry @ mem.T / 0.041 + eb
            rows = torch.arange(nfit, device=device)
            logits[rows, rows] = -1e9
            loss = F.kl_div(F.log_softmax(logits, dim=1), target, reduction="batchmean")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(system.parameters(), 5.0)
            opt.step()
            if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                checkpoints[epoch] = {n: t.detach().cpu().clone() for n, t in system.state_dict().items()}
                losses.append({"epoch": epoch, "loss": float(loss.detach().cpu())})

        # TUNE-only model/checkpoint/inference selection.
        rows = []
        for epoch, state in checkpoints.items():
            system.load_state_dict(state)
            system.eval()
            with torch.no_grad():
                mem, qry = embeddings_for(variant, system, "tune")
                if variant.kind == "learned":
                    assert isinstance(system, LearnedSystem)
                    edge_bias = system.bias(bias_t["tune"])
                    bias_state = system.bias_state()
                else:
                    edge_bias = torch.zeros((len(split_rows["tune"]), nfit), device=device)
                    bias_state = {"scale": 0.0, "weights": [0.0] * len(SOURCE_NAMES)}
                for topk in infer_topks:
                    for name, adaptive, temp, tmin, tmax, theta in regimes:
                        W = retrieve(
                            qry, mem, edge_bias,
                            topk=topk, adaptive=adaptive, temp=temp,
                            tmin=tmin, tmax=tmax, theta=theta, fit_self=False,
                        )
                        pred = W @ values + tune_shift
                        score = pd_torch(pred, tune_truth)
                        rows.append({
                            "epoch": epoch,
                            "topk": topk,
                            "regime": name,
                            "adaptive": adaptive,
                            "temperature": temp,
                            "tau_min": tmin,
                            "tau_max": tmax,
                            "theta": theta,
                            "tune_pd": score,
                            "bias": bias_state,
                        })
        rows.sort(key=lambda x: x["tune_pd"], reverse=True)
        best = rows[0]
        best_state = checkpoints[int(best["epoch"])]
        states[variant.name] = best_state
        row = {
            "variant": variant.__dict__,
            "best": best,
            "losses": losses,
            "top10": rows[:10],
        }
        results.append(row)
        print("BIO_ID_VARIANT", json.dumps({"variant": variant.__dict__, "best": best}, sort_keys=True), flush=True)
        del system, opt
        torch.cuda.empty_cache()

    results.sort(key=lambda x: x["best"]["tune_pd"], reverse=True)
    winner = results[0]
    vdict = winner["variant"]
    winner_variant = Variant(**vdict)
    configure_reproducible_torch(SEED, device, fast_cuda=True)
    if winner_variant.kind == "ridge":
        winner_system: nn.Module = RidgeIdentitySystem().to(device)
    else:
        winner_system = LearnedSystem(widths, ppi_k=winner_variant.ppi_k, soft_bias=winner_variant.soft_bias).to(device)
    winner_system.load_state_dict(states[winner_variant.name])
    winner_system.eval()

    best = winner["best"]
    reg = next(r for r in regimes if r[0] == best["regime"])
    _, adaptive, temp, tmin, tmax, theta = reg
    with torch.no_grad():
        mem, qry = embeddings_for(winner_variant, winner_system, "hold")
        if winner_variant.kind == "learned":
            assert isinstance(winner_system, LearnedSystem)
            edge_bias = winner_system.bias(bias_t["hold"])
        else:
            edge_bias = torch.zeros((len(split_rows["hold"]), nfit), device=device)
        W = retrieve(
            qry, mem, edge_bias,
            topk=int(best["topk"]), adaptive=bool(adaptive), temp=float(temp),
            tmin=float(tmin), tmax=float(tmax), theta=float(theta), fit_self=False,
        )
        hold_pred = W @ values + hold_shift
        hold_pd = pd_torch(hold_pred, hold_truth)

    summary = {
        "winner": winner,
        "results": results,
        "hold_pd": hold_pd,
        "raw_symmetric_reference_hold": 0.5728126425146555,
        "frozen_corrected_reference_hold": 0.5742265340441273,
        "shift_penalty": shift_penalty,
        "source_names": SOURCE_NAMES,
        "ppi_edge_artifact": str(edge_path),
        "ppi_graph": {
            str(k): {
                "mean_degree": float(mask.sum(axis=1).mean()),
                "coverage": float(np.mean(mask.sum(axis=1) > 0)),
            }
            for k, (_, mask) in graph_np.items()
        },
        "note": (
            "Per-prior MLPs + Fusion MLP produce a reusable 64D biological identity. "
            "Hopfield adapter is downstream and task-specific. PPI message passing uses actual canonical "
            "PPI union edges; soft biological bias operates over the complete FIT memory bank. "
            "No hard biological candidate mask. HOLD is read only after TUNE selects the winner."
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    torch.save({"state_dict": states[winner_variant.name], "winner": winner}, out / "winner.pt")
    print("BIO_ID_FINAL", json.dumps({
        "winner": {"variant": winner["variant"], "best": winner["best"]},
        "hold_pd": hold_pd,
        "delta_vs_raw_symmetric": hold_pd - 0.5728126425146555,
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
