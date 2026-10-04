"""Bounded, label-free node encoders replacing student-side legacy identity.

External feature blocks and topology are immutable. One learned 128D identity
feeds both DirectMILStudent and the auxiliary retrieval cosine. Teacher keys,
response memory, decoder and control shift stay frozen. Response labels never
initialize graph nodes. All model/epoch selection precedes HOLD truth access.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from rico.domain.archive import direct_mil as domain_module
from rico.domain.archive.direct_mil import DirectMILStudent
from rico.eval import metrics as metrics_module
from rico.eval.metrics import pearson_delta, pearson_rows
from rico.experiments.archive import direct_mil_1500_clean_recovery as base
from rico.experiments.archive import clean_mil_behavior_distill as shift_module
from rico.experiments.archive import direct_mil_seed_identity_panel as seed_panel_module
from rico.experiments.archive.clean_mil_behavior_distill import _ridge_predict
from rico.experiments.archive.direct_mil_seed_identity_panel import paired_uncertainty

SPLITS = ("fit", "tune", "hold")
SEEDS = (123460, 123461, 123462)
CHECKPOINT_EPOCHS = (8, 16, 32)
SOURCE = base.EXP / "direct_mil_1500_clean_recovery"
CACHE = base.EXP / "targeted_architecture_audit/36146908076-1"
CONTROL = base.EXP / "seed_identity_panel/36155519741-1"
AG_MODALITIES = ("alphagenome_rna", "alphagenome_tf", "alphagenome_histone", "alphagenome_atac")
AG_FULL_DIMENSIONS = dict(zip(AG_MODALITIES, (81920, 39168, 1280, 16384)))
AG_PCA_MODALITIES = ("alphagenome_pca_rna", "alphagenome_pca_tf", "alphagenome_pca_histone", "alphagenome_pca_atac")
ARM_ORDER = ("aligned_legacy", "raw_prior_mlp", "genept_mlp", "genept_ppi", "genept_hetero", "ag_mlp", "ag_ppi", "ag_genept_ppi", "ag_pca_ppi")
PREDICTION_FIELDS = ("coefficients", "gene_delta", "coefficients_q_only", "gene_delta_q_only", "identity_z", "student_query")


def read_json(path):
    return json.loads(Path(path).read_text())


def normalized_adjacency(edges, n, device):
    """Binary incoming means: edge[0] sends to edge[1]; no automatic reversal."""
    edges = np.asarray(edges, np.int64)
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("Each relation must have source->destination edge_index[2,E]")
    if edges.size and (edges.min() < 0 or edges.max() >= n):
        raise ValueError("Out-of-range graph node")
    # A self feature already exists, so explicitly reject input self loops.
    if np.any(edges[0] == edges[1]):
        raise ValueError("Unexpected self loops: self and neighbor pathways are separate")
    if len(np.unique(edges.T, axis=0)) != edges.shape[1]:
        raise ValueError("Duplicate directed edges must be collapsed during ingestion")
    degree = np.bincount(edges[1], minlength=n)
    values = np.asarray(1. / np.maximum(degree[edges[1]], 1), np.float32)
    index = torch.as_tensor(edges[[1, 0]], dtype=torch.long, device=device)
    adjacency = torch.sparse_coo_tensor(index, torch.as_tensor(values, device=device), (n, n)).coalesce()
    return adjacency, degree


def incoming_softmax(scores, destinations, node_count):
    """Stable destination-segment softmax, differentiable in every edge score."""
    maxima = torch.full((node_count,), -torch.inf, device=scores.device, dtype=scores.dtype)
    maxima.scatter_reduce_(0, destinations, scores, reduce="amax", include_self=True)
    unnormalized = torch.exp(scores - maxima[destinations])
    sums = torch.zeros_like(maxima).index_add_(0, destinations, unnormalized)
    return unnormalized / sums[destinations].clamp_min(torch.finfo(scores.dtype).tiny)


class RelationGATv2(nn.Module):
    """One-head GATv2, source->destination, with one self edge per node."""
    def __init__(self, dimension=128):
        super().__init__()
        self.source = nn.Linear(dimension, dimension)
        self.destination = nn.Linear(dimension, dimension)
        self.attention = nn.Parameter(torch.empty(dimension))
        nn.init.normal_(self.attention, std=dimension ** -.5)

    def forward(self, node, edge_index):
        # Ingestion rejects self loops and duplicates; add exactly one per node.
        self_nodes = torch.arange(len(node), device=node.device)
        src = torch.cat((edge_index[0], self_nodes))
        dst = torch.cat((edge_index[1], self_nodes))
        left, right = self.source(node), self.destination(node)
        scores = F.leaky_relu(left[src] + right[dst], negative_slope=.2) @ self.attention
        alpha = incoming_softmax(scores, dst, len(node))
        message = torch.zeros_like(node).index_add_(0, dst, alpha[:, None] * left[src])
        return F.leaky_relu(message, negative_slope=.2)


class UnifiedEncoder(nn.Module):
    """Masked feature fusion followed by TxPert-style GAT-Hybrid if present.

    Shared external descriptors replace TxPert's transductive learned gene IDs.
    Each relation uses GATv2, then node-to-channel softmax fuses relations.
    """
    def __init__(self, dimensions, relations):
        super().__init__()
        self.modalities = tuple(dimensions)
        self.relations = tuple(relations)
        self.blocks = nn.ModuleDict({m: nn.Sequential(nn.Linear(d, 128), nn.GELU(),
                                  nn.LayerNorm(128), nn.Linear(128, 64))
                                  for m, d in dimensions.items()})
        self.fusion = nn.Sequential(nn.Linear(65 * len(dimensions), 128), nn.GELU(), nn.LayerNorm(128),
                                    nn.Linear(128, 128))
        if self.relations:
            self.messages = nn.ModuleDict({r: RelationGATv2(128) for r in self.relations})
            self.channel_projection = nn.Linear(128, 128, bias=False)
            self.channel_score = nn.Linear(256, 1, bias=False)
            self.graph_update = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.LayerNorm(128), nn.Linear(128, 128))

    def forward(self, features, masks, adjacency):
        blocks = []
        for name in self.modalities:
            mask = masks[name][:, None].to(features[name].dtype)
            # Mask before AND after the block: missing values cannot affect a
            # representation, while explicit indicators distinguish real zeros.
            blocks.extend((self.blocks[name](features[name] * mask) * mask, mask))
        node = self.fusion(torch.cat(blocks, dim=1))
        if self.relations:
            projected_self = self.channel_projection(node)
            messages = torch.stack([self.channel_projection(self.messages[r](node, adjacency[r]))
                                    for r in self.relations], dim=1)
            paired = torch.cat((projected_self[:, None].expand_as(messages), messages), dim=2)
            scores = self.channel_score(F.leaky_relu(paired, negative_slope=.2)).squeeze(-1)
            channels = F.softmax(scores, dim=1)
            node = self.graph_update((channels[:, :, None] * messages).sum(1))
        return node


class UnifiedStudent(nn.Module):
    def __init__(self, dimensions, relations):
        super().__init__()
        # Student head is initialized first, identically across unified arms.
        self.student = DirectMILStudent(128)
        self.encoder = UnifiedEncoder(dimensions, relations)

    def forward(self, assets, rows):
        z = self.encoder(assets["features"], assets["masks"], assets["adjacency"])
        return self.student(z[rows]), z


def load_assets(path, metadata_path, perts, expected_hgnc, device, normalizer_path, normalizer_input=None):
    metadata = read_json(metadata_path)
    declarations = metadata.get("arms")
    if not isinstance(declarations, dict):
        raise ValueError("Asset metadata must explicitly declare available arms and their modalities/relations")
    allowed = set(ARM_ORDER) - {"aligned_legacy"}
    if set(declarations) - allowed:
        raise ValueError("Undeclared experiment arm in asset metadata")
    required_modalities = sorted({m for a in declarations.values() for m in a["modalities"]})
    physical_modalities = set(required_modalities) - set(AG_PCA_MODALITIES)
    if set(required_modalities) & set(AG_PCA_MODALITIES):
        physical_modalities.update(AG_MODALITIES)
    required_relations = sorted({r for a in declarations.values() for r in a["relations"]})
    features, masks, adjacency, indices, stats, coverage, graphs = {}, {}, {}, {}, {}, {}, {}
    cached = {}
    if normalizer_input is not None:
        with np.load(normalizer_input, allow_pickle=False) as fitted:
            cached = {k: np.asarray(fitted[k]) for k in fitted.files}
    with np.load(path, allow_pickle=False) as z:
        genes = z["genes"].astype(str)
        if len(set(genes)) != len(genes):
            raise ValueError("Duplicate canonical graph genes")
        for split in SPLITS:
            indices[split] = np.asarray(z[f"{split}_indices"], np.int64)
            if len(indices[split]) != len(perts[split]) or len(np.unique(indices[split])) != len(indices[split]):
                raise ValueError("Perturbation row mapping shape/uniqueness failure: " + split)
            if indices[split].min() < 0 or indices[split].max() >= len(genes):
                raise ValueError("Perturbation node outside graph")
            # Split perturbation labels are required, because HGNC IDs need not
            # equal downstream perturbation labels.
            np.testing.assert_array_equal(z[f"perts_{split}"].astype(str), perts[split])
            np.testing.assert_array_equal(genes[indices[split]], expected_hgnc[split])
        all_indices = np.concatenate(list(indices.values()))
        if len(np.unique(all_indices)) != len(all_indices):
            raise ValueError("FIT/TUNE/HOLD graph row mappings overlap")
        if len(all_indices) != len(genes):
            raise ValueError("This panel declares the common perturbation-only node universe; undeclared context nodes present")
        for name in sorted(physical_modalities):
            raw = np.asarray(z[name], np.float32)
            mask = np.asarray(z[f"{name}_mask"], bool)
            if raw.ndim != 2 or raw.shape[0] != len(genes) or mask.shape != (len(genes),):
                raise ValueError("Invalid feature/mask shape: " + name)
            if not np.isfinite(raw[mask]).all():
                raise ValueError("Nonfinite observed modality: " + name)
            fit_rows = indices["fit"][mask[indices["fit"]]]
            if len(fit_rows) < 2:
                raise ValueError("Insufficient observed FIT nodes to normalize: " + name)
            if cached:
                mean, scale = cached[name + "_mean"], cached[name + "_scale"]
                floor = float(cached[name + "_std_floor"])
            else:
                fit = raw[fit_rows].astype(np.float64)
                mean = fit.mean(0)
                std = fit.std(0)
                floor = max(float(np.sqrt(np.mean(std * std))) * .01, 1e-6)
                scale = np.maximum(std, floor)
            transformed = np.zeros_like(raw)
            transformed[mask] = ((raw[mask] - mean) / scale).astype(np.float32)
            features[name] = torch.as_tensor(transformed, device=device)
            masks[name] = torch.as_tensor(mask, device=device)
            stats[name + "_mean"] = mean
            stats[name + "_scale"] = scale
            stats[name + "_std_floor"] = np.asarray(floor, np.float64)
            coverage[name] = {"raw_dimension": raw.shape[1], "normalization_fit_nodes": len(fit_rows),
                              "std_floor": floor, "observed_nodes": int(mask.sum()),
                              **{s + "_observed": int(mask[indices[s]].sum()) for s in SPLITS}}
        for name in required_relations:
            edges = np.asarray(z[f"relation_{name}"], np.int64)
            _, degree = normalized_adjacency(edges, len(genes), torch.device("cpu"))
            adjacency[name] = torch.as_tensor(edges, device=device)
            if not edges.shape[1]:
                raise ValueError("Declared relation has no edges: " + name)
            graphs[name] = {"directed_edge_count": int(edges.shape[1]), "mean_in_degree": float(degree.mean()),
                            "median_in_degree": float(np.median(degree)), "isolated_nodes": int((degree == 0).sum()),
                            **{s + "_isolated": int((degree[indices[s]] == 0).sum()) for s in SPLITS},
                            "operator": "GATv2 incoming attention; source row0 -> destination row1; one self edge added per node"}
    # The compression comparator starts from exactly the same log1p + FIT
    # normalized full vectors as the primary AG arms. Fit an orthonormal PCA64
    # once, without whitening/standardizing its output coordinates.
    for name in required_modalities:
        if name not in AG_PCA_MODALITIES:
            continue
        source_name = name.replace("_pca_", "_")
        fit_rows = torch.as_tensor(indices["fit"], device=device)
        fit_rows = fit_rows[masks[source_name][fit_rows]]
        if cached:
            center = torch.as_tensor(cached[name + "_pca_center"], device=device)
            components = torch.as_tensor(cached[name + "_pca_projection"], device=device)
            eigenvalues = torch.as_tensor(cached[name + "_eigenvalues_top64"], device=device)
            total_variance = float(cached[name + "_total_eigenvalue"])
        else:
            fit = features[source_name][fit_rows].double()
            center = fit.mean(0)
            fit = fit - center
            gram = fit @ fit.T
            values, vectors = torch.linalg.eigh(gram)
            eigenvalues = values[-64:].flip(0)
            if eigenvalues[-1] <= eigenvalues[0] * 1e-12:
                raise RuntimeError("AlphaGenome modality lacks rank64 for the declared PCA comparator: " + source_name)
            components = fit.T @ vectors[:, -64:].flip(1) / eigenvalues.sqrt()[None, :]
            # Canonicalize component signs so the artifact is reproducible.
            maximum_row = components.abs().argmax(0)
            signs = components[maximum_row, torch.arange(64, device=device)].sign()
            components = components * signs[None, :]
            total_variance = float(values.clamp_min(0).sum().cpu())
            del fit, gram, values, vectors
        projected = ((features[source_name].double() - center) @ components).float()
        projected = projected * masks[source_name][:, None]
        features[name], masks[name] = projected, masks[source_name]
        stats[name + "_pca_center"] = center.cpu().numpy()
        stats[name + "_pca_projection"] = components.cpu().numpy()
        stats[name + "_eigenvalues_top64"] = eigenvalues.cpu().numpy()
        stats[name + "_total_eigenvalue"] = np.asarray(total_variance, np.float64)
        coverage[name] = {**coverage[source_name], "raw_dimension": 64, "source_dimension": features[source_name].shape[1],
                          "source": source_name, "transform": "FIT PCA64 of the same normalized full vectors; orthonormal projection, no whitening",
                          "variance_explained": float(eigenvalues.sum().cpu()) / total_variance}
    for name, arm in declarations.items():
        if not arm["modalities"] or len(set(arm["modalities"])) != len(arm["modalities"]):
            raise ValueError("Empty or repeated modality in " + name)
        if len(set(arm["relations"])) != len(arm["relations"]):
            raise ValueError("Repeated relation in " + name)
        if name.startswith("ag_") and name != "ag_pca_ppi" and not set(AG_MODALITIES).issubset(arm["modalities"]):
            raise ValueError("AlphaGenome arm requires the four genuine, separately encoded modalities")
        if name == "ag_pca_ppi" and set(arm["modalities"]) != set(AG_PCA_MODALITIES):
            raise ValueError("AlphaGenome PCA comparator requires four separate FIT-derived PCA modality blocks")
        if name.startswith("genept_") and arm["modalities"] != ["genept"]:
            raise ValueError("GenePT-only comparator has extra features")
        if name == "raw_prior_mlp" and set(arm["modalities"]) != {"raw_gene_family", "raw_ppi", "raw_grn", "raw_corum"}:
            raise ValueError("Raw-prior fusion must use the four declared unsupervised source blocks")
        if name in ("ag_mlp", "ag_ppi") and set(arm["modalities"]) != set(AG_MODALITIES):
            raise ValueError("AlphaGenome-only comparator has extra features")
        if name == "ag_genept_ppi" and set(arm["modalities"]) != set(AG_MODALITIES) | {"genept"}:
            raise ValueError("AlphaGenome+GenePT comparator has unexpected features")
        if name.endswith("_mlp") and arm["relations"]:
            raise ValueError("Fusion-only comparator must not use topology")
        if name.endswith("_ppi") and arm["relations"] != ["ppi"]:
            raise ValueError("PPI comparator must use only binary PPI union")
        if name.endswith("_hetero") and not {"ppi", "grn", "depmap", "go"}.issubset(arm["relations"]):
            raise ValueError("Heterogeneous arm must declare PPI, GRN, DepMap and GO separately")
    np.savez_compressed(normalizer_path, **stats)
    return {"features": features, "masks": masks, "adjacency": adjacency,
            "indices": {s: torch.as_tensor(i, device=device) for s, i in indices.items()},
            "genes": genes, "arms": declarations, "metadata": metadata,
            "audit": {"node_count": len(genes), "features": coverage, "relations": graphs,
                      "normalization": "observed FIT perturbation nodes only, featurewise center/scale; 1% block-RMS std floor"}}


def prepare(args, out, normalizer_input=None):
    out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Run the experiment on the authorized L4 CUDA runner")
    device = torch.device("cuda")
    base.seed_all(SEEDS[0])
    frozen = read_json(args.freeze)
    diagnostics = read_json(args.cache / "loader_diagnostics.json")
    paths = [args.freeze, args.assets, args.asset_metadata, Path(__file__), args.control / "summary.json"]
    paths += [Path(m.__file__) for m in (base, domain_module, metrics_module, shift_module, seed_panel_module)]
    paths += [args.stack / p for p in ("family64.npz", "response_target_bundle.npz", "ctrl19_holdout.npz")]
    paths += [args.cache / p for p in ("features.npz", "teacher_keys.npy", "loader_diagnostics.json")]
    paths += [args.control / "runs/baseline" / str(seed) / p for seed in SEEDS for p in ("model.pt", "tune.npz", "hold.npz")]
    scoring = base.BASE_ROOT / "global_control_scoring_truth.npz"
    paths.append(scoring)
    hashes = {str(p): base.sha(p) for p in paths}
    for name, key in (("family64.npz", "family64_sha256"), ("response_target_bundle.npz", "response_bundle_sha256"),
                      ("ctrl19_holdout.npz", "ctrl19_sha256")):
        if hashes[str(args.stack / name)] != frozen["stack"][key]:
            raise RuntimeError("Frozen stack mismatch: " + name)
    with np.load(args.cache / "features.npz", allow_pickle=False) as z:
        legacy = {s: torch.as_tensor(np.asarray(z[f"input_{s}"], np.float32), device=device) for s in SPLITS}
        perts = {s: z[f"perts_{s}"].astype(str) for s in SPLITS}
    with np.load(args.stack / "response_target_bundle.npz", allow_pickle=False) as z:
        coeff = np.asarray(z["coefficient_targets_fit"], np.float32)
        decoder = np.asarray(z["response_decoder"], np.float32)
        shift_fit = np.asarray(z["gene_shift_fit"], np.float32)
        for s in SPLITS:
            np.testing.assert_array_equal(z[f"perts_{s}"].astype(str), perts[s])
    shifts = {}
    penalty = float(diagnostics["shift_selection"]["selected"]["penalty"])
    with np.load(args.stack / "ctrl19_holdout.npz", allow_pickle=False) as z:
        ctrl_fit = np.asarray(z["ctrl19_fit"], np.float32)
        ctrl_decoder = np.asarray(z["cluster_decoder"], np.float32)
        for s in SPLITS:
            np.testing.assert_array_equal(z[f"perts_{s}"].astype(str), perts[s])
        for s in ("tune", "hold"):
            ctrl = np.asarray(z[f"cluster_probability_{s}"], np.float32) @ ctrl_decoder
            shifts[s] = _ridge_predict(ctrl_fit, shift_fit, ctrl, penalty)
    # Lazy NPZ indexing: never open global_delta_hold before tune_freeze.json.
    with np.load(scoring, allow_pickle=False) as z:
        truth_tune = np.asarray(z["global_delta_tune"], np.float32)
        np.testing.assert_array_equal(z["perts_tune"].astype(str), perts["tune"])
    # Read only canonical identifiers from Family64; its learned values remain
    # confined to the explicit legacy controls.
    with np.load(args.stack / "family64.npz", allow_pickle=False) as z:
        expected_hgnc = {s: z["hgnc_ids_" + ("hold_proxy" if s == "hold" else s)].astype(str) for s in SPLITS}
    assets = load_assets(args.assets, args.asset_metadata, perts, expected_hgnc, device,
                         out / "normalizers.npz", normalizer_input=normalizer_input)
    for name, expected in AG_FULL_DIMENSIONS.items():
        if name in assets["features"] and assets["features"][name].shape[1] != expected:
            raise ValueError(f"Full AlphaGenome vector width changed: {name}; expected {expected} unpooled coordinates")
    return {"device": device, "legacy": legacy, "assets": assets, "perts": perts, "hgnc_ids": expected_hgnc,
            "keys": F.normalize(torch.as_tensor(np.load(args.cache / "teacher_keys.npy", allow_pickle=False), device=device), dim=1),
            "memory": torch.as_tensor(coeff, device=device), "decoder": decoder, "shifts": shifts,
            "truth_tune": truth_tune, "scoring": scoring, "hashes": hashes, "shift_penalty": penalty}


def initialize(arm, seed, data):
    base.seed_all(seed + 23)
    if arm in ("baseline", "aligned_legacy"):
        return DirectMILStudent(176).to(data["device"])
    spec = data["assets"]["arms"][arm]
    dims = {m: data["assets"]["features"][m].shape[1] for m in spec["modalities"]}
    return UnifiedStudent(dims, spec["relations"]).to(data["device"])


def representations(model, arm, data, split, idx=None):
    if arm in ("baseline", "aligned_legacy"):
        z = data["legacy"][split][:, :64]
        x = data["legacy"][split]
        return model(x if idx is None else x[idx]), z if idx is None else z[idx], data["legacy"]["fit"][:, :64]
    rows = data["assets"]["indices"][split]
    if idx is not None:
        rows = rows[idx]
    query, all_z = model(data["assets"], rows)
    return query, all_z[rows], all_z[data["assets"]["indices"]["fit"]]


def retrieval_logits(query, z, z_fit, keys, self_idx=None, auxiliary=True):
    logits = F.normalize(query, dim=1) @ keys.T / .20
    if auxiliary:
        logits = logits + 4. * (F.normalize(z, dim=1) @ F.normalize(z_fit, dim=1).T)
    if self_idx is not None:
        logits = logits.clone()
        logits[torch.arange(len(self_idx), device=logits.device), self_idx] = -torch.inf
    return logits


@torch.no_grad()
def predict(model, arm, data, split):
    model.eval()
    query, z, z_fit = representations(model, arm, data, split)
    result = {"perts": data["perts"][split], "hgnc_ids": data["hgnc_ids"][split], "identity_z": z.cpu().numpy().astype(np.float32),
              "student_query": query.cpu().numpy().astype(np.float32)}
    for auxiliary, suffix in ((True, ""), (False, "_q_only")):
        logits = retrieval_logits(query, z, z_fit, data["keys"], auxiliary=auxiliary)
        coeff = (F.softmax(logits, 1) @ data["memory"]).cpu().numpy().astype(np.float32)
        result["coefficients" + suffix] = coeff
        result["gene_delta" + suffix] = np.asarray(coeff @ data["decoder"].T + data["shifts"][split], np.float32)
    if not all(np.isfinite(result[k]).all() for k in PREDICTION_FIELDS):
        raise RuntimeError("Nonfinite predictions")
    return result


@torch.no_grad()
def collapse_statistics(model, arm, data, embedding_path=None):
    model.eval()
    query, z, _ = representations(model, arm, data, "fit")
    if embedding_path is not None:
        np.savez_compressed(embedding_path, perts=data["perts"]["fit"], hgnc_ids=data["hgnc_ids"]["fit"],
                            identity_z=z.cpu().numpy().astype(np.float32), student_query=query.cpu().numpy().astype(np.float32))
    result = {}
    for name, value in (("identity_z", z), ("student_query", query)):
        unit = F.normalize(value, dim=1)
        n = len(unit)
        singular = torch.linalg.svdvals(value - value.mean(0))
        energy = singular.square()
        result[name] = {"dimension": value.shape[1], "norm_mean": float(value.norm(dim=1).mean().cpu()),
                        "mean_coordinate_std": float(value.std(0, unbiased=False).mean().cpu()),
                        "pairwise_cosine_mean": float(((unit.sum(0).square().sum() - n) / (n * (n - 1))).cpu()),
                        "centered_stable_rank": float((energy.sum() / energy.max().clamp_min(1e-12)).cpu())}
    return result


def save_checkpoint(model, arm, seed, epoch, data, out, history=None, source_checkpoint=None):
    folder = out / "runs" / arm / str(seed) / str(epoch)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "model.pt"
    if source_checkpoint is not None:
        shutil.copyfile(source_checkpoint, checkpoint)
    else:
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "arm": arm, "seed": seed, "epoch": epoch, "history": history,
                    "asset_spec": data["assets"]["arms"].get(arm)}, checkpoint)
    row = {"arm": arm, "seed": seed, "epoch": epoch, "checkpoint": str(checkpoint),
           "checkpoint_sha256": base.sha(checkpoint), "reused_checkpoint": source_checkpoint is not None,
           "collapse": collapse_statistics(model, arm, data, folder / "fit_identity.npz"), "training": history[-1] if history else None}
    for split in ("tune", "hold"):
        prediction = predict(model, arm, data, split)
        np.savez_compressed(folder / f"{split}.npz", **prediction)
        if split == "tune":
            row["tune_PearsonDelta"] = float(pearson_delta(prediction["gene_delta"], data["truth_tune"]))
            row["tune_q_only_PearsonDelta"] = float(pearson_delta(prediction["gene_delta_q_only"], data["truth_tune"]))
    base.write_json(folder / "result.json", row)
    print("UNIFIED_CHECKPOINT_TUNE", json.dumps(row), flush=True)
    return row


def cached_controls(args, data):
    rows = {}
    for seed in SEEDS:
        source = args.control / "runs/baseline" / str(seed)
        model = initialize("baseline", seed, data)
        model.load_state_dict(torch.load(source / "model.pt", map_location=data["device"], weights_only=False)["state_dict"], strict=True)
        # Baseline replay checks predictions without reading HOLD labels.
        errors = {}
        for split in ("tune", "hold"):
            actual = predict(model, "baseline", data, split)
            with np.load(source / f"{split}.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(actual["perts"], saved["perts"].astype(str))
                for field in ("coefficients", "gene_delta"):
                    error = float(np.max(np.abs(actual[field] - saved[field])))
                    if error > 1e-6:
                        raise RuntimeError(f"Cached control replay failed: {seed}/{split}/{field} {error}")
                    errors[split + "_" + field] = error
        row = save_checkpoint(model, "baseline", seed, 8, data, args.out, source_checkpoint=source / "model.pt")
        row["reference_replay_max_absolute_errors"] = errors
        rows[str(seed)] = row
        del model
    return {"baseline@8": rows}


def train(arm, seed, data, out):
    model = initialize(arm, seed, data)
    opt = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD, fused=True)
    generator = torch.Generator(device=data["device"]).manual_seed(seed + 29)
    history, checkpoints, gradients = [], {}, {}
    start_time = time.monotonic()
    for epoch in range(1, CHECKPOINT_EPOCHS[-1] + 1):
        model.train()
        order = torch.randperm(len(data["memory"]), generator=generator, device=data["device"])
        losses = []
        for start in range(0, len(order), base.BATCH):
            idx = order[start:start + base.BATCH]
            query, z, z_fit = representations(model, arm, data, "fit", idx)
            # Training and inference share the same learned identity geometry.
            # FIT self-donation is excluded while z_fit stays differentiable.
            logits = retrieval_logits(query, z, z_fit, data["keys"], self_idx=idx)
            prediction = F.softmax(logits, 1) @ data["memory"]
            mse = F.mse_loss(prediction, data["memory"][idx])
            corr = 1 - base.rowcorr_t(prediction, data["memory"][idx]).mean()
            identity = 1 - F.cosine_similarity(query, data["keys"][idx], dim=1).mean()
            loss = mse + .20 * corr + identity
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss: {arm} seed={seed} epoch={epoch}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if start == 0:
                # Observe actual task gradients before clipping/AdamW, with one
                # GPU synchronization per epoch rather than per parameter/step.
                active = [(name, parameter) for name, parameter in model.named_parameters() if parameter.grad is not None]
                norms = torch.stack([p.grad.detach().norm() for _, p in active]).cpu().tolist()
                for (name, _), value in zip(active, norms):
                    gradients[name] = max(gradients.get(name, 0.), float(value))
            torch.nn.utils.clip_grad_norm_(model.parameters(), base.GRAD_CLIP, error_if_nonfinite=True)
            opt.step()
            losses.append([float(t.detach().cpu()) for t in (loss, mse, corr, identity)])
        mean = np.mean(losses, 0)
        entry = {"epoch": epoch, "loss": float(mean[0]), "coefficient_MSE": float(mean[1]),
                 "coefficient_corr_loss": float(mean[2]), "identity_loss": float(mean[3]),
                 "elapsed_seconds": time.monotonic() - start_time}
        history.append(entry)
        print("UNIFIED_EPOCH", json.dumps({"arm": arm, "seed": seed, **entry}), flush=True)
        if epoch in CHECKPOINT_EPOCHS:
            if isinstance(model, UnifiedStudent):
                expected = [f"encoder.blocks.{m}.0.weight" for m in model.encoder.modalities]
                expected += [f"encoder.messages.{r}.source.weight" for r in model.encoder.relations]
                expected += [f"encoder.messages.{r}.attention" for r in model.encoder.relations]
                expected += ["encoder.fusion.0.weight", "student.body.0.weight"]
                if len(model.encoder.relations) > 1:
                    expected.append("encoder.channel_score.weight")
                inactive = [p for p in expected if not gradients.get(p, 0.) > 0]
                if inactive:
                    raise RuntimeError("Required parameters received no task gradient: " + str(inactive))
                entry["max_task_gradient_norm_by_parameter"] = dict(gradients)
            entry["parameter_count"] = sum(p.numel() for p in model.parameters())
            checkpoints[epoch] = save_checkpoint(model, arm, seed, epoch, data, out, history=history)
    del model, opt
    return checkpoints


def aggregate(results, metric):
    baseline = np.asarray([results["baseline@8"][str(s)][metric] for s in SEEDS], np.float64)
    output = {}
    for config, rows in results.items():
        values = np.asarray([rows[str(s)][metric] for s in SEEDS], np.float64)
        delta = values - baseline
        output[config] = {"mean": float(values.mean()), "sample_sd": float(values.std(ddof=1)),
                          "paired_delta_vs_original_baseline": float(delta.mean()),
                          "paired_seed_wins": int((delta > 0).sum()), "n_seeds": len(SEEDS)}
    return output


def select_on_tune(results, arms):
    aggregate_tune = aggregate(results, "tune_PearsonDelta")
    selected_epoch = {"baseline": 8}
    for arm in arms:
        selected_epoch[arm] = max(CHECKPOINT_EPOCHS, key=lambda ep: aggregate_tune[f"{arm}@{ep}"]["mean"])
    representatives = [f"{arm}@{ep}" for arm, ep in selected_epoch.items()]
    ranking = sorted(representatives, key=lambda name: aggregate_tune[name]["mean"], reverse=True)
    eligible = [name for name in ranking if name == "baseline@8" or
                (aggregate_tune[name]["paired_delta_vs_original_baseline"] > 0 and
                 aggregate_tune[name]["paired_seed_wins"] >= 2)]
    return {"selected": eligible[0], "ranking": ranking, "eligible": eligible,
            "selected_epoch_by_arm": selected_epoch, "aggregate_tune": aggregate_tune,
            "canonical_seed": SEEDS[0], "hold_truth_opened": False,
            "q_only_counterfactual_used_for_selection": False}


def verify(args):
    selected = read_json(args.out / "selected.json")
    manifest = read_json(args.out / "manifest.json")
    for path, expected in manifest["files_sha256"].items():
        if base.sha(Path(path)) != expected:
            raise RuntimeError("Input/source changed: " + path)
    checkpoint = args.out / selected["checkpoint"]
    if base.sha(checkpoint) != selected["checkpoint_sha256"]:
        raise RuntimeError("Selected checkpoint changed")
    preprocessing = args.out / "assets/normalizers.npz"
    if base.sha(preprocessing) != manifest["preprocessing_sha256"]:
        raise RuntimeError("Frozen normalization/PCA artifact changed")
    data = prepare(args, args.out / "verification_assets", normalizer_input=preprocessing)
    model = initialize(selected["arm"], selected["seed"], data)
    model.load_state_dict(torch.load(checkpoint, map_location=data["device"], weights_only=False)["state_dict"], strict=True)
    errors = {}
    model.eval()
    with torch.no_grad():
        query_fit, identity_fit, _ = representations(model, selected["arm"], data, "fit")
    with np.load(args.out / "selected_fit_identity.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["perts"].astype(str), data["perts"]["fit"])
        np.testing.assert_array_equal(saved["hgnc_ids"].astype(str), data["hgnc_ids"]["fit"])
        for field, actual in (("identity_z", identity_fit), ("student_query", query_fit)):
            error = float(np.max(np.abs(actual.cpu().numpy() - saved[field])))
            errors["fit_" + field] = error
            if error > 1e-6:
                raise RuntimeError(f"Fresh-process FIT identity replay failed: {field} {error}")
    for split in ("tune", "hold"):
        actual = predict(model, selected["arm"], data, split)
        with np.load(args.out / f"selected_{split}.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(actual["perts"], saved["perts"].astype(str))
            np.testing.assert_array_equal(actual["hgnc_ids"], saved["hgnc_ids"].astype(str))
            for field in PREDICTION_FIELDS:
                error = float(np.max(np.abs(actual[field] - saved[field])))
                errors[split + "_" + field] = error
                if error > 1e-6:
                    raise RuntimeError(f"Fresh-process replay failed: {split}/{field} {error}")
    receipt = {"verified": True, "prediction_tolerance": 1e-6, "max_absolute_errors": errors,
               "selected_checkpoint_sha256": selected["checkpoint_sha256"], "host": platform.node(),
               "github_sha": os.environ.get("GITHUB_SHA"), "run_id": os.environ.get("GITHUB_RUN_ID")}
    base.write_json(args.out / "runner_verification.json", receipt)
    print("UNIFIED_SELECTED_VERIFIED", json.dumps(receipt), flush=True)


def self_test():
    """Tiny semantic tests: direction, missingness, topology and shared identity."""
    device = torch.device("cpu")
    edges = np.array([[0, 2], [1, 1]], np.int64)
    adjacency, degree = normalized_adjacency(edges, 4, device)
    x = torch.tensor([[2.], [99.], [6.], [11.]])
    torch.testing.assert_close(torch.sparse.mm(adjacency, x), torch.tensor([[0.], [4.], [0.], [0.]]))
    assert degree.tolist() == [0, 2, 0, 0]
    torch.manual_seed(123)
    encoder = UnifiedEncoder({"test": 3}, ("grn",))
    features = {"test": torch.randn(4, 3)}
    masks = {"test": torch.tensor([True, True, False, True])}
    edge_tensor = torch.as_tensor(edges)
    first = encoder(features, masks, {"grn": edge_tensor})
    changed = {"test": features["test"].clone()}
    changed["test"][2] = 1e6
    torch.testing.assert_close(first, encoder(changed, masks, {"grn": edge_tensor}))
    reverse = torch.as_tensor(edges[::-1].copy())
    second = encoder(features, masks, {"grn": reverse})
    if torch.allclose(first, second):
        raise AssertionError("Directed topology did not affect embeddings")
    (first * torch.randn_like(first)).sum().backward()
    if encoder.messages["grn"].source.weight.grad is None:
        raise AssertionError("Graph message disconnected from task")
    unified = UnifiedStudent({"test": 3}, ("grn",))
    assets = {"features": features, "masks": masks, "adjacency": {"grn": edge_tensor}}
    q, z = unified(assets, torch.tensor([0, 1]))
    assert z.shape == (4, 128) and q.shape == (2, 128)
    assert unified.student.body[0].in_features == 128
    assert not any("family" in name for name, _ in unified.named_parameters())
    keys = F.normalize(torch.randn(2, 128), dim=1)
    scores = retrieval_logits(q, z[:2], z[:2], keys, self_idx=torch.tensor([0, 1]))
    assert torch.isneginf(scores.diag()).all()
    segment_scores = torch.tensor([1., 1001., 2., 1002., -7.], requires_grad=True)
    destinations = torch.tensor([0, 1, 0, 1, 3])
    alpha = incoming_softmax(segment_scores, destinations, 4)
    torch.testing.assert_close(alpha, torch.tensor([.26894143, .26894143, .7310586, .7310586, 1.]))
    sums = torch.zeros(4).index_add_(0, destinations, alpha)
    torch.testing.assert_close(sums, torch.tensor([1., 1., 0., 1.]))
    (alpha * torch.arange(5)).sum().backward()
    assert torch.isfinite(segment_scores.grad).all() and segment_scores.grad.abs().sum() > 0
    print("UNIFIED_SELF_TEST_PASSED", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--asset-metadata", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--control", type=Path, default=CONTROL)
    parser.add_argument("--stack", type=Path, default=SOURCE / "stack")
    parser.add_argument("--freeze", type=Path, default=Path("configs/frozen_direct_mil_1500_clean_2026-09-25.json"))
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.assets is not None and args.assets.is_dir():
        directory = args.assets
        args.assets = directory / "assets.npz"
        if args.asset_metadata is None:
            args.asset_metadata = directory / "metadata.json"
    if not all((args.out, args.assets, args.asset_metadata)):
        parser.error("--out and --assets DIR, or --out/--assets NPZ/--asset-metadata JSON, are required")
    if args.verify:
        verify(args)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "predeclared_policy.json").exists():
        raise RuntimeError("Output already contains an experiment policy; choose a fresh run directory")
    asset_metadata = read_json(args.asset_metadata)
    arms = [a for a in ARM_ORDER if a == "aligned_legacy" or a in asset_metadata["arms"]]
    policy = {"arms": arms, "seeds": list(SEEDS), "checkpoint_epochs": list(CHECKPOINT_EPOCHS),
              "canonical_seed": SEEDS[0], "max_new_fits": len(arms) * len(SEEDS),
              "selection": "Within each arm select epoch by greatest mean TUNE; choose greatest mean TUNE among representatives exceeding original baseline mean and beating it in >=2/3 matched seeds, or retain baseline. Ties retain earlier arm/epoch. Fixed canonical seed, never best seed.",
              "training": {"temperature": .20, "auxiliary_identity_cosine_weight": 4., "self_donation_excluded": True,
                           "loss": "coefficient_MSE + .2*(1-coefficient_corr) + (1-cos(query,teacher))",
                           "learning_rate": base.LR, "weight_decay": base.WD, "batch_size": base.BATCH,
                           "gradient_clip": base.GRAD_CLIP, "epochs": CHECKPOINT_EPOCHS[-1]},
              "inference": {"temperature": .20, "auxiliary_identity_cosine_weight": 4., "all_fit_donors": True},
              "q_only": "Saved inference-only counterfactual; never used for selection",
              "node_features": "External priors only; no response seeds, Family64 or fixed PPI append in unified arms",
              "teacher_decoder_memory_control_shift_frozen": True,
              "graph": "One GATv2 layer per binary relation, all-node self loops, node-to-channel softmax and final MLP; shared descriptors are an inductive adaptation of TxPert GAT-Hybrid",
              "normalization": "FIT-only observed modality rows",
              "alphagenome_primary_features": "All spatial-position/track columns retained after log1p; no PCA or pooling, separate D->128->64 MLP per modality",
              "alphagenome_pca_comparator": "Only ag_pca_ppi uses four deterministic FIT-only PCA64 projections of the same normalized full AG blocks; no whitening or output standardization; same PPI GAT-Hybrid and objective",
              "missing_features": "Zero before/after modality MLP with explicit presence indicator",
              "unavailable_arms": {a: asset_metadata.get("unavailable_arms", {}).get(a, "Required genuine artifacts unavailable")
                                   for a in ARM_ORDER if a not in arms},
              "budget_comparison": "Original control is its frozen eight-epoch checkpoint. Aligned legacy and unified arms all receive 32 epochs with the same 8/16/32 selection schedule; report matched epoch8 separately.",
              "hold_truth_opened": False, "asset_metadata_sha256": base.sha(args.asset_metadata)}
    base.write_json(args.out / "predeclared_policy.json", policy)
    data = prepare(args, args.out / "assets")
    manifest = {"files_sha256": data["hashes"], "github_sha": os.environ.get("GITHUB_SHA"),
                "run_id": os.environ.get("GITHUB_RUN_ID"), "host": platform.node(), "torch": torch.__version__,
                "numpy": np.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(data["device"]),
                "shift_penalty": data["shift_penalty"], "assets": data["assets"]["audit"],
                "arm_specs": data["assets"]["arms"], "policy_sha256": base.sha(args.out / "predeclared_policy.json"),
                "preprocessing_sha256": base.sha(args.out / "assets/normalizers.npz")}
    base.write_json(args.out / "manifest.json", manifest)
    results = cached_controls(args, data)
    for arm in arms:
        for seed in SEEDS:
            checkpoints = train(arm, seed, data, args.out)
            for epoch, row in checkpoints.items():
                results.setdefault(f"{arm}@{epoch}", {})[str(seed)] = row
    freeze = select_on_tune(results, arms)
    freeze["results"] = results
    base.write_json(args.out / "tune_freeze.json", freeze)
    config = freeze["selected"]
    canonical = results[config][str(SEEDS[0])]
    shutil.copyfile(canonical["checkpoint"], args.out / "selected.pt")
    shutil.copyfile(Path(canonical["checkpoint"]).parent / "fit_identity.npz", args.out / "selected_fit_identity.npz")
    for split in ("tune", "hold"):
        shutil.copyfile(Path(canonical["checkpoint"]).parent / f"{split}.npz", args.out / f"selected_{split}.npz")
    selected = {"configuration": config, "arm": canonical["arm"], "seed": SEEDS[0], "epoch": canonical["epoch"],
                "checkpoint": "selected.pt", "checkpoint_sha256": base.sha(args.out / "selected.pt"),
                "source_checkpoint": str(Path(canonical["checkpoint"]).relative_to(args.out)),
                "mean_tune_PearsonDelta": freeze["aggregate_tune"][config]["mean"],
                "canonical_tune_PearsonDelta": canonical["tune_PearsonDelta"],
                "manifest_sha256": base.sha(args.out / "manifest.json"),
                "tune_freeze_sha256": base.sha(args.out / "tune_freeze.json"),
                "hold_truth_opened": False, "status": "FROZEN_EXPERIMENTAL_CANDIDATE",
                "production_promotion": False, "inference": policy["inference"],
                "identity_source": "frozen Family64 + original176 student" if canonical["arm"] in ("baseline", "aligned_legacy") else "unified learned128 in both student and auxiliary cosine"}
    base.write_json(args.out / "selected.json", selected)
    print("UNIFIED_TUNE_FREEZE", json.dumps(selected), flush=True)
    with np.load(data["scoring"], allow_pickle=False) as z:
        truth_hold = np.asarray(z["global_delta_hold"], np.float32)
        np.testing.assert_array_equal(z["perts_hold"].astype(str), data["perts"]["hold"])
    row_scores = {}
    for name, seed_rows in results.items():
        scores = []
        for seed in SEEDS:
            row = seed_rows[str(seed)]
            folder = Path(row["checkpoint"]).parent
            with np.load(folder / "hold.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["perts"].astype(str), data["perts"]["hold"])
                pred = np.asarray(z["gene_delta"], np.float32)
                row["hold_PearsonDelta"] = float(pearson_delta(pred, truth_hold))
                row["hold_q_only_PearsonDelta"] = float(pearson_delta(z["gene_delta_q_only"], truth_hold))
                scores.append(pearson_rows(pred, truth_hold))
            base.write_json(folder / "result.json", row)
        row_scores[name] = np.stack(scores)
    np.savez_compressed(args.out / "hold_row_scores.npz", perts=data["perts"]["hold"], seeds=np.asarray(SEEDS), **row_scores)
    aggregate_hold = aggregate(results, "hold_PearsonDelta")
    uncertainty = {name: paired_uncertainty(value, row_scores["baseline@8"]) for name, value in row_scores.items()}
    summary = {"selected_before_hold": config, "selected_epoch_by_arm": freeze["selected_epoch_by_arm"],
               "canonical_seed": SEEDS[0], "new_fits": len(arms) * len(SEEDS), "results": results,
               "aggregate_tune": freeze["aggregate_tune"], "aggregate_hold": aggregate_hold,
               "aggregate_tune_q_only": aggregate(results, "tune_q_only_PearsonDelta"),
               "aggregate_hold_q_only": aggregate(results, "hold_q_only_PearsonDelta"),
               "hold_paired_uncertainty": uncertainty, "selected_canonical_seed": canonical,
               "selection_file_sha256": base.sha(args.out / "selected.json"),
               "scope": "Student-seed robustness only; teacher/split fixed. HOLD is a repeatedly observed development set, not an independent test. q-only is a diagnostic, not a selectable model.",
               "unavailable_arms": policy["unavailable_arms"], "out": str(args.out)}
    base.write_json(args.out / "summary.json", summary)
    print("UNIFIED_FINAL", json.dumps({"selected": config, "aggregate_tune": freeze["aggregate_tune"],
                                      "aggregate_hold": aggregate_hold, "canonical_seed": canonical}), flush=True)


if __name__ == "__main__":
    main()
