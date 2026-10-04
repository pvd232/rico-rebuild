"""Frozen-model mechanism diagnostics; tensor results stay on the model device.

No optimizer, response-label loading, checkpoint selection, or parameter update
occurs here. The caller freezes policy, loads models/data, materializes tensors
at its artifact boundary, and scores predictions against permitted truth.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math

import torch
from torch import nn
import torch.nn.functional as F

SPLITS = ("fit", "tune", "hold")
SHUFFLE_SEEDS = (7001, 7002, 7003)


@contextmanager
def preserve_modes(model):
    modes = [(module, module.training) for module in model.modules()]
    try:
        yield
    finally:
        for module, flag in modes:
            module.training = flag


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(int(seed))


def geometry(value):
    """Exact variance/energy and mean cosine without an N-by-N pair matrix."""
    x = value.detach().double()
    mean = x.mean(0)
    centered = x - mean
    gram = centered.T @ centered
    energy = x.square().sum()
    variance = centered.square().sum()
    spectrum = torch.linalg.eigvalsh(gram).clamp_min(0).flip(0)
    largest = spectrum[0]
    unit = F.normalize(x, dim=1)
    pairs = len(x) * (len(x) - 1)
    return {"centered_variance_energy": variance / len(x),
            "total_mean_squared_norm": energy / len(x),
            "mean_vector_squared_norm": mean.square().sum(),
            "centered_fraction_of_total_energy": variance / energy.clamp_min(1e-30),
            "centered_stable_rank": variance / largest.clamp_min(1e-30),
            "centered_normalized_energy_spectrum": spectrum / spectrum.sum().clamp_min(1e-30),
            "centered_top_energy_fractions": {str(k): spectrum[:k].sum() / spectrum.sum().clamp_min(1e-30)
                                             for k in (1, 2, 4, 8, 16)},
            "coordinate_std_mean": centered.square().mean(0).sqrt().mean(),
            "mean_pairwise_cosine": ((unit.sum(0).square().sum() - unit.square().sum()) / max(pairs, 1)),
            "zero_norm_rows": (x.norm(dim=1) == 0).sum()}


def difference(actual, reference):
    delta = actual - reference
    return {"RMS": delta.square().mean().sqrt(), "maximum_absolute": delta.abs().max(),
            "mean_row_L2": delta.norm(dim=1).mean(),
            "relative_Frobenius": delta.norm() / reference.norm().clamp_min(1e-30)}


def row_jaccard(left, right):
    intersection = (left & right).sum(1)
    union = (left | right).sum(1)
    return intersection.to(torch.float64) / union.clamp_min(1)


def selection_mask(probability, sparse):
    if not sparse:
        return torch.ones_like(probability, dtype=torch.bool)
    hard = probability > 1. / probability.shape[1]
    empty = ~hard.any(1)
    return hard | (empty[:, None] & F.one_hot(probability.argmax(1), probability.shape[1]).bool())


def within_split_permutation(indices, n, device, seed):
    permutation = torch.arange(n, device=device)
    rng = generator(device, seed)
    for split in SPLITS:
        rows = indices[split]
        permutation[rows] = rows[torch.randperm(len(rows), device=device, generator=rng)]
    return permutation


def distinct_query_partners(indices, n, device, seed):
    """A seeded cyclic pairing avoids self-pairs in between-query statistics."""
    permutation = torch.arange(n, device=device)
    rng = generator(device, seed)
    for split in SPLITS:
        rows = indices[split]
        if len(rows) < 2:
            raise ValueError("Between-query diagnostics require at least two rows per split")
        ordered = rows[torch.randperm(len(rows), device=device, generator=rng)]
        permutation[ordered] = ordered.roll(1)
    return permutation


@torch.no_grad()
def graph_snapshot(model, data, seed):
    """Run the graph once, capturing the fused input and each layer output."""
    captured, handles = [], []
    handles.append(model.fusion.register_forward_hook(lambda module, args, output: captured.append(output)))
    for layer in model.layers:
        handles.append(layer.register_forward_hook(lambda module, args, output: captured.append(output[0])))
    try:
        node, weights, active = model.encode(data["blocks"], data["masks"], data["edges"])
    finally:
        for handle in handles:
            handle.remove()
    if len(captured) != len(model.layers) + 1:
        raise RuntimeError("Graph layer capture is incomplete")
    n, device = len(node), node.device
    left = torch.randperm(n, device=device, generator=generator(device, seed + 3101))
    right = left.roll(1)
    topology = getattr(data["edges"], "relations", data["edges"])
    report = {}
    for index, value in enumerate(captured):
        unit = F.normalize(value.detach(), dim=1)
        sampled = (unit[left] * unit[right]).sum(1)
        by_split = {s: geometry(value[data["indices"][s]]) for s in SPLITS}
        edge_cosines = {}
        for relation, edge in topology.items():
            src, dst = edge[:2]
            keep = src != dst
            src, dst = src[keep], dst[keep]
            if src.numel():
                edge_cosines[relation] = (unit[src] * unit[dst]).sum(1).mean()
        report[str(index)] = {"all": geometry(value), "by_split": by_split,
                              "sampled_distinct_pair_cosine_quantiles": torch.quantile(sampled, sampled.new_tensor([.05, .5, .95])),
                              "directed_edge_mean_cosine": edge_cosines}
    return node, {"layers": report, "relation_weights_mean_by_layer": weights.mean(1),
                  "inactive_relation_mass_max": weights.masked_fill(active[None], 0).abs().max()}


def readout(model, node, context, data):
    """Jointly rebuild every query and FIT donor identity after intervention."""
    z = model.identity_norm(node + model.context_projection(context))
    query = F.normalize(model.student(torch.cat((z, data["controls"]), 1)), dim=1)
    fit_z = F.normalize(z[data["indices"]["fit"]], dim=1)
    coefficients = data["memory"].new_empty((len(node), data["memory"].shape[1]))
    weights = data["memory"].new_empty((len(node), len(data["memory"])))
    centered_logits = torch.empty_like(weights)
    # Match the original split-by-split GEMM shapes and operation order.
    for split in SPLITS:
        rows = data["indices"][split]
        logits = F.normalize(query[rows], dim=1) @ data["keys"].T / .20
        logits = logits + 4. * (F.normalize(z[rows], dim=1) @ fit_z.T)
        if split == "fit":
            logits = logits.clone()
            diag = torch.arange(len(rows), device=rows.device)
            logits[diag, diag] = -torch.inf
        finite = torch.isfinite(logits)
        mean_logit = logits.masked_fill(~finite, 0).sum(1, keepdim=True) / finite.sum(1, keepdim=True)
        centered_logits[rows] = (logits - mean_logit).masked_fill(~finite, 0)
        weights[rows] = logits.softmax(1)
        coefficients[rows] = weights[rows] @ data["memory"]
    return {"coefficients": coefficients, "identity_z": z, "student_query": query,
            "_centered_logits": centered_logits, "_donor_weights": weights}


def split_outputs(values, data):
    output = {}
    for split in SPLITS:
        rows = data["indices"][split]
        output[split] = {"perts": data["perts"][split], **{name: value[rows] for name, value in values.items() if not name.startswith("_")}}
        if split != "fit":
            shift = data["shift_t"][split]
            output[split]["gene_delta"] = output[split]["coefficients"] @ data["decoder_t"].T + shift
    return output


def score_matrix(selector, node, text):
    structural = selector.node_norm(selector.node_projection(node))
    present = (text.abs().sum(1, keepdim=True) > 0).to(text.dtype)
    semantic = selector.query_norm(selector.query_projection(torch.cat((text, present), 1)))
    chunks = []
    for start in range(0, len(text), selector.chunk_size):
        combined = structural[None] + semantic[start:start + selector.chunk_size, None]
        chunks.append(selector.score(torch.tanh(combined)).squeeze(-1))
    return torch.cat(chunks)


def score_decomposition(logits):
    # Per-query additive constants cancel in softmax, so use row-centered scores
    # as the denominator. Node popularity and interaction are orthogonal here.
    x = logits.double()
    centered = x - x.mean(1, keepdim=True)
    popularity = centered.mean(0, keepdim=True)
    interaction = centered - popularity
    denominator = centered.square().sum().clamp_min(1e-30)
    return {"interaction_fraction": interaction.square().sum() / denominator,
            "node_popularity_fraction": len(x) * popularity.square().sum() / denominator,
            "softmax_relevant_RMS": centered.square().mean().sqrt(),
            "interaction_RMS": interaction.square().mean().sqrt(),
            "node_popularity_RMS": popularity.square().mean().sqrt(),
            "interaction_to_unit_Gumbel_SD": interaction.square().mean().sqrt() / (math.pi / math.sqrt(6.)),
            "row_constant_score_SD": x.mean(1).std(unbiased=False)}


@torch.no_grad()
def score_diagnostics(model, arm, node, context, probability, data, seed):
    selector = model.context_selector
    sparse = arm != "dense"
    rows = torch.arange(len(node), device=node.device)
    logits = score_matrix(selector, node, data["genept"])
    permutation = within_split_permutation(data["indices"], len(node), node.device, seed + 3201)
    shuffled_text = data["genept"][permutation]
    shuffled_logits = score_matrix(selector, node, shuffled_text)
    shuffled_context, shuffled_probability, _, _ = selector(node, shuffled_text, rows, sparse=sparse)
    mask = selection_mask(probability, sparse)
    shuffled_mask = selection_mask(shuffled_probability, sparse)
    shift = logits - logits.mean(1, keepdim=True)
    shuffled_shift = shuffled_logits - shuffled_logits.mean(1, keepdim=True)
    return {"pre_Gumbel": score_decomposition(logits),
            "probability_reconstruction_max_error": (F.softmax(logits / selector.temperature, 1) - probability).abs().max(),
            "within_split_text_shuffle": {"scores": difference(shuffled_shift, shift),
                "probability": difference(shuffled_probability, probability), "context": difference(shuffled_context, context),
                "selected_Jaccard_by_split": {s: row_jaccard(mask, shuffled_mask)[data["indices"][s]].mean() for s in SPLITS}},
            "context_by_split": {s: geometry(context[data["indices"][s]]) for s in SPLITS}}


@torch.no_grad()
def conditional_monte_carlo(model, arm, node, context, probability, baseline, data, seed, samples=16):
    """Average predictions after full donor/query readout, never embeddings."""
    sparse = arm != "dense"
    rows = torch.arange(len(node), device=node.device)
    selector = model.context_selector
    rng = generator(node.device, seed + 3301)
    deterministic_mask = selection_mask(probability, sparse)
    coefficients, count_rows, fallback_rows, donor_weights = [], [], [], []
    jaccard_deterministic, jaccard_consecutive, jaccard_queries = [], [], []
    context_changes, context_variance = [], []
    previous = None
    query_permutation = distinct_query_partners(data["indices"], len(node), node.device, seed + 3302)
    with preserve_modes(model):
        model.eval()  # In particular, graph and student dropout stay disabled.
        selector.train()  # Only sparse=True causes Gumbel sampling.
        for _ in range(samples):
            sampled_context, sampled_probability, counts, fallback = selector(node, data["genept"], rows, sparse, rng)
            sampled_mask = selection_mask(sampled_probability, sparse)
            sampled_readout = readout(model, node, sampled_context, data)
            coefficients.append(sampled_readout["coefficients"])
            donor_weights.append(sampled_readout["_donor_weights"])
            count_rows.append(counts)
            fallback_rows.append(fallback)
            jaccard_deterministic.append(row_jaccard(sampled_mask, deterministic_mask))
            if previous is not None:
                jaccard_consecutive.append(row_jaccard(sampled_mask, previous))
            jaccard_queries.append(row_jaccard(sampled_mask, sampled_mask[query_permutation]))
            context_changes.append((sampled_context - context).square().mean(1))
            context_variance.append(sampled_context)
            previous = sampled_mask
    stacked = torch.stack(coefficients)
    weights_stacked = torch.stack(donor_weights)
    mean_weights = weights_stacked.mean(0)
    mean = stacked.mean(0)
    count_tensor = torch.stack(count_rows)
    context_tensor = torch.stack(context_variance)
    report = {"samples": samples, "scope": "fixed encoded graph; graph/student dropout off; full query and donor context draw shared per prediction",
              "variance_convention": "empirical variance of saved draws with divisor samples (unbiased=False), not an unbiased population variance estimate",
              "dense_control": not sparse, "comparison": "consecutive draws for within-query Jaccard; seeded within-split query permutation for between-query Jaccard",
              "by_split": {}}
    # Decode one draw at a time to avoid a samples-by-nodes-by-genes allocation.
    gene_variance = mean.new_zeros(len(node))
    for draw in stacked:
        gene_variance += ((draw - mean) @ data["decoder_t"].T).square().mean(1) / samples
    gene_mean_drift = ((mean - baseline["coefficients"]) @ data["decoder_t"].T).square().mean(1)
    for split in SPLITS:
        idx = data["indices"][split]
        report["by_split"][split] = {
            "sampled_count_quantiles": torch.quantile(count_tensor[:, idx].float().flatten(), mean.new_tensor([0., .25, .5, .75, 1.])),
            "deterministic_count_quantiles": torch.quantile(deterministic_mask[idx].sum(1).float(), mean.new_tensor([0., .25, .5, .75, 1.])),
            "fallback_fraction": torch.stack(fallback_rows)[:, idx].float().mean(),
            "within_query_consecutive_Jaccard": torch.stack(jaccard_consecutive)[:, idx].mean(),
            "sample_vs_deterministic_Jaccard": torch.stack(jaccard_deterministic)[:, idx].mean(),
            "between_query_Jaccard": torch.stack(jaccard_queries)[:, idx].mean(),
            "deterministic_between_query_Jaccard": row_jaccard(deterministic_mask, deterministic_mask[query_permutation])[idx].mean(),
            "context_draw_variance_per_coordinate": context_tensor[:, idx].var(0, unbiased=False).mean(),
            "context_draw_MSE_from_deterministic": torch.stack(context_changes)[:, idx].mean(),
            "coefficient_draw_variance_per_coordinate": stacked[:, idx].var(0, unbiased=False).mean(),
            "donor_weight_draw_variance_per_coordinate": weights_stacked[:, idx].var(0, unbiased=False).mean(),
            "donor_weight_mean_drift_RMS": (mean_weights[idx] - baseline["_donor_weights"][idx]).square().mean().sqrt(),
            "donor_weight_mean_total_variation_from_deterministic": .5 * (mean_weights[idx] - baseline["_donor_weights"][idx]).abs().sum(1).mean(),
            "mean_weight_readout_reconstruction_max_error": (mean_weights[idx] @ data["memory"] - mean[idx]).abs().max(),
            "coefficient_mean_drift_RMS": (mean[idx] - baseline["coefficients"][idx]).square().mean().sqrt(),
            "gene_draw_variance_per_coordinate": gene_variance[idx].mean(),
            "gene_mean_drift_RMS": gene_mean_drift[idx].mean().sqrt()}
    return {"coefficients": mean}, report, stacked


@torch.no_grad()
def projector_diagnostics(model, data, seed):
    """Recover the seed's actual initialization without changing global RNG."""
    device = data["controls"].device
    devices = list(range(torch.cuda.device_count())) if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed + 23)
        initial = type(model)({name: data["blocks"][name].shape[1] for name in model.modalities},
                              hidden=model.identity_norm.normalized_shape[0], layers=len(model.layers),
                              heads=model.layers[0].messages["ppi"].heads, dropout=model.layers[0].dropout.p)
        weight = initial.delta_projection.weight.detach().to(device)
    target = data["signed_deg"]
    initial_values = F.linear(target, weight)
    trained_values = model.project_delta(target)
    return {"initial": geometry(initial_values), "trained": geometry(trained_values),
            "projected_change": difference(trained_values, initial_values),
            "weight_change_Frobenius": (model.delta_projection.weight.detach() - weight).norm()}


def component_gradients(model, arm, data, seed):
    """One identical FIT forward, no backward accumulation or optimizer step."""
    from rico.experiments.archive import direct_mil_sparse_hetero_panel as panel
    device = data["controls"].device
    devices = list(range(torch.cuda.device_count())) if device.type == "cuda" else []
    names, parameters = zip(*[(name, parameter) for name, parameter in model.named_parameters()
                              if name.startswith(("blocks.", "fusion.", "layers.", "context_selector."))])
    group_indices = {"encoder": [i for i, name in enumerate(names) if not name.startswith("context_selector.")],
                     "selector": [i for i, name in enumerate(names) if name.startswith("context_selector.")]}
    idx = torch.arange(min(128, len(data["memory"])), device=device)
    with preserve_modes(model), torch.random.fork_rng(devices=devices), torch.enable_grad():
        torch.manual_seed(seed + 3401)
        model.train()
        sampler = generator(device, seed + 3402)
        representation = panel.forward(model, arm, data, data["indices"]["fit"], sampler)
        terms = panel.loss_terms(model, "sparse_adapert", data, idx, representation)
        weighted = {"base": terms["coefficient_MSE"] + .2 * terms["coefficient_corr"] + terms["teacher_identity"],
                    "nonDEG": .01 * terms["nonDEG_Huber_sum"], "alignment": .1 * terms["signed_DEG_alignment"]}
        gradients = {key: torch.autograd.grad(value, parameters, retain_graph=True, allow_unused=True)
                     for key, value in weighted.items()}
        report = {"FIT_rows": len(idx), "forward": "one shared training-mode forward; identical dropout and Gumbel draws for all components",
                  "FIT_local_indices": idx.detach(), "graph_query_indices": data["indices"]["fit"][idx].detach(),
                  "auxiliary_losses_counterfactual": arm != "sparse_adapert", "preclip": True,
                  "excluded_parameters": "delta_projection, student, context_projection, identity_norm",
                  "weighted_losses": {key: value.detach() for key, value in weighted.items()}, "groups": {}}
        for group, positions in group_indices.items():
            norms = {key: torch.stack([g[i].square().sum() if g[i] is not None else weighted[key].new_zeros(())
                                     for i in positions]).sum().sqrt() for key, g in gradients.items()}
            cosines = {}
            for left, right in (("base", "nonDEG"), ("base", "alignment"), ("nonDEG", "alignment")):
                dots = [((gradients[left][i] * gradients[right][i]).sum()) for i in positions
                        if gradients[left][i] is not None and gradients[right][i] is not None]
                dot = torch.stack(dots).sum() if dots else weighted[left].new_zeros(())
                denominator = norms[left] * norms[right]
                cosines[left + "_vs_" + right] = {"cosine": dot / denominator.clamp_min(1e-30), "defined": denominator > 0}
            report["groups"][group] = {"norms": norms, "cosines": cosines,
                "nonDEG_norm_over_base": norms["nonDEG"] / norms["base"].clamp_min(1e-30),
                "alignment_norm_over_base": norms["alignment"] / norms["base"].clamp_min(1e-30)}
    return report


@torch.no_grad()
def diagnose(model, arm, data, seed, heavy=False):
    """Return GPU tensor predictions/reports; never read response truth arrays."""
    if arm not in ("dense", "sparse", "sparse_adapert"):
        raise ValueError(arm)
    # Transfer the fixed control correction only once, outside interventions and
    # Monte Carlo draws. Do not mutate the caller's shared data dictionary.
    data = {**data, "shift_t": {s: torch.as_tensor(data["shifts"][s], device=data["controls"].device,
                                                 dtype=data["memory"].dtype) for s in ("tune", "hold")}}
    with preserve_modes(model):
        model.eval()
        node, graph_report = graph_snapshot(model, data, seed)
        rows = torch.arange(len(node), device=node.device)
        context, probability, counts, fallback = model.context_selector(node, data["genept"], rows, arm != "dense")
        contexts = {"baseline": context,
                    "fit_mean": context[data["indices"]["fit"]].mean(0, keepdim=True).expand_as(context)}
        for number, offset in enumerate(SHUFFLE_SEEDS):
            permutation = within_split_permutation(data["indices"], len(node), node.device, seed + offset)
            contexts["shuffle" + str(number)] = context[permutation]
        contexts["zero"] = torch.zeros_like(context)
        outputs, global_values, lesion_report = {}, {}, {}
        for variant, changed in contexts.items():
            values = readout(model, node, changed, data)
            global_values[variant] = values
            outputs[variant] = split_outputs(values, data)
            if variant != "baseline":
                lesion_report[variant] = {}
                for split in SPLITS:
                    idx = data["indices"][split]
                    reference = global_values["baseline"]
                    finite_logit_change = difference(values["_centered_logits"][idx], reference["_centered_logits"][idx])
                    # FIT masked diagonal entries were replaced by zero above;
                    # remove those entries from the RMS denominator as well.
                    if split == "fit":
                        donors = len(data["memory"])
                        finite_logit_change["RMS"] *= math.sqrt(donors / max(donors - 1, 1))
                    lesion_report[variant][split] = {
                        "context": difference(changed[idx], context[idx]),
                        "query": difference(values["student_query"][idx], reference["student_query"][idx]),
                        "centered_finite_logits": finite_logit_change,
                        "donor_weights": difference(values["_donor_weights"][idx], reference["_donor_weights"][idx]),
                        "donor_weight_total_variation_mean": .5 * (values["_donor_weights"][idx] - reference["_donor_weights"][idx]).abs().sum(1).mean(),
                        "coefficients": difference(values["coefficients"][idx], reference["coefficients"][idx])}
        report = {"graph": graph_report, "lesions": lesion_report,
                  "selector": score_diagnostics(model, arm, node, context, probability, data, seed),
                  "target_projection": projector_diagnostics(model, data, seed),
                  "deterministic_counts": {s: torch.quantile(counts[data["indices"][s]].float(), node.new_tensor([0., .25, .5, .75, 1.])) for s in SPLITS},
                  "deterministic_fallback_fraction": fallback.float().mean(),
                  "random_seeds": {"context_shuffles": [seed + offset for offset in SHUFFLE_SEEDS],
                                   "graph_pair_sample": seed + 3101, "text_shuffle": seed + 3201,
                                   "MC_sampler": seed + 3301, "MC_query_pairs": seed + 3302,
                                   "gradient_Torch": seed + 3401, "gradient_sampler": seed + 3402},
                  "lesion_scope": "each intervention changes every graph-node context before both query and FIT-donor identities are recomputed"}
        if heavy:
            mc, mc_report, samples = conditional_monte_carlo(model, arm, node, context, probability, global_values["baseline"], data, seed)
            outputs["mc_mean"] = split_outputs(mc, data)
            report["conditional_MC"] = mc_report
            report["_mc_coefficients"] = samples  # caller saves as a separate array, not JSON
            report["component_gradients"] = component_gradients(model, arm, data, seed)
    return outputs, report


def self_test():
    """CPU fixtures verify formulas and joint intervention semantics."""
    torch.manual_seed(41)
    x = torch.tensor([[1., 2., -1.], [3., -2., 1.], [-1., 1., 4.]], dtype=torch.float64)
    stats = geometry(x)
    centered = x - x.mean(0)
    singular = torch.linalg.svdvals(centered)
    direct_cos = F.normalize(x, dim=1) @ F.normalize(x, dim=1).T
    expected = direct_cos[~torch.eye(len(x), dtype=torch.bool)].mean()
    torch.testing.assert_close(stats["mean_pairwise_cosine"], expected)
    torch.testing.assert_close(stats["centered_stable_rank"], singular.square().sum() / singular[0].square())
    torch.testing.assert_close(stats["centered_variance_energy"] + stats["mean_vector_squared_norm"], stats["total_mean_squared_norm"])
    additive = torch.tensor([[1.], [2.], [-3.]]) + torch.tensor([[4., -2., 1., 0.]])
    decomp = score_decomposition(additive)
    torch.testing.assert_close(decomp["interaction_fraction"], torch.zeros((), dtype=torch.float64))
    torch.testing.assert_close(decomp["node_popularity_fraction"], torch.ones((), dtype=torch.float64))
    interaction = additive + torch.tensor([[1., -1., 0., 0.], [-1., 1., 0., 0.], [0., 0., 0., 0.]])
    decomp = score_decomposition(interaction)
    torch.testing.assert_close(decomp["interaction_fraction"] + decomp["node_popularity_fraction"], torch.ones((), dtype=torch.float64))
    assert decomp["interaction_fraction"] > 0
    class Fixture(nn.Module):
        def __init__(self):
            super().__init__()
            self.identity_norm = nn.Identity()
            self.context_projection = nn.Identity()
            self.student = nn.Linear(5, 3, bias=False)
    model = Fixture().eval()
    node, context = torch.randn(6, 3), torch.randn(6, 3)
    data = {"indices": {"fit": torch.tensor([0, 2, 5]), "tune": torch.tensor([1, 4]), "hold": torch.tensor([3])},
            "controls": torch.randn(6, 2), "keys": F.normalize(torch.randn(3, 3), dim=1), "memory": torch.randn(3, 2)}
    baseline = readout(model, node, context, data)
    modified = context.clone()
    modified[data["indices"]["fit"]] += torch.tensor([2., -3., 1.])
    joint = readout(model, node, modified, data)
    torch.testing.assert_close(joint["student_query"][data["indices"]["tune"]], baseline["student_query"][data["indices"]["tune"]])
    assert (joint["coefficients"][data["indices"]["tune"]] - baseline["coefficients"][data["indices"]["tune"]]).abs().max() > 1e-5
    permutation = within_split_permutation(data["indices"], 6, torch.device("cpu"), 71)
    for rows in data["indices"].values():
        assert torch.equal(permutation[rows].sort().values, rows.sort().values)
    left = torch.tensor([[1, 1, 0], [0, 1, 0]], dtype=torch.bool)
    right = torch.tensor([[1, 0, 1], [0, 1, 0]], dtype=torch.bool)
    torch.testing.assert_close(row_jaccard(left, right), torch.tensor([1. / 3, 1.], dtype=torch.float64))
    # Exercise the actual selector/model on a small graph. A standalone run
    # needs the reviewed model module beside this file or installed in rico.
    try:
        from rico.experiments.archive import direct_mil_sparse_hetero_model as architecture
    except ModuleNotFoundError:
        import direct_mil_sparse_hetero_model as architecture
    n = 12
    small = architecture.Model({"prior": 4}, hidden=8, layers=1, heads=2, dropout=.2).eval()
    empty = torch.empty(0, dtype=torch.long)
    edges = {r: (empty, empty, torch.empty(0)) for r in architecture.RELATIONS}
    edges["ppi"] = (torch.arange(n), torch.arange(n).roll(1), torch.ones(n))
    fixture = {"blocks": {"prior": torch.randn(n, 4)}, "masks": {"prior": torch.ones(n, dtype=torch.bool)},
               "edges": architecture.prepare_edges(edges, n, torch.device("cpu")),
               "indices": {"fit": torch.arange(6), "tune": torch.arange(6, 9), "hold": torch.arange(9, 12)},
               "controls": torch.randn(n, 64).softmax(1), "genept": torch.randn(n, 1536),
               "keys": F.normalize(torch.randn(6, 8), dim=1), "memory": torch.randn(6, 4),
               "decoder_t": torch.randn(5, 4), "signed_deg": torch.randn(6, 5000)}
    state_before = {name: value.detach().clone() for name, value in small.state_dict().items()}
    rng_before = torch.get_rng_state().clone()
    projector_diagnostics(small, fixture, 123460)
    assert torch.equal(rng_before, torch.get_rng_state()), "Projector reconstruction changes global RNG"
    with torch.no_grad():
        graph, _, _ = small.encode(fixture["blocks"], fixture["masks"], fixture["edges"])
        for arm in ("dense", "sparse"):
            context, probability, _, _ = small.context_selector(graph, fixture["genept"], torch.arange(n), arm != "dense")
            baseline = readout(small, graph, context, fixture)
            rng_before = torch.get_rng_state().clone()
            _, report, draws = conditional_monte_carlo(small, arm, graph, context, probability, baseline, fixture, 123460, samples=4)
            assert torch.equal(rng_before, torch.get_rng_state()), "Conditional MC changes global RNG"
            assert not small.training and not small.context_selector.training, "Conditional MC changed model mode"
            if arm == "dense":
                assert torch.equal(draws[0], draws[-1]), "Dense control samples noise"
            else:
                assert (draws[0] - draws[-1]).abs().max() > 1e-6, "Sparse selector did not sample noise"
            for split in SPLITS:
                assert report["by_split"][split]["mean_weight_readout_reconstruction_max_error"] < 2e-6
    for name, value in small.state_dict().items():
        assert torch.equal(value, state_before[name]), "Diagnostic mutated model state: " + name
    result = {"passed": True, "geometry_matches_explicit_pairs_and_SVD": True,
              "score_interaction_orthogonal_decomposition": True,
              "FIT_donor_context_changes_unmodified_query_predictions": True,
              "permutations_stay_within_splits": True, "Jaccard_matches_fixture": True,
              "projector_global_RNG_preserved": True, "conditional_MC_global_RNG_and_modes_preserved": True,
              "dense_MC_deterministic_sparse_MC_stochastic": True,
              "mean_donor_weights_reproduce_mean_coefficients": True, "model_state_unchanged": True}
    print("CONTEXT_DIAGNOSTICS_SELF_TEST", json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not args.self_test:
        parser.error("Use --self-test; the reviewed harness owns execution")
    self_test()
