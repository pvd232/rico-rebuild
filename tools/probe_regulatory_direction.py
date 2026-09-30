"""FIT-only directional topology screen; no checkpoint, optimizer, or training.

Run under an external 90-second timeout. Array statistics execute on CUDA.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/home/machina/rico-controlstate-stopping-experiment'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda'
    source = args.root / 'direct_mil_external_splits/36560927982-1/expanded'
    assets = args.root / 'direct_mil_regulatory_graph/36673106677-1/regulatory_assets'
    hgnc = args.root / 'graph_context_prior_recovery/36095850817/payloads/54b5b60ab82d1640a66e98fb4eec2f30ba5807c2d5c684150f17f72554cd39aa/hgnc_complete_set.json'
    docs = json.loads(hgnc.read_text())['response']['docs']
    # Only unambiguous exact Ensembl identifiers; aliases are never guessed.
    ensembl = {}
    for doc in docs:
        if doc.get('ensembl_gene_id'):
            ensembl.setdefault(doc['ensembl_gene_id'], set()).add(doc['hgnc_id'])
    z = np.load(assets / 'regulatory_features.npz', allow_pickle=False)
    inputs = np.load(source / 'inputs.npz', allow_pickle=False)
    truth = np.load(source / 'truth/fit.npz', allow_pickle=False)
    names, ids = z['names'].astype(str), z['hgnc_ids'].astype(str)
    genes, perts = inputs['genes'].astype(str), inputs['perts_fit'].astype(str)
    assert np.array_equal(genes, truth['genes']) and np.array_equal(perts, truth['perts'])
    assert len(set(ids)) == len(ids) and len(set(perts)) == len(perts)
    fit_index = {name: i for i, name in enumerate(perts)}
    graph_index = {name: i for i, name in enumerate(ids)}
    mapped = []
    for output, gene in enumerate(genes):
        matches = ensembl.get(gene.split('.')[0], set())
        if len(matches) == 1 and next(iter(matches)) in graph_index:
            mapped.append((output, graph_index[next(iter(matches))]))
    assert len({g for _, g in mapped}) == len(mapped), 'Duplicate mapped outcome genes'
    og, or_ = z['occupancy_gene'], z['occupancy_region']
    cg, cr = z['edge_genes'], z['edge_regions']
    regulators = np.unique(og)
    fit_regulators = np.array([g for g in regulators if names[g] in fit_index])
    nr = int(max(or_.max(), cr.max())) + 1
    occupancy = torch.zeros((len(names), nr), device=device)
    cis = torch.zeros((nr, len(names)), device=device)
    occupancy[torch.as_tensor(og, device=device), torch.as_tensor(or_, device=device)] = 1
    cis[torch.as_tensor(cr, device=device), torch.as_tensor(cg, device=device)] = 1
    reach = occupancy[torch.as_tensor(regulators, device=device)] @ cis > 0
    degree = reach.sum(0)
    degree_cpu = degree.cpu().numpy()
    regulator_set = set(regulators.tolist())
    # Exclude every occupancy regulator from outcomes: shuffled KO identities
    # must never gain an artificial advantage from their own directly silenced gene.
    universe = [(o, g) for o, g in mapped if g not in regulator_set and degree_cpu[g] > 0]
    output_indices = torch.tensor([o for o, _ in universe], device=device)
    graph_indices = torch.tensor([g for _, g in universe], device=device)
    reg_indices = torch.tensor([np.where(regulators == g)[0][0] for g in fit_regulators], device=device)
    linked = reach[reg_indices][:, graph_indices]
    expression = torch.as_tensor(inputs['matched_control_means'], device=device).mean(0)[output_indices]
    incoming = degree[graph_indices].float()
    # Quartiles preserve tied degree/expression values in the same stratum.
    quantiles = torch.tensor([.25, .5, .75], device=device)
    strata = torch.bucketize(incoming, torch.quantile(incoming, quantiles)) * 4
    strata += torch.bucketize(expression, torch.quantile(expression, quantiles))
    onehot = torch.nn.functional.one_hot(strata, 16).float()
    target_counts = linked.float() @ onehot
    control_counts = (~linked).float() @ onehot
    usable_strata = (target_counts > 0) & (control_counts > 0)
    usable = usable_strata[:, strata]
    pos = linked & usable
    neg = (~linked) & usable
    npos = pos.sum(1)
    weights = pos.float() - neg * (target_counts / control_counts.clamp_min(1))[:, strata]
    weights /= npos.clamp_min(1)[:, None]
    eligible = npos >= 3
    weights = weights[eligible]
    fit_regulators = fit_regulators[eligible.cpu().numpy()]
    assert len(fit_regulators) >= 5, 'Too few supported regulators for this screen'
    assert torch.allclose(weights.sum(1), torch.zeros(len(weights), device=device), atol=1e-6)
    rows = torch.tensor([fit_index[names[g]] for g in fit_regulators], device=device)
    background = torch.ones(len(perts), dtype=torch.bool, device=device)
    background[torch.tensor([fit_index[names[g]] for g in regulators if names[g] in fit_index], device=device)] = False
    rng = torch.Generator(device=device).manual_seed(20260930)
    count = len(rows)
    permutations = torch.rand((8192, count), device=device, generator=rng).argsort(1)
    boot = torch.randint(count, (8192, count), device=device, generator=rng)
    index = torch.arange(count, device=device)
    result = dict(
        protocol='FIT-only, unsigned TF->region->gene reachability. Outcomes exclude all occupancy regulators. Targets compared with unlinked genes matched on incoming TF degree and mean FIT control expression quartiles. Absolute effects converted to per-gene percentiles against non-occupancy-regulator FIT perturbations. Equal regulator weighting; at least 3 usable linked outcomes. Primary specificity null permutes the measured KO identity among eligible regulators, keeping each graph target set fixed. No TUNE/HOLD labels, model training, or checkpoint changes.',
        sources={'inputs': str(source / 'inputs.npz'), 'truth': str(source / 'truth/fit.npz'), 'assets': str(assets), 'hgnc': str(hgnc)},
        sha256={'script': sha(Path(__file__)), 'hgnc': sha(hgnc), 'asset_receipt': sha(assets / 'asset_receipt.json')},
        coverage=dict(graph_genes=len(names), output_genes=len(genes), mapped_output_genes=len(mapped), occupancy_regulators=len(regulators), occupancy_regulators_in_fit=int((~background).sum()), eligible_regulators=count, outcome_universe=len(universe), usable_linked_pairs=int(npos[eligible].sum()), background_fit=int(background.sum())),
        seed=20260930, permutations=8192, readouts={})
    for frame, array in [('matched_control_primary', inputs['matched']), ('historical_global_control_sensitivity', truth['historical'])]:
        effects = torch.as_tensor(array, dtype=torch.float32, device=device)[:, output_indices].abs()
        assert torch.isfinite(effects).all()
        reference = effects[background].T.contiguous().sort(1).values
        query = effects[rows].T.contiguous()
        lo = torch.searchsorted(reference, query, right=False)
        hi = torch.searchsorted(reference, query, right=True)
        percentiles = ((lo + hi).float() / (2 * reference.shape[1])).T
        contrasts = weights @ percentiles.T
        diagonal = contrasts.diag()
        observed = diagonal.mean()
        null = contrasts[index[None, :], permutations].mean(1)
        # An ordinary regulator bootstrap is descriptive, not a causal interval.
        interval = torch.quantile(diagonal[boot].mean(1), torch.tensor([.025, .975], device=device))
        raw = (weights @ effects[rows].T).diag()
        per_reg = []
        for i, g in enumerate(fit_regulators):
            per_reg.append(dict(regulator=str(names[g]), linked_genes=int(npos[eligible][i]), percentile_contrast=float(diagonal[i]), raw_absolute_effect_contrast=float(raw[i])))
        result['readouts'][frame] = dict(
            mean_percentile_contrast=float(observed), bootstrap_regulator_95pct=interval.cpu().tolist(),
            identity_permutation_null_mean=float(null.mean()), excess_over_identity_null=float(observed - null.mean()),
            identity_permutation_p_greater=float((1 + (null >= observed).sum()) / (len(null) + 1)),
            identity_permutation_null_95pct=torch.quantile(null, torch.tensor([.025, .975], device=device)).cpu().tolist(),
            mean_raw_absolute_effect_contrast=float(raw.mean()), positive_regulators=int((diagonal > 0).sum()), per_regulator=per_reg)
    result['limitations'] = ['A FIT association screen cannot identify direct causal effects or establish generalization.', 'Assay-derived edges are unsigned candidate links; magnitude is tested, not activation/repression.', 'Coverage is limited to mapped occupancy regulators and measured graph-gene outcomes.', 'Regulator bootstrap and identity permutation are descriptive under correlated perturbations and imperfect exchangeability.']
    torch.cuda.synchronize()
    result['seconds'] = time.perf_counter() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
