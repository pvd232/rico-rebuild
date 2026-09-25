"""Matched soft-PPI-bias experiment; always finish with frozen HOLD reporting.

Original asymmetric INPUTS, one shared encoder: Q=[0,0,F], K=[0,Robs,F].
All original grouped-ridge descriptors, donor values, control/shift and KL targets
stay fixed. Add lambda times binary PPI-union adjacency to similarity in training
and inference. No biological donor mask, cross-fitting, GNN or value head.

TUNE selects checkpoints/policies and the shared bias strength. Every prespecified
strength and a label-permuted graph control are then reported on developmental
HOLD. Predictions and selection receipts are frozen before HOLD truth is opened.
This module is an isolated experiment, not a replacement for production defaults.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F

from rico.experiments import asymmetric_family64_oof as base

LAMBDAS = (0.0, .0025, .005, .01, .02, .04, .08)
SEEDS = base.SEEDS
LEGACY = base.EXP / 'asymmetric_family64_oof/36084977206'
EDGE = base.PROD / 'experiments/interaction_family/runs/canonical/01M2VYJ0XRZX3AST61RT9VY7ZX/artifacts/build_ppi_union/edges/interactions/ppi_union/edges.npz'
EDGE_SHA = 'd2f352822a582052594440b251a3a92ae7c85f0c6a7207047ce394c755a1cd12'
PERMUTATION_SEED = 81173


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def code() -> dict:
    return {**base.code_receipt(), str(Path(__file__)): base.sha(Path(__file__))}


def precise() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


def tensor(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float32, device='cuda')


def arm_name(lam: float, shuffled: bool = False) -> str:
    return ('shuffled_' if shuffled else 'ppi_') + str(lam).replace('.', 'p')


def load_hold_inputs(data: dict) -> dict:
    """Only query identity and predicted-control shift, never observed HOLD state."""
    with np.load(data['paths']['descriptor'], allow_pickle=False) as z:
        family = z['feature_hold_proxy'][:, 128:192].copy()
        axis = z['perts_hold'].astype(str)
    with np.load(data['paths']['family'], allow_pickle=False) as z:
        ids = z['hgnc_ids_hold_proxy'].astype(str)
        key = 'perts_hold_proxy' if 'perts_hold_proxy' in z.files else 'perts_hold'
        np.testing.assert_array_equal(z[key].astype(str), axis)
    with np.load(data['paths']['control'], allow_pickle=False) as z:
        np.testing.assert_array_equal(z['perts_hold'].astype(str), axis)
        cf = z['ctrl19_fit'].copy()
        ch = (z['cluster_probability_hold'] @ z['cluster_decoder']).astype(np.float32)
    with np.load(data['paths']['target'], allow_pickle=False) as z:
        sf = z['gene_shift_fit'].copy()
        genes = z['response_gene_ids'].astype(str)
        np.testing.assert_array_equal(z['perts_hold'].astype(str), axis)
    shift = base._ridge_predict(cf, sf, ch, .1).astype(np.float32)
    if family.shape != (273, 64) or shift.shape != (273, 5000):
        raise ValueError('unexpected HOLD shapes')
    if len(set(ids)) != 273 or set(ids) & (set(data['ids']) | set(data['tune_ids'])):
        raise ValueError('non-disjoint perturbation identities')
    return dict(family=family, shift=shift, ids=ids, axis=axis, genes=genes)


def graph_inputs(data: dict, hold: dict) -> tuple[dict, dict]:
    if base.sha(EDGE) != EDGE_SHA:
        raise RuntimeError('PPI input checksum changed')
    catalog = base.load_gene_catalog(data['paths']['catalog'])
    ids = np.asarray([g.hgnc_id for g in catalog.genes], dtype=str)
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate catalog identities')
    lookup = {x: i for i, x in enumerate(ids)}
    rows = {k: np.asarray([lookup[x] for x in v], dtype=np.int64)
            for k, v in [('fit', data['ids']), ('tune', data['tune_ids']), ('hold', hold['ids'])]}
    with np.load(EDGE, allow_pickle=False) as z:
        a, b = z['row_a'].astype(np.int64), z['row_b'].astype(np.int64)
    valid = (a >= 0) & (b >= 0) & (a < len(ids)) & (b < len(ids)) & (a != b)
    aa, bb = a[valid], b[valid]
    adj = sp.csr_matrix((np.ones(2 * len(aa), dtype=np.float32),
                        (np.concatenate((aa, bb)), np.concatenate((bb, aa)))),
                       shape=(len(ids), len(ids)))
    adj.sum_duplicates(); adj.data[:] = 1.0
    adj.setdiag(0); adj.eliminate_zeros(); adj.sort_indices()
    if adj.nnz == 0 or (adj != adj.T).nnz:
        raise ValueError('empty or asymmetric PPI graph')
    permutation = np.arange(len(ids), dtype=np.int64)
    rng = np.random.default_rng(PERMUTATION_SEED)
    for ix in rows.values():
        permutation[ix] = rng.permutation(ix)
    if len(set(permutation)) != len(ids):
        raise ValueError('invalid graph-label permutation')
    matrices = {}
    diagnostics = {}
    for split, ix in rows.items():
        real = adj[ix][:, rows['fit']].toarray().astype(np.float32)
        null = adj[permutation[ix]][:, permutation[rows['fit']]].toarray().astype(np.float32)
        if split == 'fit':
            np.testing.assert_array_equal(np.diag(real), np.zeros(len(ix)))
            np.testing.assert_array_equal(np.diag(null), np.zeros(len(ix)))
        if real.sum() != null.sum():
            raise ValueError('permutation changed block edge count')
        if not np.array_equal(np.sort(real.sum(1)), np.sort(null.sum(1))):
            raise ValueError('permutation changed block degree distribution')
        matrices[split] = real; matrices['shuffled_' + split] = null
        degree = real.sum(1)
        diagnostics[split] = dict(pair_shape=list(real.shape), directed_pairs=int(real.sum()),
            fraction_queries_with_ppi_donor=float(np.mean(degree > 0)),
            mean_ppi_donors=float(degree.mean()), max_ppi_donors=int(degree.max()),
            identical_entries_fraction=float(np.mean(real == null)))
    info = dict(path=str(EDGE), sha256=EDGE_SHA, catalog_sha256=data['manifest']['catalog']['sha256'],
        node_count=len(ids), undirected_edges=adj.nnz // 2, raw_records=len(a),
        retained_raw_records=int(valid.sum()), excluded_raw_records=int((~valid).sum()),
        construction='existing PPI union: drop invalid endpoints/self loops, collapse duplicates, symmetrize, binary',
        axis_contract='row_a/row_b use existing canonical GeneCatalog order; edge archive has no independent nonempty node-ID axis',
        permutation_seed=PERMUTATION_SEED, permutation_sha256=base.digest(permutation),
        shuffled_control='node relabeling within FIT/TUNE/HOLD; preserves split-pair edge counts and degree multisets',
        splits=diagnostics, matrix_hashes={k: base.digest(v) for k, v in matrices.items()})
    return matrices, info


def make_tensors(data: dict, hold: dict, graphs: dict) -> dict:
    precise()
    qf, kf = base.views(tensor(data['fit'][:, 128:]), tensor(data['response']))
    ft, fh = tensor(data['tune'][:, 128:]), tensor(hold['family'])
    qt = torch.cat((torch.zeros_like(ft), torch.zeros_like(ft), ft), 1)
    qh = torch.cat((torch.zeros_like(fh), torch.zeros_like(fh), fh), 1)
    coeff = tensor(data['coefficient'])
    c = F.normalize(coeff - coeff.mean(1, keepdim=True), dim=1)
    u = c @ c.T; u.fill_diagonal_(-1e9)
    top = torch.topk(u, k=min(1600, len(c) - 1), dim=1)
    target = torch.zeros_like(u).scatter(1, top.indices, F.softmax(top.values / .043, dim=1)).detach()
    return dict(qfit=qf, kfit=kf, qtune=qt, qhold=qh, target=target,
                values=tensor(data['values']), shift=tensor(data['shift']), truth=tensor(data['truth']),
                hold_shift=tensor(hold['shift']), graphs={k: tensor(v) for k, v in graphs.items()})


def similarity(model: torch.nn.Module, d: dict, split: str, lam: float, shuffled: bool) -> torch.Tensor:
    # Preserve historical key-before-query training order for zero-bias parity.
    k = model(d['kfit']); q = model(d['q' + split])
    sim = q @ k.T
    if lam != 0:
        sim = sim + lam * d['graphs'][('shuffled_' if shuffled else '') + split]
    return sim


@torch.no_grad()
def evaluate(model: torch.nn.Module, d: dict, epoch: int, lam: float, shuffled: bool) -> tuple[dict, list]:
    model.eval(); sim = similarity(model, d, 'tune', lam, shuffled)
    rows = []
    for k in base.TOPKS:
        for reg in base.REGIMES:
            w = base.weights(sim, k, reg)
            pd = float(base.correlation(w @ d['values'] + d['shift'], d['truth']).mean().cpu())
            rows.append(dict(epoch=epoch, topk=k, regime=reg[0], tune_pd=pd))
    return max(rows, key=lambda x: x['tune_pd']).copy(), rows


@torch.no_grad()
def predict(model: torch.nn.Module, d: dict, split: str, policy: dict, lam: float, shuffled: bool) -> torch.Tensor:
    model.eval()
    sim = similarity(model, d, split, lam, shuffled)
    reg = next(r for r in base.REGIMES if r[0] == policy['regime'])
    w = base.weights(sim, policy['topk'], reg)
    return w @ d['values'] + d['shift' if split == 'tune' else 'hold_shift']


def train_one(data: dict, d: dict, out: Path, seed: int, lam: float, shuffled: bool = False) -> dict:
    name = arm_name(lam, shuffled)
    base.configure_reproducible_torch(seed, torch.device('cuda'), fast_cuda=True)
    model = base.HopfieldEncoder(192, 384, 128).cuda()
    initial = base.state_sha(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3, fused=True)
    chosen = None; best = None; history = []; searches = []
    for epoch in range(1, 91):
        model.train(); optimizer.zero_grad(set_to_none=True)
        logits = similarity(model, d, 'fit', lam, shuffled) / .041
        logits.fill_diagonal_(-1e9)
        loss = F.kl_div(F.log_softmax(logits, dim=1), d['target'], reduction='batchmean')
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5).cpu())
        if not np.isfinite(norm) or not np.isfinite(float(loss.detach().cpu())):
            raise RuntimeError('nonfinite training')
        optimizer.step()
        if epoch in base.EPOCHS:
            b, grid = evaluate(model, d, epoch, lam, shuffled)
            searches.extend(grid)
            history.append(dict(epoch=epoch, loss=float(loss.detach().cpu()), grad_norm=norm, best=b))
            if best is None or b['tune_pd'] > best['tune_pd']:
                best = b; chosen = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert chosen is not None and best is not None
    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(chosen)
    scores = base.correlation(predict(model, d, 'tune', best, lam, shuffled), d['truth']).cpu().numpy()
    fixed = base.correlation(predict(model, d, 'tune', data['source_config']['retrieval_selection'], lam, shuffled), d['truth']).cpu().numpy()
    if abs(float(scores.mean()) - best['tune_pd']) > 1e-7:
        raise RuntimeError('TUNE replay failed')
    parity = None
    if lam == 0 and not shuffled:
        old = torch.load(LEGACY / str(seed) / 'historical.pt', map_location='cpu', weights_only=False)
        delta = max(float((chosen[k] - old['state_dict'][k]).abs().max()) for k in chosen)
        if delta != 0 or best != old['best']:
            raise RuntimeError('original asymmetric baseline did not reproduce exactly: ' + str((delta, best, old['best'])))
        parity = dict(max_abs_tensor_difference=delta, source_sha256=base.sha(LEGACY / str(seed) / 'historical.pt'))
    folder = out / str(seed); folder.mkdir(exist_ok=True)
    path = folder / (name + '.pt')
    torch.save(dict(state_dict=chosen, policy=best, seed=seed, lam=lam, shuffled=shuffled), path)
    torch.save(final_state, folder / (name + '_final.pt'))
    np.savez_compressed(folder / (name + '_tune.npz'), scores=scores, fixed_policy_scores=fixed, perts_tune=data['tune_axis'])
    row = dict(name=name, seed=seed, lam=lam, shuffled=shuffled, policy=best,
        checkpoint_path=str(path), checkpoint_sha256=base.sha(path), state_sha256=base.state_sha(chosen),
        initial_state_sha256=initial, final_state_sha256=base.state_sha(final_state),
        fixed_policy_tune=float(fixed.mean()), parity=parity)
    base.save_json(folder / (name + '.json'), dict(**row, history=history, searches=searches))
    base.log('PPI_BIAS_TUNE', row)
    return row


def unit_checks() -> dict:
    x = torch.tensor([[.1, .2, .0]], device='cuda')
    a = torch.tensor([[1., 0., 0.]], device='cuda')
    reg = ('test', False, .04, .05, .4, .7)
    w0 = base.weights(x, 3, reg); wb = base.weights(x + .08 * a, 3, reg)
    if not (wb[0, 0] > w0[0, 0] and bool(torch.all(wb > 0))):
        raise RuntimeError('soft-bias full-bank check failed')
    np.testing.assert_array_equal(base.weights(x + 0 * a, 3, reg).cpu(), w0.cpu())
    return dict(zero_bias_exact=True, positive_bias_increases_edge_weight=True, nonedges_remain_eligible=True)


def run(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'experiment_spec.json').exists():
        raise FileExistsError('refusing to overwrite an experiment')
    start = time.time(); data = base.load_inputs(); hold = load_hold_inputs(data)
    graphs, info = graph_inputs(data, hold)
    source = {str(seed): dict(path=str(LEGACY / str(seed) / 'historical.pt'),
                              sha256=base.sha(LEGACY / str(seed) / 'historical.pt')) for seed in SEEDS}
    plan = dict(study='asymmetric_ppi_soft_bias', run_id=os.environ.get('GITHUB_RUN_ID'), commit=os.environ.get('GITHUB_SHA'),
        code=code(), inputs=data['manifest'], graph=info, baseline_sources=source,
        lambdas=LAMBDAS, seeds=SEEDS, updates=90, architecture='shared encoder Q=[0,0,F], K=[0,Robs,F]',
        score='encoder cosine + lambda * binary PPI-union edge; train and inference',
        loss='unchanged coefficient-neighborhood donor KL', temperature=.041, teacher_temperature=.043,
        teacher_topk=1600, optimizer=dict(lr=2e-4, weight_decay=1e-3, clip=5, fused=True),
        inference='original top-k and temperature grid; adaptive temperature uses biased similarity, as in prior soft-bias experiment',
        selection='TUNE per-model checkpoint/policy; lambda selected by three-seed mean TUNE; no HOLD-based choices',
        negative_control='one within-split graph-label permutation; same TUNE-selected positive lambda, same budget',
        unchanged=['Family64', 'observed FIT Response64', 'full FIT donor bank', 'coefficient targets', 'predicted-control shift at 0.1'],
        hold_reporting='score EVERY prespecified strength and negative control after complete freeze, in this workflow',
        hold_status='developmental benchmark, previously inspected', promotion=False)
    base.save_json(out / 'experiment_spec.json', plan)
    base.save_json(out / 'unit_checks.json', unit_checks())
    np.savez_compressed(out / 'ppi_pair_bias.npz', **graphs)
    np.savez_compressed(out / 'hold_inputs.npz', **hold)
    base.log('PPI_BIAS_PLAN', dict(lambdas=LAMBDAS, seeds=SEEDS, graph=info, hold_reporting=plan['hold_reporting']))
    d = make_tensors(data, hold, graphs)
    rows = []
    for seed in SEEDS:
        for lam in LAMBDAS:
            rows.append(train_one(data, d, out, seed, lam))
        base.save_json(out / 'partial_tune.json', rows)
    means = {str(lam): float(np.mean([r['policy']['tune_pd'] for r in rows if r['lam'] == lam])) for lam in LAMBDAS}
    selected = max(LAMBDAS, key=lambda l: means[str(l)])
    positive = max(LAMBDAS[1:], key=lambda l: means[str(l)])
    for seed in SEEDS:
        rows.append(train_one(data, d, out, seed, positive, shuffled=True))
    for seed in SEEDS:
        if len({r['initial_state_sha256'] for r in rows if r['seed'] == seed}) != 1:
            raise RuntimeError('unpaired initial weights')
    if data['manifest'] != base.load_inputs()['manifest']:
        raise RuntimeError('source data changed during training')
    artifacts = {str(p.relative_to(out)): base.sha(p) for p in out.rglob('*') if p.is_file() and p.suffix != '.log'}
    freeze = dict(status='frozen', code=code(), inputs=data['manifest'], graph=info, records=rows,
        tune_mean_by_lambda=means, selected_lambda=selected, selected_positive_lambda=positive,
        selection_complete_before_hold_truth=True, hold_truth_arrays_decoded=0, artifact_hashes=artifacts,
        elapsed_training_seconds=time.time()-start, torch=torch.__version__, python=platform.python_version(),
        device=torch.cuda.get_device_name(0), run_id=os.environ.get('GITHUB_RUN_ID'))
    base.save_json(out / 'freeze.json', freeze)
    base.log('PPI_BIAS_FROZEN', {k:freeze[k] for k in ('selected_lambda','selected_positive_lambda','tune_mean_by_lambda','hold_truth_arrays_decoded','elapsed_training_seconds')})


def check(out: Path) -> tuple[dict, dict, dict, dict]:
    frozen = read(out / 'freeze.json'); data = base.load_inputs()
    if frozen['code'] != code() or frozen['inputs'] != data['manifest']:
        raise RuntimeError('frozen input/code mismatch')
    for rel, h in frozen['artifact_hashes'].items():
        if base.sha(out / rel) != h:
            raise RuntimeError('frozen artifact changed: ' + rel)
    hold = load_hold_inputs(data); graphs, info = graph_inputs(data, hold)
    if frozen['graph'] != info:
        raise RuntimeError('graph changed')
    with np.load(out / 'ppi_pair_bias.npz', allow_pickle=False) as z:
        for k, v in graphs.items(): np.testing.assert_array_equal(z[k], v)
    with np.load(out / 'hold_inputs.npz', allow_pickle=False) as z:
        for k, v in hold.items(): np.testing.assert_array_equal(z[k], v)
    return frozen, data, hold, graphs


def load_model(record: dict) -> torch.nn.Module:
    path = Path(record['checkpoint_path'])
    if base.sha(path) != record['checkpoint_sha256']:
        raise RuntimeError('checkpoint hash drift')
    p = torch.load(path, map_location='cpu', weights_only=False)
    if p['policy'] != record['policy'] or base.state_sha(p['state_dict']) != record['state_sha256']:
        raise RuntimeError('checkpoint tensor/selection mismatch')
    base.configure_reproducible_torch(record['seed'], torch.device('cuda'), fast_cuda=True)
    model = base.HopfieldEncoder(192, 384, 128).cuda(); model.load_state_dict(p['state_dict'])
    model.requires_grad_(False); model.eval()
    return model


def make_predictions(out: Path) -> None:
    if (out / 'prediction_manifest.json').exists():
        raise FileExistsError('predictions already frozen')
    frozen, data, hold, graphs = check(out); d = make_tensors(data, hold, graphs)
    records = []
    for r in frozen['records']:
        model = load_model(r)
        tune = predict(model, d, 'tune', r['policy'], r['lam'], r['shuffled'])
        v = base.correlation(tune, d['truth']).cpu().numpy()
        with np.load(out / str(r['seed']) / (r['name'] + '_tune.npz'), allow_pickle=False) as z:
            np.testing.assert_allclose(v, z['scores'], rtol=0, atol=1e-7)
        p = predict(model, d, 'hold', r['policy'], r['lam'], r['shuffled']).cpu().numpy()
        fixed = predict(model, d, 'hold', data['source_config']['retrieval_selection'], r['lam'], r['shuffled']).cpu().numpy()
        path = out / str(r['seed']) / (r['name'] + '_prediction.npz')
        np.savez_compressed(path, prediction=p, fixed_policy_prediction=fixed,
                            perts_hold=hold['axis'], response_gene_ids=hold['genes'])
        records.append(dict(seed=r['seed'], name=r['name'], path=str(path), sha256=base.sha(path)))
    receipt = dict(status='predictions_frozen', freeze_sha256=base.sha(out / 'freeze.json'),
        records=records, hold_truth_arrays_decoded=0, models=len(records), prediction_matrices=2*len(records))
    base.save_json(out / 'prediction_manifest.json', receipt)
    base.log('PPI_BIAS_PREDICTED', {k:receipt[k] for k in ('models','prediction_matrices','hold_truth_arrays_decoded','freeze_sha256')})


def check_predictions(out: Path) -> dict:
    manifest = read(out / 'prediction_manifest.json')
    if manifest['freeze_sha256'] != base.sha(out / 'freeze.json'):
        raise RuntimeError('freeze digest drift')
    for r in manifest['records']:
        if base.sha(Path(r['path'])) != r['sha256']:
            raise RuntimeError('prediction digest drift')
    return manifest


def truth_hold(data: dict, hold: dict) -> np.ndarray:
    with np.load(data['paths']['scoring'], allow_pickle=False) as z:
        np.testing.assert_array_equal(z['perts_hold'].astype(str), hold['axis'])
        np.testing.assert_array_equal(z['response_gene_ids'].astype(str), hold['genes'])
        truth = z['global_delta_hold'].copy()
    if truth.shape != (273, 5000) or not np.isfinite(truth).all():
        raise ValueError('bad HOLD truth')
    return truth


def corr64(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    a, b = pred.astype(np.float64), truth.astype(np.float64)
    a -= a.mean(1, keepdims=True); b -= b.mean(1, keepdims=True)
    return (a*b).sum(1) / np.maximum(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1), 1e-8)


def score_hold(out: Path) -> None:
    if (out / 'summary.json').exists():
        raise FileExistsError('scores already exist; use verify')
    frozen, data, hold, graphs = check(out); check_predictions(out)
    truth = truth_hold(data, hold)
    rows = []; vectors = {}; fixed_vectors = {}
    for r in frozen['records']:
        path = out / str(r['seed']) / (r['name'] + '_prediction.npz')
        with np.load(path, allow_pickle=False) as z:
            p, fp = z['prediction'].copy(), z['fixed_policy_prediction'].copy()
        v = base.correlation(tensor(p), tensor(truth)).cpu().numpy()
        f = base.correlation(tensor(fp), tensor(truth)).cpu().numpy()
        np.testing.assert_allclose(v, corr64(p, truth), rtol=0, atol=5e-7)
        np.testing.assert_allclose(f, corr64(fp, truth), rtol=0, atol=5e-7)
        row = dict(name=r['name'], seed=r['seed'], lam=r['lam'], shuffled=r['shuffled'],
                   tune_pd=r['policy']['tune_pd'], hold_pd=float(v.mean()),
                   fixed_policy_hold_pd=float(f.mean()), policy=r['policy'])
        if r['lam'] == 0 and r['seed'] == SEEDS[0] and abs(row['hold_pd'] - .5707383155822754) > 1e-7:
            raise RuntimeError('original canonical HOLD parity failed')
        np.savez_compressed(out / str(r['seed']) / (r['name']+'_hold_scores.npz'), scores=v, fixed_policy_scores=f)
        rows.append(row); vectors.setdefault(r['name'], []).append(v.astype(float))
        fixed_vectors.setdefault(r['name'], []).append(f.astype(float))
        base.log('PPI_BIAS_HOLD', row)
    aggregate = []
    for name in dict.fromkeys(r['name'] for r in rows):
        rr = sorted([r for r in rows if r['name'] == name], key=lambda r:r['seed'])
        aggregate.append(dict(name=name, lam=rr[0]['lam'], shuffled=rr[0]['shuffled'],
            canonical_tune=rr[0]['tune_pd'], mean_tune=float(np.mean([r['tune_pd'] for r in rr])),
            canonical_hold=rr[0]['hold_pd'], mean_hold=float(np.mean([r['hold_pd'] for r in rr])),
            per_seed_hold=[r['hold_pd'] for r in rr], policies=[r['policy'] for r in rr],
            mean_fixed_policy_hold=float(np.mean([r['fixed_policy_hold_pd'] for r in rr]))))
    contrasts = []; ref = arm_name(0.)
    indices = np.random.default_rng(718).integers(0, 273, size=(10000,273))
    for a, b in [(arm_name(frozen['selected_positive_lambda']), ref),
                 (arm_name(frozen['selected_positive_lambda']), arm_name(frozen['selected_positive_lambda'], True))]:
        delta = np.stack(vectors[a])-np.stack(vectors[b]); m = delta.mean(0)
        contrasts.append(dict(candidate=a, reference=b, mean_delta=float(m.mean()), per_seed_delta=delta.mean(1).tolist(),
            conditional_95pct=np.quantile(m[indices].mean(1), [.025,.975]).tolist(),
            fixed_policy_delta=float((np.stack(fixed_vectors[a])-np.stack(fixed_vectors[b])).mean())))
    summary = dict(run_id=os.environ.get('GITHUB_RUN_ID'), aggregate=aggregate, contrasts=contrasts,
        selected_lambda=frozen['selected_lambda'], selected_positive_lambda=frozen['selected_positive_lambda'],
        selection='lambda by mean TUNE; checkpoints and policies by TUNE; no HOLD selection',
        model_count=len(rows), hold_evaluated=True, scoring_optimizer_updates=0, promoted=False,
        qualification='Repeated developmental HOLD, conditional bootstrap; no untouched-test claim.',
        freeze_sha256=base.sha(out/'freeze.json'), prediction_manifest_sha256=base.sha(out/'prediction_manifest.json'), results=rows)
    base.save_json(out / 'summary.json', summary)
    base.log('PPI_BIAS_SUMMARY', {k:v for k,v in summary.items() if k!='results'})


def verify(out: Path) -> None:
    frozen, data, hold, graphs = check(out); check_predictions(out)
    summary = read(out / 'summary.json'); d = make_tensors(data, hold, graphs)
    truth = truth_hold(data, hold)
    for r in frozen['records']:
        model = load_model(r)
        p = predict(model, d, 'hold', r['policy'], r['lam'], r['shuffled']).cpu().numpy()
        fp = predict(model, d, 'hold', data['source_config']['retrieval_selection'], r['lam'], r['shuffled']).cpu().numpy()
        with np.load(out / str(r['seed']) / (r['name']+'_prediction.npz'), allow_pickle=False) as z:
            np.testing.assert_array_equal(p, z['prediction'])
            np.testing.assert_array_equal(fp, z['fixed_policy_prediction'])
        with np.load(out / str(r['seed']) / (r['name']+'_hold_scores.npz'), allow_pickle=False) as z:
            np.testing.assert_allclose(corr64(p,truth), z['scores'], rtol=0, atol=5e-7)
            np.testing.assert_allclose(corr64(fp,truth), z['fixed_policy_scores'], rtol=0, atol=5e-7)
        tune = base.correlation(predict(model,d,'tune',r['policy'],r['lam'],r['shuffled']),d['truth']).cpu().numpy()
        with np.load(out / str(r['seed']) / (r['name']+'_tune.npz'), allow_pickle=False) as z:
            np.testing.assert_allclose(tune,z['scores'],rtol=0,atol=1e-7)
    final = dict(status='verified', run_id=os.environ.get('GITHUB_RUN_ID'),
        models_replayed=len(frozen['records']), hold_prediction_matrices_replayed=2*len(frozen['records']),
        predictions_exact=True, independent_numpy_scores=True, tune_replay=True, inputs_checked=len(data['manifest']),
        graph_checksum_checked=True, code_checked=True, hold_evaluated=True, promoted=False,
        summary_sha256=base.sha(out/'summary.json'), outputs={str(p.relative_to(out)):base.sha(p) for p in out.rglob('*') if p.is_file() and p.suffix!='.log'})
    base.save_json(out/'verified_receipt.json',final)
    base.log('PPI_BIAS_VERIFIED',{k:v for k,v in final.items() if k!='outputs'})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=('run','predict','score','verify'))
    p.add_argument('--output', type=Path, required=True)
    args=p.parse_args()
    {'run':run,'predict':make_predictions,'score':score_hold,'verify':verify}[args.phase](args.output)


if __name__ == '__main__':
    main()
