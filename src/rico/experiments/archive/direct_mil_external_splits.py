"""Frozen full240/C304 MIL recipe on strict and expanded released memberships.

Each split gets its own FIT-only response frame, supervised Family64, teacher,
donor bank and graph observations. External annotation maps and graph topology
remain frozen. Existing split-specific control branches are authenticated/reused.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import socket
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_balance_probes as b
from rico.experiments.archive import direct_mil_family_press as press
from rico.experiments.archive import direct_mil_ppi_dedup as prior
from rico.experiments.archive import direct_mil_response_population as population
from rico.experiments.archive import direct_mil_current_readout as readout
from rico.experiments.archive.direct_mil_film_boundary import teacher_diagnostic
from rico.domain.balanced_identity_metric import BalancedIdentityMetricStudent

c, stage, recipe = b.c, b.stage, b.recipe
ROOT = stage.ROOT
AUDIT = ROOT/'direct_mil_release_audit/36559824105-1'
PRIOR = ROOT/'direct_mil_split_prior_probe/36387342869-1'
GRAPH = ROOT/'direct_mil_full_transfer/36539353635-1'
RAW = ROOT/'direct_mil_crossfit/work_v1/raw'
CONTROL = {'strict': ROOT/'response_objective/36274213230',
           'expanded': ROOT/'response_objective/36277943726'}
SPLITS = ('fit', 'tune', 'hold')
SEEDS = (123460, 123461, 123462)
MANIFESTS = {}


def tensor(value):
    return torch.as_tensor(value, device='cuda')


def checked(path, sha, refs):
    assert c.base.sha(path) == sha, str(path)
    refs[str(path)] = sha
    return path


def cloud_file(root, relative, refs, receipt='cloud_snapshot.ref.json'):
    meta = c.panel.read_json(root/receipt)
    assert meta['all_cloud_files_verified']
    entries = meta['files']
    if not isinstance(entries,list):
        from viper.gcs import GcsProvider
        from viper.references import GcsStageResultSnapshotRef
        key=str(root/receipt)
        if key not in MANIFESTS:
            snapshot=GcsStageResultSnapshotRef(**meta['snapshot'])
            provider=GcsProvider(root, snapshot.bucket)
            MANIFESTS[key]=[dict(path=e.path,sha256=e.sha256) for e in provider.list_files(snapshot)]
        entries=MANIFESTS[key]
    rows = [r for r in entries if r['path'].endswith('/'+relative)]
    assert len(rows) == 1, (str(root), relative)
    return checked(root/relative, rows[0]['sha256'], refs)


def source_file(relative, refs):
    # Inherited files may be referenced in the source receipt instead of republished.
    candidates = []
    for name in ('cloud_results.ref.json', 'source_receipts.json',
                 'root_source_receipts.json', 'sequence_source_receipts.json'):
        meta = c.panel.read_json(PRIOR/name)
        entries = meta if isinstance(meta, list) else meta.get('files', [])
        if not isinstance(entries,list): continue
        for row in entries:
            if not isinstance(row, dict):
                continue
            for key in ('path', 'file', 'relative_path'):
                path = row.get(key, '')
                if path == relative or path.endswith('/'+relative):
                    candidates.append(row['sha256'])
    if not candidates:
        return cloud_file(PRIOR,relative,refs,'cloud_results.ref.json')
    assert len(set(candidates)) == 1, (relative, candidates)
    return checked(PRIOR/relative, candidates[0], refs)


def axis_rows(names, desired):
    lookup = {str(n): i for i,n in enumerate(names)}
    assert len(lookup) == len(names)
    return np.array([lookup[str(n)] for n in desired], dtype=np.int64)


def prepare(args):
    from rico.config import ResponseProgramBankConfig
    from rico.domain.response_programs import _fit_response_programs
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out/args.split
    out.mkdir(parents=True, exist_ok=True)
    assert not (out/'inputs.npz').exists()
    axes = c.panel.read_json(AUDIT/'split_axes.json')
    perts = {s: np.asarray(axes[args.split][s]) for s in SPLITS}
    n = len(perts['fit'])
    assert n == (733 if args.split == 'strict' else 1703)
    assert len(perts['tune']) == 82 and len(perts['hold']) == 272
    assert not any(set(perts[s]) & set(perts[t]) for i,s in enumerate(SPLITS) for t in SPLITS[i+1:])
    assert axes['strict']['tune'] == axes['expanded']['tune']
    assert axes['strict']['hold'] == axes['expanded']['hold']
    refs = {}
    control_root = CONTROL[args.split]
    matched = c.load(cloud_file(control_root, 'data/matched_targets.npz', refs))
    controls = c.load(cloud_file(control_root, 'data/ctrl19.npz', refs))
    cloud_file(control_root, 'data/control_state.npz', refs)
    cloud_file(control_root, 'data/ctrl19.json', refs)
    cloud_file(control_root, 'data/control_state.json', refs)
    for s in SPLITS:
        np.testing.assert_array_equal(controls['perts_'+s], perts[s])
    labels = {s: c.load(cloud_file(AUDIT, f'mil_truth/{s}.npz', refs, 'cloud_results.ref.json')) for s in SPLITS}
    catalog = np.concatenate([labels[s]['perts'] for s in SPLITS])
    genes = labels['fit']['response_gene_ids'].astype(str)
    for s in SPLITS:
        np.testing.assert_array_equal(labels[s]['response_gene_ids'].astype(str), genes)
    np.testing.assert_array_equal(matched['genes'].astype(str), genes)
    # Reindex immutable population means; evaluation rows never enter a fitted transform.
    hist = np.concatenate([labels[s]['gene_delta'] for s in SPLITS])
    current = np.concatenate([labels[s]['current_gene_delta'] for s in SPLITS])
    rows = {s: axis_rows(catalog, perts[s]) for s in SPLITS}
    matched_rows = axis_rows(matched['ids'], perts['fit'])
    residual = np.asarray(matched['values'][matched_rows].astype(np.float64) +
                          hist[rows['fit']].astype(np.float64)-current[rows['fit']], np.float32)
    shift_target = np.asarray(current[rows['fit']]-matched['values'][matched_rows], np.float32)
    cfg = ResponseProgramBankConfig(refit_scope='fit_only', component_count=210,
                                   coefficient_threshold=.15, dictionary_ridge=.001)
    recipe.emit('RESPONSE_FIT_START', dict(split=args.split, FIT=n))
    fitted = _fit_response_programs(residual, cfg, device='cuda')
    decoder = fitted.programs
    encoding = population.projector(decoder)
    coeff = (tensor(residual)@encoding).cpu().numpy()
    np.testing.assert_allclose(residual+shift_target, hist[rows['fit']], atol=2e-6, rtol=0)
    beta = readout.ridge_fit(controls['ctrl19_fit'], shift_target, 10000.)
    shifts = {s: readout.ridge_apply(controls['cluster_probability_'+s]@controls['cluster_decoder'], beta)
              for s in SPLITS}
    cp = {s: controls['cluster_probability_'+s].astype(np.float32) for s in SPLITS}
    cm = cp['fit'].mean(0, keepdims=True)
    cs = np.maximum(cp['fit'].std(0, keepdims=True), 1e-6)
    control64 = {s: ((cp[s]-cm)/cs).astype(np.float32) for s in SPLITS}
    # Refit supervised Family64 from the frozen response-independent primitive blocks.
    family = c.load(source_file('parent/fixed/family.npz', refs))
    shared = c.load(source_file('shared_identity.npz', refs))
    primitive = c.load(source_file('external_sequence/primitive_features.npz', refs))
    original_names = np.concatenate([shared['perts_'+s] for s in SPLITS])
    np.testing.assert_array_equal(original_names, catalog)
    raw = family['source_selected_raw']; parts = {}; offset = 0
    for name,width in prior.WIDTHS.items():
        parts[name] = raw[:,offset:offset+width]; offset += width
    assert offset == raw.shape[1]
    pi = axis_rows(primitive['names'], catalog)
    go = primitive['go'][pi].astype(np.float32)
    go /= np.maximum(np.linalg.norm(go, axis=1, keepdims=True), 1e-8)
    parts['go257'] = np.concatenate((go, primitive['go_mask'][pi,None].astype(np.float32)), 1)
    remaining = np.array([i for i in range(len(catalog)) if i not in set(rows['fit'])], dtype=np.int64)
    order = np.concatenate((rows['fit'], remaining))
    parts = {k:v[order] for k,v in parts.items()}
    target, basis, mean, scale = press._fixed_targets({'fit': coeff})
    frame = dict(rebuilt_target_mean=mean, rebuilt_target_basis=basis, rebuilt_target_scale=scale)
    prior.NF, prior.NT = n, 0
    prior.PENALTIES['go257'] = 1.
    result, family_config = prior.ridge_identity(parts, frame, coeff, ('gene_family','corum','go257'))
    all_family = np.empty((len(catalog),64), np.float32)
    all_family[order] = np.concatenate((result['fit'], result['hold']))
    interaction = np.concatenate([shared['ppi_'+s] for s in SPLITS])
    scalar = 1./float(np.sqrt(np.mean(interaction[rows['fit']].astype(np.float64)**2)))
    identity = np.concatenate((all_family, interaction*scalar), 1).astype(np.float32)
    c.write(out/'active/identities'/stage.f.BASE/'metadata.json', dict(interaction_scalar=scalar))
    arrays = dict(decoder=decoder, encoder=encoding.cpu().numpy(), memory=coeff, matched=residual,
                  catalog=catalog, genes=genes, identity=identity, shift_beta=beta,
                  family_basis=basis, family_mean=mean, family_scale=scale,
                  control_mean=cm, control_std=cs, matched_control_means=matched['control_means'][matched_rows])
    for s in SPLITS:
        arrays.update({f'perts_{s}': perts[s], f'rows_{s}': rows[s], f'shift_{s}': shifts[s],
                       f'control_{s}': control64[s]})
        c.save(out/'truth'/f'{s}.npz', perts=perts[s], historical=hist[rows[s]], current=current[rows[s]], genes=genes)
    c.save(out/'inputs.npz', **arrays)
    c.write(out/'protocol.json', dict(split=args.split, counts={s:len(perts[s]) for s in SPLITS},
        source_commit=os.environ['GITHUB_SHA'], teacher_seed=SEEDS[0], student_seeds=SEEDS,
        teacher_epochs=25, student_epochs=16, hyperparameter_search=False,
        model='Frozen full240 FiLM + spectral-G/GenePT + C304 pre-normalization learned balance',
        response_family_teacher_memory_graph_observations_fitted_on='FIT only',
        fixed_external_annotation_maps=True, interaction_scalar=scalar, family_config=family_config,
        control_branch=str(control_root), control_branch_refit_scope='FIT only, TUNE-selected stopping',
        evaluation_populations=['historical MIL treated/current controls', 'pinned Hopfield current-QC treated/current controls'],
        gain=1., shift_ridge=10000., checkpoint_selection=False,
        no_architecture_or_loss_changes=True, production_baseline_unchanged=True))
    c.write(out/'input_references.json', refs)
    recipe.emit('SPLIT_INPUTS_READY', dict(split=args.split, counts={s:len(perts[s]) for s in SPLITS}))


def cells(args):
    import h5py
    from anndata.io import read_elem
    from rico.config import MatchedControlTransportConfig
    from rico.domain.transport_residuals import _whiten_on_controls, _pairwise_squared_distances, _sinkhorn_plan
    from rico.domain.control_state import _load_program_bank
    from rico.data.fast_h5ad import FastH5ADLoader
    from rico.solvers.nnls import prepare_dense_nnls, solve_dense_nnls_tensor
    out = args.out/args.split
    refs = c.panel.read_json(out/'input_references.json')
    checked(RAW/'historical_atlas.h5ad', '51d6c7ecb349d34ec4c0e1bfb44a6d832e4113b26f46a319fc7993c028a5f060', refs)
    checked(RAW/'current_atlas.h5ad', '9438ee7004c2f68b2bdeb98a6216b5218a89417d4d95cddce431aaca2f74b45b', refs)
    bankroot = Path('/home/machina/rico-paper-direct-svd/inputs/programs')
    checked(bankroot/'control_program_bank.npz', '4432d031f609bfa6a5a6aa2d23194da26d1bbd83d3c7dc5106143a70469c2104', refs)
    checked(bankroot/'control_program_bank.json', 'b856eee81ec91e767ddc88be41edb10aa84f4b05cb12f04f622e9f154c12833b', refs)
    bank = _load_program_bank(bankroot/'control_program_bank.npz', bankroot/'control_program_bank.json')
    state = c.load(CONTROL[args.split]/'data/control_state.npz')
    z = c.load(out/'inputs.npz'); perts = z['perts_fit']; genes = z['genes']; n = len(perts)
    _, singular, vh = np.linalg.svd(z['memory'].astype(np.float64), full_matrices=False)
    basis = vh[:64].T.astype(np.float32); response = z['memory']@basis
    mean = response.mean(0, keepdims=True); std = np.maximum(response.std(0, keepdims=True), 1e-6)
    mapping = (z['encoder']@basis).astype(np.float32); pt = tensor(mapping)
    with h5py.File(RAW/'historical_atlas.h5ad', 'r') as f:
        obs = read_elem(f['obs']); var = read_elem(f['var'])
    selected = np.flatnonzero(obs['gene'].astype(str).isin(set(perts)).to_numpy() & obs['qc_pass_minimal'].to_numpy(bool))
    ids = np.asarray(obs.index[selected], dtype=str); labels = np.asarray(obs.iloc[selected]['gene'], dtype=str)
    known = {str(v):i for i,v in enumerate(state['cell_ids'])}
    shared = np.array([known.get(v,-1) for v in ids]); missing = np.flatnonzero(shared<0)
    gl = {str(v):i for i,v in enumerate(var['gene_id'])}
    gi = np.array([gl[g] for g in genes]); ci = np.array([gl[g] for g in bank.gene_ids])
    projection = np.empty((len(ids),64), np.float32)
    extra_expression = np.empty((len(missing),2000), np.float32)
    missing_index = {int(v):i for i,v in enumerate(missing)}
    with h5py.File(RAW/'historical_atlas.h5ad', 'r') as f:
        for start in range(0,len(ids),1024):
            end = min(start+1024,len(ids)); block = np.asarray(f['X'][selected[start:end],:], np.float32)
            projection[start:end] = (tensor(block[:,gi])@pt).cpu().numpy()
            for i in range(start,end):
                if i in missing_index: extra_expression[missing_index[i]] = block[i-start,ci]
            if start%32768 == 0: recipe.emit('CELLS_PROJECTED', dict(split=args.split, rows=end,total=len(ids)))
    fitstate = np.empty((len(ids),20), np.float32)
    fitstate[shared>=0] = state['coefficients'][shared[shared>=0]]
    if len(missing):
        kernel = prepare_dense_nnls(bank.programs, device='cuda')
        fitstate[missing] = solve_dense_nnls_tensor(tensor(extra_expression), kernel, max_iterations=1500,
                                                  tolerance=1e-5).coefficients.cpu().numpy()
    controlmask = state['split_labels'].astype(str) == 'control'
    controls = state['coefficients'][controlmask]; assert len(controls) == 10576
    both = np.concatenate((controls,fitstate))
    white = _whiten_on_controls(both, np.arange(len(both))<len(controls), ridge=1e-4)
    wc, wf = tensor(white[:len(controls)]), tensor(white[len(controls):])
    with h5py.File(RAW/'current_atlas.h5ad', 'r') as f: co = read_elem(f['obs'])
    cl = {str(v):i for i,v in enumerate(co.index)}
    cr = np.array([cl[str(v)] for v in state['cell_ids'][controlmask]])
    with FastH5ADLoader(RAW/'current_atlas.h5ad') as atlas:
        cp = tensor(atlas.read_selected(row_idx=cr, gene_ids=tuple(genes)).values)@pt
    bags = np.zeros((n,192,64), np.float32); masks = np.zeros((n,192), bool)
    bagids = np.full((n,192),'',dtype=f'U{max(map(len,ids))}')
    cfg = MatchedControlTransportConfig(); errors=[]; counts=[]
    export_all = getattr(args, 'export_all_cells', False)
    full_values=[]; full_ids=[]
    for j,p in enumerate(perts):
        ix = np.flatnonzero(labels==p); assert len(ix)>0
        cost = _pairwise_squared_distances(wf[ix],wc)/20.
        tm = torch.full((len(ix),),1./len(ix),device='cuda')
        cm = torch.full((len(wc),),1./len(wc),device='cuda')
        plan = _sinkhorn_plan(cost,tm,cm,cfg).plan
        matched = (plan/plan.sum(1,keepdim=True).clamp_min(1e-30))@cp
        anchor = tensor(z['matched_control_means'][j])@pt
        residual = tensor(projection[ix])-matched-(anchor-matched.mean(0))
        errors.append(float(abs(residual.mean(0)-tensor(response[j])).max()))
        if export_all:
            full_values.append(((residual.cpu().numpy()-mean)/std).astype(np.float32))
            full_ids.append(ids[ix])
        chosen = c.a._select_even_rows(np.arange(len(ix)),192); k=len(chosen)
        bags[j,:k] = ((residual.cpu().numpy()[chosen]-mean)/std).astype(np.float32)
        masks[j,:k] = True; bagids[j,:k] = ids[ix[chosen]]; counts.append(len(ix))
        if j%200 == 0: recipe.emit('CELLS_MATCHED', dict(split=args.split, perts=j,total=n,error=max(errors)))
    assert max(errors)<.003, max(errors)
    valid = bags[masks].astype(np.float64)
    norm_mean=valid.mean(0,keepdims=True); norm_std=np.maximum(valid.std(0,keepdims=True),1e-6)
    bags=((bags.astype(np.float64)-norm_mean)/norm_std).astype(np.float32); bags[~masks]=0.
    c.save(out/'teacher_inputs.npz', new_bags=bags,masks=masks,cell_ids=bagids,counts=np.array(counts),
           perts_fit=perts,response_basis=basis,new_mean=mean,new_std=std,
           normalizer_mean=norm_mean,normalizer_std=norm_std,fit_cell_ids=ids)
    if export_all:
        values=((np.concatenate(full_values).astype(np.float64)-norm_mean)/norm_std).astype(np.float32)
        c.save(out/'all_cells.npz',values=values,cell_ids=np.concatenate(full_ids),
               offsets=np.r_[0,np.cumsum(counts)].astype(np.int64),perts=perts,
               response_basis=basis,new_mean=mean,new_std=std,normalizer_mean=norm_mean,normalizer_std=norm_std)
    c.write(out/'cell_build.json', dict(FIT_cells=len(ids),restored_cells=len(missing),controls=len(controls),
        maximum_mean_error=max(errors),sampled_cells=int(masks.sum()),TUNE_HOLD_expression_used=False))
    c.write(out/'input_references.json', refs)
    recipe.emit('CELLS_READY', dict(split=args.split, FIT_cells=len(ids),maximum_mean_error=max(errors)))


class SplitEpisodeGraph(recipe.EpisodeGraph):
    """Original episode operator, with inactive catalog nodes allowed in strict."""
    def __init__(self, ctx, all_family, nodes, values):
        fit = all_family[nodes['fit'][:,0]]
        normalized = F.normalize((all_family-fit.mean(0))/fit.std(0,unbiased=False).clamp_min(1e-6),dim=1)
        self.similarity = normalized@normalized[nodes['fit'][:,0]].T
        self.nodes = nodes['fit']; self.n=len(fit)
        self.row = torch.full((len(all_family),),-1,dtype=torch.long,device='cuda')
        self.row[self.nodes[:,0]] = torch.arange(self.n,device='cuda')
        self.values=values; self.template=ctx['graph']['fit']


def graphs(args):
    out=args.out/args.split; z=c.load(out/'inputs.npz')
    refs=c.panel.read_json(out/'input_references.json')
    manifest=c.panel.read_json(GRAPH/'graph/manifest.json')
    for name in ('graph_tensors.pt','topology_and_donors.npz'):
        checked(GRAPH/'graph'/name,manifest['sha256'][name],refs)
    template=torch.load(GRAPH/'graph/graph_tensors.pt',map_location='cuda',weights_only=True)
    old=c.load(GRAPH/'graph/topology_and_donors.npz')
    count=len(z['catalog']); allnodes=torch.empty((count,21),dtype=torch.long,device='cuda')
    alltemplates={k:torch.empty((count,*template['fit'][k].shape[1:]),dtype=template['fit'][k].dtype,device='cuda')
                  for k in ('text','root_weight','child_weight')}
    global_for_catalog=[]
    for s in SPLITS:
        ix=tensor(old['nodes_'+s]); allnodes[ix[:,0]]=ix; global_for_catalog.append(ix[:,0])
        for k in alltemplates: alltemplates[k][ix[:,0]]=template[s][k]
    global_for_catalog=torch.cat(global_for_catalog)
    assert torch.equal(global_for_catalog.sort().values,torch.arange(count,device='cuda'))
    family=torch.empty((count,64),device='cuda');family[global_for_catalog]=tensor(z['identity'][:,:64])
    nodes={s:allnodes[global_for_catalog[tensor(z['rows_'+s])]] for s in SPLITS}
    fit=family[nodes['fit'][:,0]]; n=len(fit)
    norm=F.normalize((family-fit.mean(0))/fit.std(0,unbiased=False).clamp_min(1e-6),dim=1)
    similarity=norm@norm[nodes['fit'][:,0]].T
    _,_,vh=np.linalg.svd(z['memory'].astype(np.float64),full_matrices=False)
    basis=vh[:64].T.astype(np.float32); coordinates=z['memory']@basis
    mean=coordinates.mean(0,keepdims=True);std=np.maximum(coordinates.std(0,keepdims=True),1e-6)
    values=tensor((coordinates-mean)/std)
    row=torch.full((count,),-1,dtype=torch.long,device='cuda');row[nodes['fit'][:,0]]=torch.arange(n,device='cuda')
    graphs={}; audit={}
    for s in SPLITS:
        local=nodes[s]; logits=similarity[local].clone()
        if s=='fit': logits.scatter_(2,torch.arange(n,device='cuda')[:,None,None].expand(-1,21,1),-torch.inf)
        top=logits.topk(16,dim=-1); weights=F.softmax(top.values/.18,dim=-1)
        proxy=(weights[...,None]*values[top.indices]).sum(2)
        observed=row[local]>=0
        if s=='fit': observed &= row[local]!=torch.arange(n,device='cuda')[:,None]
        assert not observed[:,0].any()
        seed=torch.where(observed[...,None],values[row[local].clamp_min(0)],proxy)
        graphs[s]=dict(seed=seed,observed=observed,**{k:v[local[:,0]] for k,v in alltemplates.items()})
        audit[s]=dict(queries=len(local),observed_fraction=float(observed.float().mean()),root_unobserved=True)
    episode=SplitEpisodeGraph({'graph':graphs},family,nodes,values)
    probe=torch.arange(min(n,64),device='cuda')
    ordinary=episode.build(probe)
    for k in ordinary: torch.testing.assert_close(ordinary[k],graphs['fit'][k][probe],rtol=0,atol=0)
    hidden=episode.hide(probe,torch.Generator(device='cuda').manual_seed(123460+8871))
    before=episode.build(probe,hidden); altered=values.clone();altered[hidden]+=1000.
    after=episode.build(probe,hidden,altered)
    assert torch.equal(before['seed'],after['seed'])
    torch.save(stage.cpu(dict(graph=graphs,nodes=nodes,family=family,values=values)),out/'graph.pt')
    c.save(out/'graph_response_projection.npz',basis=basis,mean=mean,std=std)
    c.write(out/'graph_audit.json',dict(splits=audit,eligible_FIT=n,inactive_catalog=count-sum(len(z['perts_'+s]) for s in SPLITS),
        withheld_response_mutation_invariant=True,ordinary_episode_graph_exact=True))
    c.write(out/'input_references.json',refs)
    recipe.emit('GRAPHS_READY',dict(split=args.split,FIT=n))


def load(out):
    z=c.load(out/'inputs.npz');bags=c.load(out/'teacher_inputs.npz')
    graph=torch.load(out/'graph.pt',map_location='cuda',weights_only=True)
    ctx=dict(student_features={s:tensor(z['identity'][z['rows_'+s]]) for s in SPLITS},
             memory=tensor(z['memory']),decoder=z['decoder'],shifts={s:z['shift_'+s] for s in SPLITS},
             perts={s:z['perts_'+s] for s in SPLITS},graph=graph['graph'])
    fit=dict(identity=torch.cat((ctx['student_features']['fit'],tensor(z['control_fit'])),1),
             bag=tensor(bags['new_bags']),mask=tensor(bags['masks']),memory=ctx['memory'],
             decoder=tensor(z['decoder']),matched=tensor(z['matched']),
             mean=tensor(z['memory'].mean(0)),std=tensor(np.maximum(z['memory'].std(0),1e-6)))
    episode=SplitEpisodeGraph(ctx,graph['family'],graph['nodes'],graph['values'])
    return ctx,fit,bags,episode


def teacher(args):
    out=args.out/args.split;ctx,fit,bags,episode=load(out)
    model=recipe.FilmTeacher(bags);coordinates=recipe.anchor_targets(fit,out)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=True)
    gen=torch.Generator(device='cuda').manual_seed(SEEDS[0]+91)
    folder=out/'teacher25';folder.mkdir(exist_ok=True);history=[]
    diags=[teacher_diagnostic(model,fit,coordinates,0)]
    for epoch in range(1,26):
        model.eval();bank=recipe.teacher_bank(model,fit);model.train()
        order=torch.randperm(len(bank),device='cuda',generator=gen);sums={};norms=[]
        for start in range(0,len(bank),128):
            idx=order[start:start+128]
            loss,parts=recipe.teacher_loss(model,fit,bank,idx,coordinates,min(epoch,15))
            opt.zero_grad(set_to_none=True);loss.backward()
            norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)))
            opt.step()
            for k,v in parts.items():sums[k]=sums.get(k,0.)+len(idx)*float(v.detach())
        history.append(dict(epoch=epoch,losses={k:v/len(bank) for k,v in sums.items()},max_gradient_norm=max(norms)))
        c.write(folder/'history.json',history)
        if epoch in (1,5,15,25):
            diags.append(teacher_diagnostic(model,fit,coordinates,epoch));c.write(folder/'diagnostics.json',diags)
        if epoch in (1,5,10,15,20,25):recipe.emit('TEACHER',dict(split=args.split,**history[-1]))
    model.eval();keys=recipe.teacher_bank(model,fit)
    torch.save(dict(state_dict=stage.cpu(model.state_dict()),optimizer=stage.cpu(opt.state_dict()),epoch=25,seed=SEEDS[0]),folder/'teacher.pt')
    c.save(folder/'keys.npz',keys=keys.cpu().numpy())
    recipe.emit('TEACHER_READY',dict(split=args.split,sha256=c.base.sha(folder/'teacher.pt')))


def model_for(out,seed):
    core=stage.initialize(out,seed,'graph_genept');del core.metric;del core.metric_origin
    return BalancedIdentityMetricStudent(core,'pre',.1)


def score_predictions(out,folder):
    result={};profiles={}
    for s in ('tune','hold'):
        pred=c.load(folder/f'{s}.npz');truth=c.load(out/'truth'/f'{s}.npz')
        np.testing.assert_array_equal(pred['perts'],truth['perts'])
        for population_name in ('historical','current'):
            target=truth[population_name];p=pred['gene_delta']
            result[f'{s}_{population_name}_PD']=float(c.panel.pearson_delta(p,target))
            a=p-p.mean(1,keepdims=True);d=target-target.mean(1,keepdims=True)
            pd=(a*d).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(d,axis=1)+1e-8)
            magnitude=np.sqrt(np.mean(target.astype(np.float64)**2,axis=1))
            edges=np.quantile(magnitude,[0,.25,.5,.75,1.])
            bins=np.minimum(np.searchsorted(edges[1:-1],magnitude,side='right'),3)
            profiles[f'{s}_{population_name}']=[dict(quartile=q+1,n=int((bins==q).sum()),
                mean_PD=float(pd[bins==q].mean()),mean_truth_RMS=float(magnitude[bins==q].mean())) for q in range(4)]
            c.save(folder/f'errors_{s}_{population_name}.npz',perts=pred['perts'],pearson_delta=pd,
                   truth_RMS=magnitude,predicted_RMS=np.sqrt(np.mean(p.astype(np.float64)**2,axis=1)))
    c.write(folder/'error_profiles.json',profiles)
    return result


def student(args):
    out=args.out/args.split;seed=args.seed
    ctx,fit,bags,episode=load(out);keys=tensor(c.load(out/'teacher25/keys.npz')['keys'])
    model=model_for(out,seed);opt=b.optimizer(model,True)
    order_gen=torch.Generator(device='cuda').manual_seed(seed+29)
    hide_gen=torch.Generator(device='cuda').manual_seed(seed+7441)
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(SEEDS[0]+8701))[:128]
    folder=out/'students'/f's{seed}';folder.mkdir(parents=True,exist_ok=True)
    history=[];diags=[b.diagnostic(model,ctx,fit,keys,episode,idx,0,True)]
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];groups=b.direct.parameter_groups(named)
    for epoch in range(1,17):
        lr=.001 if epoch<=8 else .0003
        for group in opt.param_groups:group['lr']=lr*group['multiplier']
        model.train();order=torch.randperm(len(keys),device='cuda',generator=order_gen);sums={};norms=[]
        for step,start in enumerate(range(0,len(keys),128)):
            ix=order[start:start+128];hidden=episode.hide(ix,hide_gen)
            total,parts,_,_=b.objective(model,ctx,fit,keys,ix,episode,hidden,joint=True)
            opt.zero_grad(set_to_none=True);total.backward()
            norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)))
            if step==0:before=[p.detach().clone() for _,p in named]
            opt.step()
            if step==0:updates=b.direct.group_stats([p.detach()-v for (_,p),v in zip(named,before)],named,groups)
            for k,v in parts.items():sums[k]=sums.get(k,0.)+len(ix)*float(v.detach())
        history.append(dict(epoch=epoch,lr=lr,losses={k:v/len(keys) for k,v in sums.items()},
                            max_gradient_norm=max(norms),first_step_updates=updates))
        diags.append(b.diagnostic(model,ctx,fit,keys,episode,idx,epoch,True))
        c.write(folder/'history.json',history);c.write(folder/'diagnostics.json',diags)
        if epoch in (1,8,16):recipe.emit('STUDENT',dict(split=args.split,seed=seed,epoch=epoch,losses=history[-1]['losses']))
    torch.save(dict(state_dict=stage.cpu(model.state_dict()),optimizer=stage.cpu(opt.state_dict()),
                    seed=seed,epoch=16),folder/'model.pt')
    with torch.no_grad():pred=recipe.predict(model,ctx,keys)
    for s in SPLITS:c.save(folder/f'{s}.npz',**pred[s])
    frozen=dict(seed=seed,checkpoint_sha256=c.base.sha(folder/'model.pt'),
                prediction_sha256={s:c.base.sha(folder/f'{s}.npz') for s in SPLITS},
                no_checkpoint_or_hyperparameter_selection=True)
    c.write(folder/'prediction_freeze.json',frozen)
    result=dict(split=args.split,**frozen,**score_predictions(out,folder))
    c.write(folder/'result.json',result)
    recipe.emit('SPLIT_RESULT',result)


def verify(args):
    out=args.out/args.split;ctx,fit,bags,episode=load(out)
    refs=c.panel.read_json(out/'input_references.json')
    for path,sha in refs.items():assert c.base.sha(Path(path))==sha,path
    teacher=recipe.FilmTeacher(bags)
    teacher.load_state_dict(torch.load(out/'teacher25/teacher.pt',map_location='cpu',weights_only=True)['state_dict']);teacher.eval()
    keys=recipe.teacher_bank(teacher,fit)
    np.testing.assert_array_equal(keys.cpu().numpy(),c.load(out/'teacher25/keys.npz')['keys'])
    del teacher;gc.collect();torch.cuda.empty_cache()
    rows=[]
    for seed in SEEDS:
        folder=out/'students'/f's{seed}';row=c.panel.read_json(folder/'result.json');rows.append(row)
        assert c.base.sha(folder/'model.pt')==row['checkpoint_sha256']
        model=model_for(out,seed);model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True)['state_dict'])
        with torch.no_grad():pred=recipe.predict(model,ctx,keys)
        for s in SPLITS:
            assert c.base.sha(folder/f'{s}.npz')==row['prediction_sha256'][s]
            for k,value in c.load(folder/f'{s}.npz').items():np.testing.assert_array_equal(pred[s][k],value)
        metrics=score_predictions(out,folder)
        for k,value in metrics.items():assert row[k]==value
        del model;gc.collect();torch.cuda.empty_cache()
    aggregate={k:dict(mean=float(np.mean([r[k] for r in rows])),std=float(np.std([r[k] for r in rows],ddof=1)))
               for k in rows[0] if k.endswith('_PD')}
    c.write(out/'summary.json',dict(split=args.split,rows=rows,aggregate=aggregate,teacher_fixed=True,
            no_best_seed_selection=True,no_checkpoint_selection=True,production_baseline_changed=False))
    c.write(out/'runner_verification.json',dict(verified=True,teacher_key_replay_max_error=0.,
            students_replayed=len(rows),prediction_replay_max_error=0.,source_hashes_unchanged=True))
    recipe.emit('SPLIT_VERIFIED',dict(split=args.split,aggregate=aggregate))


def summarize(args):
    a=c.panel.read_json(args.out/'strict/summary.json');d=c.panel.read_json(args.out/'expanded/summary.json')
    delta={k:d['aggregate'][k]['mean']-a['aggregate'][k]['mean'] for k in a['aggregate']}
    c.write(args.out/'summary.json',dict(strict=a,expanded=d,expanded_minus_strict=delta,
        matched_teacher_seed=SEEDS[0],matched_student_seeds=SEEDS,
        validation_test_membership_identical=True,architecture_training_recipe_identical=True))
    c.write(args.out/'runner_verification.json',dict(verified=True,strict_verified=True,expanded_verified=True,
        checkpoints_replayed=6,teacher_checkpoints_replayed=2,prediction_replay_max_error=0.))
    recipe.emit('FINAL_COMPARISON',dict(strict=a['aggregate'],expanded=d['aggregate'],delta=delta))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','cells','graphs','teacher','student','verify','summarize'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--split',choices=('strict','expanded'),default='strict')
    parser.add_argument('--seed',type=int,default=SEEDS[0],choices=SEEDS)
    args=parser.parse_args()
    assert os.environ.get('GITHUB_ACTIONS')=='true','Execute through the authenticated L4 Actions runner'
    assert socket.gethostname()=='mantra-rico-l4',socket.gethostname()
    assert torch.cuda.is_available() and 'L4' in torch.cuda.get_device_name(0)
    c.base.seed_all(SEEDS[0]);stage.d.PRESERVE_QUERY_CORE=True
    torch.backends.mha.set_fastpath_enabled(False)
    globals()[args.phase](args)


if __name__=='__main__':main()
