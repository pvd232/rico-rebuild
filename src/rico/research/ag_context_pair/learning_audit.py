"""Matched learning diagnostics; TUNE targets are evaluation-only, never loss inputs."""
from __future__ import annotations
import argparse, gc, os, shutil
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .model import Config, Model
from .inputs import load, level
from .runner import configure_reproducible_torch, select
from rico.research.matched_identity.runner import target_distribution, corr, corr64
from rico.research.architecture_sweep.io import read, write, sha, publish
from rico.domain.asymmetric_calibrated import calibrated_weights

OBSERVE = {0, 1, 2, 5, 10, 20, 40, 60, 90, 120}

def donor_logprob(sim, fit=False):
    logits = sim / .041
    if fit:
        logits = logits.clone()
        logits.fill_diagonal_(-1e9)
    return F.log_softmax(logits, dim=1)

@torch.no_grad()
def tune_reference(fit, tune):
    def norm(c): return F.normalize(c-c.mean(1, keepdim=True), dim=1)
    return F.softmax(norm(tune) @ norm(fit).T / .043, dim=1).detach()

@torch.no_grad()
def accuracy(pred, truth):
    return {'PD': float(corr(pred, truth).mean()),
            'MSE': float((pred-truth).square().mean())}

@torch.no_grad()
def metrics(model, p, references, policy):
    model.eval(); z, _ = model.identity(p)
    from rico.domain.asymmetric_hopfield import views
    keys = model.hop(views(z[p['rows']['fit']], p['fit_response']))
    result = {}
    for split in ('fit', 'tune'):
        sim = model.hop(views(z[p['rows'][split]])) @ keys.T
        logw = donor_logprob(sim, split == 'fit')
        masked = sim.clone()
        if split == 'fit': masked.fill_diagonal_(-1e9)
        w = calibrated_weights(masked, policy)
        if split == 'fit' and bool(w.diag().any()): raise ValueError('Self donor')
        truth = p['fit_values'] if split == 'fit' else p['tune_values']
        item = {'donor_KL': float(F.kl_div(logw, references[split], reduction='batchmean'))}
        for name, weights in (('training_readout', logw.exp()), ('deployment_readout', w)):
            matched = weights @ p['fit_values']
            item[name] = {'matched': accuracy(matched, truth),
                          'global': accuracy(matched+p[split+'_shift'], p[split+'_truth'])}
        result[split] = item
    return result

def gradient_groups(model, explicit=None):
    groups = {}
    for name, parameter in model.named_parameters():
        parts = name.split('.')
        group = '.'.join(parts[:2]) if parts[0] in ('layers','blocks') else parts[0]
        item = groups.setdefault(group, {'squared_norm': 0., 'nonzero_tensors': 0, 'trainable_tensors': 0})
        item['trainable_tensors'] += int(parameter.requires_grad)
        grad = parameter.grad if explicit is None else explicit.get(name)
        if grad is not None:
            item['squared_norm'] += float(grad.square().sum())
            item['nonzero_tensors'] += int(bool(grad.count_nonzero()))
    return groups

@torch.no_grad()
def initialize_active_readout(model, p, seed):
    # Prespecified 0.1% relative FIT identity norm; changes initialization only.
    generator = torch.Generator(device='cuda').manual_seed(seed + 9821)
    w = model.readout.weight
    w.copy_(torch.randn(w.shape, generator=generator, device=w.device) / 8.)
    model.readout.bias.zero_()
    _, delta = model.identity(p); ix = p['rows']['fit']
    factor = .001 * p['clean_identity'][ix].norm() / delta[ix].norm().clamp_min(1e-12)
    w.mul_(factor)
    _, delta = model.identity(p)
    return float(delta[ix].norm()/p['clean_identity'][ix].norm())


def run_one(source, out, p, references, cfg, seed, active):
    configure_reproducible_torch(seed, torch.device('cuda'))
    d = level(p, cfg)
    saved = torch.load(source/'incumbent/checkpoints/response_x0.25'/f'{seed}.pt', map_location='cpu', weights_only=True)
    model = Model(cfg, d, saved).cuda()
    initial_drift = initialize_active_readout(model, d, seed) if active else 0.
    name = cfg.name + ('_active_init' if active else '_zero_init')
    folder = out/name/str(seed); folder.mkdir(parents=True, exist_ok=True)
    fixed = saved['policy']; best, _ = select(model, d, 0, fixed)
    state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    optim = torch.optim.AdamW([v for n,v in model.named_parameters() if not n.startswith('hop.')], lr=.0002, weight_decay=.001, fused=True)
    history = [{'step':0, **metrics(model, d, references, fixed)}]; gradients = []
    for step in range(1, 121):
        model.train(); optim.zero_grad(set_to_none=True)
        sim, delta = model.similarity(d, 'fit')
        kl = F.kl_div(donor_logprob(sim, True), references['fit'], reduction='batchmean')
        penalty = delta[d['rows']['fit']].square().mean()/1.4**2
        task_groups = None
        if active and step in (1,2,10):
            named = [(n,v) for n,v in model.named_parameters() if v.requires_grad]
            task_grads = torch.autograd.grad(kl, [v for _,v in named], retain_graph=True, allow_unused=True)
            task_groups = gradient_groups(model, dict(zip([n for n,_ in named],task_grads)))
            del task_grads
        loss = kl + .1*penalty; loss.backward()
        if step in (1,2,10): gradients.append({'step':step,'groups':gradient_groups(model),'KL_only_groups':task_groups})
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(norm)): raise ValueError('Nonfinite')
        optim.step()
        if step == 1 or step % 10 == 0:
            pol, _ = select(model, d, step, fixed)
            if pol['tune_pd'] > best['tune_pd'] + 1e-8:
                best = pol; state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if step in OBSERVE:
            history.append({'step':step, **metrics(model,d,references,fixed)})
            write(folder/'history.json',history)
    write(folder/'gradients.json', gradients)
    model.load_state_dict(state); model.eval()
    # Audit original trajectory without replacing its outputs.
    parity = None
    if not active:
        old = torch.load(source/'results'/cfg.name/str(seed)/'checkpoint.pt', map_location='cpu', weights_only=True)
        parity = best == old['policy'] and all(torch.equal(state[k],v) for k,v in old['state_dict'].items())
        if not parity: raise ValueError('Instrumented replay differs from original trajectory')
    if active:
        for group, item in gradients[0]['KL_only_groups'].items():
            if group.startswith(('layers.','blocks.','fuse')) and not item['nonzero_tensors']:
                raise ValueError('First task gradient still blocked: '+group)
    torch.save({'state_dict':state,'config':cfg.record(),'policy':best,'seed':seed},folder/'checkpoint.pt')
    with torch.no_grad():
        predictions = {s:model.predict(d,s,best).cpu().numpy() for s in ('tune','hold')}
    np.savez_compressed(folder/'predictions.npz', **predictions)
    row = {'name':name,'config':cfg.record(),'seed':seed,'active_init':active,
           'initial_FIT_relative_identity_drift':initial_drift,'policy':best,
           'original_selected_weights_and_policy_exact':parity,
           'selected_metrics':metrics(model,d,references,best),
           'checkpoint_sha256':sha(folder/'checkpoint.pt'),
           'predictions_sha256':sha(folder/'predictions.npz')}
    write(folder/'receipt.json',row)
    print('AUDIT_FIT',name,seed,'selected',best['epoch'],flush=True)
    del model, optim, state, d; gc.collect(); torch.cuda.empty_cache()
    return row

def run(source, out, phase):
    out.mkdir(parents=True,exist_ok=True); p = load(source)
    references = {'fit':target_distribution(p)}
    bundle = source/'incumbent/shared_mil/response_target_bundle.npz'
    with np.load(bundle,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['coefficient_targets_fit'],p['fit_coefficient'].cpu().numpy())
        references['tune'] = tune_reference(p['fit_coefficient'],torch.tensor(z['coefficient_targets_tune'],device='cuda'))
    spec = {'phase':phase,'source_run':36185747873,'source_path':str(source),
            'commit':os.environ.get('GITHUB_SHA'),'run_id':os.environ.get('GITHUB_RUN_ID'),
            'FIT_self_exclusion':True,'TUNE_reference_used_only_in_metrics':True,
            'metrics_state':'post_update','trajectory_decode_policy':'fixed original checkpoint policy',
            'original_loss_and_optimizer_unchanged':True,'active_init_relative_norm':.001,
            'response_bundle_sha256':sha(bundle),'HOLD_used_only_after_selection':True}
    write(out/'spec.json',spec)
    for src, dst in ((source/'results/cloud_snapshot.ref.json','source_results.ref.json'),
                     (source/'alphagenome/feature_lock.json','feature_lock.json')):
        shutil.copy2(src,out/dst)
    shutil.copy2(Path(__file__),out/'learning_audit.py')
    cfg = Config('union4_multimodal_full',depth=4,shortcuts=True,alphagenome='multimodal',context_scope='full')
    configs = [(cfg,s) for s in (123457,123458,123459)]
    if phase == 'diagnose': configs.append((Config('mlp_ag_off',shortcuts=True),123457))
    rows = [run_one(source,out,p,references,c,s,phase=='active') for c,s in configs]
    write(out/'selection_frozen.json',{'rows':rows,'HOLD_truth_read':False})
    scoring = read(source/'data/scoring_source.json')
    if sha(scoring['scoring_path']) != scoring['scoring_sha256']: raise ValueError('Scoring drift')
    with np.load(scoring['scoring_path'],allow_pickle=False) as z: truth = z['global_delta_hold'].copy()
    for row in rows:
        with np.load(out/row['name']/str(row['seed'])/'predictions.npz',allow_pickle=False) as z:
            row['hold_PD'] = float(corr64(z['hold'],truth).mean())
    write(out/'summary.json',{'spec':spec,'rows':rows})
    print('AUDIT_SCORED',[(r['name'],r['seed'],r['hold_PD']) for r in rows],flush=True)


def verify(source,out):
    summary=read(out/'summary.json'); p=load(source); checks=[]
    for row in summary['rows']:
        configure_reproducible_torch(row['seed'],torch.device('cuda'))
        cfg=Config(**row['config']); d=level(p,cfg); folder=out/row['name']/str(row['seed'])
        for fname,key in (('checkpoint.pt','checkpoint_sha256'),('predictions.npz','predictions_sha256')):
            if sha(folder/fname)!=row[key]: raise ValueError('Saved artifact drift')
        saved=torch.load(source/'incumbent/checkpoints/response_x0.25'/f"{row['seed']}.pt",map_location='cpu',weights_only=True)
        model=Model(cfg,d,saved).cuda(); cp=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(cp['state_dict']); model.eval()
        with np.load(folder/'predictions.npz',allow_pickle=False) as z,torch.no_grad():
            for split in ('tune','hold'): np.testing.assert_array_equal(model.predict(d,split,cp['policy']).cpu().numpy(),z[split])
        checks.append({'name':row['name'],'seed':row['seed'],'bitwise_replay':True})
        del model,cp,d; gc.collect(); torch.cuda.empty_cache()
    write(out/'verified.json',{'checks':checks,'fresh_process':True})
    ref=publish(out,'experiments/ag_learning_audit/'+summary['spec']['run_id'])
    print('AUDIT_PINNED',ref['snapshot'],flush=True)

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('diagnose','active','verify'))
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if os.environ.get('RUNNER_NAME')!='mantra-rico-l4': raise RuntimeError('Runner not authorized')
    if args.phase=='verify': verify(args.source,args.out)
    else: run(args.source,args.out,args.phase)
