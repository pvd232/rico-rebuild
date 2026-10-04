"""Resumable, HOLD-closed implementation of final_rico_ablation_plan_20261001."""
import argparse
from collections import defaultdict
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
import train_fresh_unified as fresh
from final_ablation_inputs import load_environment, regulatory_inputs, freeze_families, sha
from probe_shared_process_programs import response_basis, ridge, rewired_table, all_activities
from probe_joint_process_activity import prepare, PreparedEpisodes
from check_shared_mechanism_decoder import j
from diagnose_decoder_pressure import coefficient_query
from rico.domain.archive.shared_process_programs import ProcessPrograms, ProgramSharedDecoder
from rico.domain.archive.final_ablation_programs import FinalPrograms, MultiProgramDecoder, spectral

PLAN = Path('configs/final_rico_ablation_plan_20261001.json')
SAVED = (0,1,4,8,16)


def digest(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def save_pt(path, value):
    temporary = path.with_suffix('.tmp'); torch.save(j.stage.cpu(value), temporary); temporary.replace(path)


def code_hash():
    paths = [Path(__file__), Path(__file__).with_name('final_ablation_inputs.py'),
             Path('src/rico/domain/archive/final_ablation_programs.py'), PLAN]
    return hashlib.sha256(''.join(sha(p) for p in paths).encode()).hexdigest()


def initialize(env, monitor, seed, common=None):
    prior = fresh.SEED; fresh.SEED = seed
    try: return fresh.initialize(env, monitor, 'real', common)
    finally: fresh.SEED = prior


def construct(env, monitor, seed, common, assets, spec):
    model, cfg, initial = initialize(env, monitor, seed, common)
    model.shared_decoder = ProgramSharedDecoder.expand(model.shared_decoder)
    model.shared_decoder.activity_gain.data.zero_()
    if spec.get('program_fields') == 8:
        model.shared_decoder = MultiProgramDecoder.expand_program(model.shared_decoder)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(97113+seed-123460); torch.cuda.manual_seed(97113+seed-123460)
        model.activity = FinalPrograms(model.activity, env[1], spec, assets, model.core)
    return model, cfg, initial


def predict(model, coefficient, rows, *, factors_off=False, process_off=False, v=None):
    p = model.activity
    if process_off:
        activity = coefficient.new_zeros(len(rows), p.n_genes, len(p.outputs))
    else:
        v = p.gene_basis() if v is None else v
        if torch.is_grad_enabled():
            activity = torch.cat([checkpoint(p.forward_with_basis, q, v, use_reentrant=False) for q in rows.split(32)])
        else: activity = torch.cat([p.forward_with_basis(q, v) for q in rows.split(128)])
    if factors_off: coefficient = torch.zeros_like(coefficient)
    return (checkpoint(model.shared_decoder, coefficient, activity, use_reentrant=False)
            if torch.is_grad_enabled() else model.shared_decoder(coefficient, activity))


def objective(model, ctx, fit, keys, idx, prepared, hidden, cfg, shift):
    total, parts, _, weights = j.r.objective(model, ctx, fit, keys, idx, prepared, hidden, cfg)
    weights = weights.pow(1./j.a.POLICY['temperature_multiplier']); weights = weights/weights.sum(1,keepdim=True)
    prediction = predict(model, weights@fit['memory'], idx) + shift['fit'][idx]
    reliability = j.r.weights_for(fit,cfg,idx) if cfg.get('reliability')=='all' else 1.
    loss = cfg['gene_corr']*(reliability*(1-j.r.row_pd(prediction,fit['global_truth'][idx]))).mean()
    total = total-parts['gene_correlation']+loss; parts['gene_correlation'] = loss
    return total, parts


@torch.no_grad()
def evaluate(model, env, monitor, full=False, diagnostics=False):
    _, _, ctx, _, ep, keys, shift, truth, offsets = env
    model.eval(); scores, arrays, diag = {}, {}, {}
    saved = model.log_temperature.clone()
    model.log_temperature.add_(np.log(j.a.POLICY['temperature_multiplier']))
    try:
        with model.core.reuse_evidence():
            v = model.activity.gene_basis()
            for split in ('fit','tune'):
                chosen = torch.arange(len(truth[split]),device='cuda') if full or split=='tune' else monitor[0]
                predictions, off, nofactors = [], [], []
                for ix in chosen.split(128):
                    identity = ctx['student_features'][split][ix]
                    desc = prepare(ep, ep.roots[split][ix])
                    query = model.query(identity,desc)
                    coeff,_ = model.retrieve(query,identity,ctx['student_features']['fit'],keys,ctx['memory'],ix if split=='fit' else None)
                    rows = ix+offsets[split]
                    predictions.append(predict(model,coeff,rows,v=v)+shift[split][ix])
                    if diagnostics:
                        off.append(predict(model,coeff,rows,process_off=True)+shift[split][ix])
                        nofactors.append(predict(model,coeff,rows,factors_off=True,v=v)+shift[split][ix])
                prediction = torch.cat(predictions); target = truth[split][chosen]
                pd = j.r.row_pd(prediction,target)
                scores[split+'_PD'] = float(pd.mean())
                scores[split+'_MSE'] = float((prediction-target).square().mean())
                arrays[split+'_pd'] = pd.cpu().numpy()
                arrays[split+'_rows'] = chosen.cpu().numpy()
                if split=='tune': arrays[split+'_prediction'] = prediction.cpu().numpy()
                if diagnostics:
                    off, nofactors = torch.cat(off), torch.cat(nofactors)
                    delta = (prediction-off).square().mean(1).sqrt()/model.shared_decoder.response_rms
                    diag[split] = dict(program_relative_RMS=float(delta.square().mean().sqrt()),
                        max_query_program_relative_RMS=float(delta.max()),
                        process_off_PD=float(j.r.row_pd(off,target).mean()),
                        factors_off_PD=float(j.r.row_pd(nofactors,target).mean()))
                    arrays[split+'_process_off_pd'] = j.r.row_pd(off,target).cpu().numpy()
                    arrays[split+'_factors_off_pd'] = j.r.row_pd(nofactors,target).cpu().numpy()
                    assert float(delta.max()) <= .2501
    finally: model.log_temperature.copy_(saved)
    return scores, arrays, diag


@torch.no_grad()
def common_stage(a, env, monitor):
    path = a.folder/'common.pt'
    if path.exists():
        value = torch.load(path, map_location='cpu', weights_only=True)
        assert value['training_updates']==0 and value['seed']==a.seed and value['code_hash']==code_hash()
        print('FINAL_REUSE_COMMON', a.seed, flush=True); return
    # Family memberships are frozen before any new scores are computed.
    family_hash = freeze_families(env[1],a.folder)
    model, cfg, initial = initialize(env,monitor,a.seed)
    common = dict(state_dict=j.stage.cpu(model.state_dict()), calibration=initial['calibration'],
        initial_receipt=initial, training_updates=0, seed=a.seed, code_hash=code_hash(),
        revision=os.environ['GITHUB_SHA'], run_id=os.environ['GITHUB_RUN_ID'])
    graph, ctx, truth = env[1], env[2], env[7]
    rewired, rewiring = rewired_table(model.activity,graph)
    p = ProcessPrograms(model.activity,graph,128); p.program_depth=0
    rows = torch.arange(len(env[5]),device='cuda')
    states = torch.cat([p.base.states(q,seed=p.base.process_seed(q),depth=0)[:,p.process_nodes] for q in rows.split(128)])
    pooled = states.new_zeros(len(states),len(p.pool_count)).index_add_(1,p.pool_index,states)/p.pool_count
    deviation = (states-pooled[:,p.pool_index])/p.pool_count[p.pool_index].sqrt()
    children = torch.where((states.var(0,unbiased=False)>1e-12)&(deviation.var(0,unbiased=False)>1e-12))[0]
    regs, reg_receipt = regulatory_inputs(graph,model,a.seed)
    # Descending order permits nested 64/128/256 initial response subspaces.
    basis = response_basis(truth['fit'],256).flip(1).contiguous()
    Q, _ = torch.linalg.qr(ctx['decoder'],mode='reduced')
    projected = truth['fit'].float()@Q
    _, vectors = torch.linalg.eigh(projected.T@projected)
    shared_basis = Q@vectors[:,-128:].flip(1)
    coeff, _ = coefficient_query(model,ctx,env[4],env[5],monitor[0])
    assets = dict(rewired_nodes=rewired, children=children, basis=basis, Q=Q,
                  shared_basis=shared_basis, monitor_coefficient=coeff, **regs)
    manifest = dict(seed=a.seed, family_sha256=family_hash, graph_sha256=env[0]['graph_sha256'],
        upstream_references=ctx['input_references'], input_only_regulatory_audit=reg_receipt,
        children=len(children), response_basis_sha256=digest(basis), rewired_sha256=digest(rewired),
        rewiring=rewiring, HOLD_outcome_access=False, initial_receipt=initial, code_hash=code_hash(),
        common_predictor_initialization='Fresh predictor; pinned upstream FIT-derived assets.')
    save_pt(a.folder/'assets.pt',assets); save_pt(path,common)
    manifest.update(common_sha256=sha(path),assets_sha256=sha(a.folder/'assets.pt'))
    fresh.write(a.folder/'manifest.json',manifest)
    print('FINAL_COMMON',json.dumps({k:manifest[k] for k in ('seed','children','input_only_regulatory_audit','common_sha256','assets_sha256')}),flush=True)


@torch.no_grad()
def initialize_arm(a, env, monitor, common, assets, spec):
    path = a.armdir/'initial.pt'
    if path.exists():
        saved=torch.load(path,map_location='cpu',weights_only=True); assert saved['code_hash']==code_hash()
        print('FINAL_REUSE_INITIAL',spec['id'],flush=True);return
    model,cfg,initial=construct(env,monitor,a.seed,common,assets,spec)
    p=model.activity; rows=torch.arange(len(env[5]),device='cuda')
    inherited=spec['id'] in ('A8','A9','A10','A11','A12')
    if inherited:
        reference=torch.load(a.folder/'A1/initial.pt',map_location='cuda',weights_only=True)['state_dict']
        p.U[:len(p.pool_count)].copy_(reference['activity.U'])
        p.V.copy_(reference['activity.V']);p.field_scale.copy_(reference['activity.field_scale'])
    else:
        x=all_activities(p,rows)
        basis=assets['shared_basis'] if p.kind=='span_of_fixed_B' else assets['basis'][:,:spec['rank']]
        u=x.T@ridge(x,env[7]['fit'].float()@basis);p.U.copy_(u/spectral(u).clamp_min(1e-12))
        if p.kind=='span_of_fixed_B':p.C.copy_(p.Q.T@basis)
        else:p.V.copy_(basis)
        raw=(x@p.U)@p.gene_basis().T; rms=raw.square().mean(1).sqrt()
        p.field_scale.copy_(rms[rms>1e-12].median().clamp_min(1e-12))
    if p.fields==8:
        x=all_activities(p,rows);raw=p.raw_fields(x,p.gene_basis())
        rms=raw[:,:,1:].square().mean(1).sqrt()
        for k in range(7):p.contrast_scale[k]=rms[:,k][rms[:,k]>1e-12].median().clamp_min(1e-12)
    p.constrain();model.eval()
    coeff=assets['monitor_coefficient'];ac=p(monitor[0]);head=model.shared_decoder
    head_state=copy.deepcopy(head.state_dict());head.activity_gain[13]=1
    head.constrain()
    maximum=float((head(coeff,ac)-head(coeff,torch.zeros_like(ac))).square().mean().sqrt()/head.response_rms)
    # Restore the common head, so testing the attainable gain changes no weights.
    head.load_state_dict(head_state)
    state=dict(state_dict=model.state_dict(),code_hash=code_hash(),spec=spec,seed=a.seed,epoch=0,
               maximum_influence=maximum,initialization=initial,config=cfg,
               common_sha256=sha(a.folder/'common.pt'),assets_sha256=sha(a.folder/'assets.pt'))
    save_pt(path,state)
    fresh.write(a.armdir/'initial.json',dict(arm=spec['id'],maximum_influence=maximum,
        trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),
        U_shape=list(p.U.shape),V_shape=[p.n_genes,spec['rank']],inherited_A1_map=inherited,
        checkpoint_sha256=sha(path),common_sha256=state['common_sha256']))
    print('FINAL_INITIAL',spec['id'],maximum,flush=True)


def target_stage(a,plan):
    values={s['id']:json.loads((a.folder/s['id']/'initial.json').read_text())['maximum_influence'] for s in plan['arms'] if s['program_enabled']}
    target=min(.05,.999*min(values.values()))
    assert target>1e-5
    fresh.write(a.folder/'calibration_target.json',dict(target=target,maxima=values,code_hash=code_hash()))
    print('FINAL_TARGET',target,flush=True)


@torch.no_grad()
def calibrate(model,coeff,rows,target):
    head=model.shared_decoder; ac=model.activity(rows); state=copy.deepcopy(head.state_dict())
    def trial(gain):
        head.load_state_dict(state);head.activity_gain[13]=gain;head.constrain()
        return float((head(coeff,ac)-head(coeff,torch.zeros_like(ac))).square().mean().sqrt()/head.response_rms)
    lo,hi=0.,1.
    for _ in range(20):
        mid=(lo+hi)/2
        if trial(mid)<target:lo=mid
        else:hi=mid
    achieved=trial((lo+hi)/2)
    assert abs(achieved-target)<2e-5,(achieved,target)
    return dict(target=target,achieved=achieved,gain=float(head.activity_gain[13]))


def load_arm(a,env,monitor,common,assets,spec,latest=True):
    model,cfg,_=construct(env,monitor,a.seed,common,assets,spec)
    path=a.armdir/('latest.pt' if latest and (a.armdir/'latest.pt').exists() else 'initial.pt')
    saved=torch.load(path,map_location='cuda',weights_only=True)
    assert saved['code_hash']==code_hash() and saved['common_sha256']==sha(a.folder/'common.pt')
    assert saved['assets_sha256']==sha(a.folder/'assets.pt') and saved['spec']==spec
    model.load_state_dict(saved['state_dict'],strict=True)
    if 'calibration' not in saved:
        target=json.loads((a.folder/'calibration_target.json').read_text())['target']
        saved['calibration']=(calibrate(model,assets['monitor_coefficient'],monitor[0],target)
                              if spec['program_enabled'] else dict(target=0.,achieved=0.))
    return model,cfg,saved


def train_stage(a,env,monitor,common,assets,spec):
    model,cfg,saved=load_arm(a,env,monitor,common,assets,spec)
    opt,gain_opt=fresh.optimizers(model,cfg,'real')
    start=saved.get('epoch',0)+1
    if start>a.through:print('FINAL_REUSE_TRAINED',spec['id'],start-1,flush=True);return
    if 'optimizer' in saved:
        opt.load_state_dict(saved['optimizer']);gain_opt.load_state_dict(saved['gain_optimizer'])
    else:
        assert not opt.state and not gain_opt.state
    history=saved.get('history',[])
    if start==1:
        scores,arrays,diag=evaluate(model,env,monitor,full=True,diagnostics=True)
        np.savez_compressed(a.armdir/'epoch0.npz',**arrays)
        saved['initial_scores']=scores
    _,_,ctx,fit,ep,keys,shift,*_=env
    for epoch in range(start,a.through+1):
        tick=time.perf_counter();model.train();torch.cuda.reset_peak_memory_stats()
        lr=.001 if epoch<=8 else .0003
        for group in opt.param_groups:group['lr']=lr*group.get('multiplier',1.)
        gain_opt.param_groups[0]['lr']=.05 if epoch<=8 else .015
        order=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(a.seed+29+epoch))
        hiding=torch.Generator(device='cuda').manual_seed(a.seed+7441+epoch)
        torch.cuda.manual_seed(343434+a.seed-123460+epoch)
        gain_sum=torch.zeros_like(model.shared_decoder.activity_gain);norms=[];losses={};streams=[];gradients={}
        for step,batch in enumerate(order.split(128)):
            hidden=j.r.hide_for(ep,batch,hiding,cfg);streams.append((batch,hidden))
            prepared=PreparedEpisodes(ep,[(batch,hidden)])
            opt.zero_grad(set_to_none=True);gain_opt.zero_grad(set_to_none=True)
            with model.core.reuse_evidence():
                total,parts=objective(model,ctx,fit,keys,batch,prepared,hidden,cfg,shift)
            total.backward()
            gain=model.shared_decoder.activity_gain
            assert gain.grad is not None
            torch._assert_async((gain.grad[:13]==0).all(),'Inactive terminal gradients')
            gain_sum.add_(gain.grad.detach(),alpha=len(batch))
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=False)
            torch._assert_async(torch.isfinite(norm),'Nonfinite gradient');norms.append(norm.detach())
            if step==0:
                gradients={n:float(v.grad.norm()) for n,v in model.named_parameters()
                           if (n.startswith('activity.') or n.endswith('.context_weight')) and v.grad is not None}
                if spec['program_enabled']:
                    assert gradients.get('activity.U',0)>0
                    assert gradients.get('activity.C' if spec['basis']=='span_of_fixed_B' else 'activity.V',0)>0
            opt.step();fresh.constrain(model,'real');model.activity.constrain()
            for n,v in parts.items():losses[n]=losses.get(n,0.)+len(batch)*v.detach().double()
            del total,parts,prepared
        gain.grad=gain_sum/len(order)
        torch.nn.utils.clip_grad_norm_([gain],5.,error_if_nonfinite=True)
        gain_opt.step();fresh.constrain(model,'real');model.activity.constrain()
        torch.cuda.synchronize();train_seconds=time.perf_counter()-tick
        stream=hashlib.sha256()
        for batch,hidden in streams:stream.update(batch.cpu().numpy().tobytes());stream.update(hidden.cpu().numpy().tobytes())
        norms=torch.stack(norms)
        scores,arrays,diag=evaluate(model,env,monitor,full=epoch in SAVED,diagnostics=epoch in SAVED)
        if epoch in SAVED:np.savez_compressed(a.armdir/f'epoch{epoch}.npz',**arrays)
        with torch.no_grad():
            v=model.activity.gene_basis()
            bounds=dict(U=float(spectral(model.activity.U)),V=float(spectral(v)))
            assert max(bounds.values())<=1.5001
        row=dict(epoch=epoch,scores=scores,training_seconds=train_seconds,updates=len(norms),examples=len(order),
            losses={n:float(v/len(order)) for n,v in losses.items()},max_gradient_norm=float(norms.max()),
            clipped_steps=int((norms>5).sum()),stream_sha256=stream.hexdigest(),first_step_gradients=gradients,
            bounds=bounds,diagnostics=diag,peak_cuda_bytes=torch.cuda.max_memory_allocated(),
            decoder=model.shared_decoder.geometry(),stage_seconds=time.perf_counter()-tick)
        history.append(row)
        state=dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),gain_optimizer=gain_opt.state_dict(),
            config=cfg,epoch=epoch,spec=spec,seed=a.seed,history=history,calibration=saved['calibration'],
            initial_scores=saved['initial_scores'],code_hash=code_hash(),
            common_sha256=saved['common_sha256'],assets_sha256=saved['assets_sha256'],
            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),revision=os.environ['GITHUB_SHA'])
        save_pt(a.armdir/'latest.pt',state)
        if epoch in (1,16):
            replay=torch.load(a.armdir/'latest.pt',map_location='cuda',weights_only=True)
            model.load_state_dict(replay['state_dict'],strict=True)
            again,_,_=evaluate(model,env,monitor,full=True)
            assert max(abs(again[n]-scores[n]) for n in scores)<3e-7
            row['checkpoint_replay_verified']=True
        fresh.write(a.armdir/'training.json',dict(arm=spec['id'],seed=a.seed,epoch=epoch,history=history,
            calibration=saved['calibration'],initial_scores=saved['initial_scores'],checkpoint_sha256=sha(a.armdir/'latest.pt'),
            HOLD_outcome_access=False,status='complete' if epoch==16 else 'stage_complete'))
        print('FINAL_EPOCH',json.dumps(dict(arm=spec['id'],seed=a.seed,epoch=epoch,scores=scores,training_seconds=train_seconds)),flush=True)


def integration(a,env,monitor,common,assets,spec):
    model,cfg,saved=load_arm(a,env,monitor,common,assets,spec,latest=False)
    idx=monitor[0][:32];head=model.shared_decoder
    with torch.no_grad():
        v=model.activity.gene_basis();pred=predict(model,assets['monitor_coefficient'][:32],idx)
        assert float(spectral(v))<=1.5001
        if spec['basis']=='span_of_fixed_B':
            assert float((v-assets['Q']@(assets['Q'].T@v)).abs().max())<2e-6
        if spec['id']=='A1':save_pt(a.folder/'A1_parity.pt',dict(prediction=pred))
        if spec['id'] in ('A8','A9','A10','A11','A12'):
            ref=torch.load(a.folder/'A1_parity.pt',map_location='cuda',weights_only=True)['prediction']
            assert float((pred-ref).abs().max())<2e-6
    hidden=j.r.hide_for(env[4],idx,torch.Generator(device='cuda').manual_seed(a.seed+7442),cfg)
    prepared=PreparedEpisodes(env[4],[(idx,hidden)])
    opt,gain_opt=fresh.optimizers(model,cfg,'real')
    with model.core.reuse_evidence():
        total,parts=objective(model,env[2],env[3],env[5],idx,prepared,hidden,cfg,env[6])
    total.backward()
    gradients={n:float(v.grad.norm()) for n,v in model.named_parameters() if n.startswith('activity.') and v.grad is not None}
    if spec['program_enabled']:assert gradients.get('activity.U',0)>0
    if spec.get('program_fields')==8:assert int((head.activity_gain.grad[14:].abs()>1e-12).sum())==7
    if spec.get('grouping'):assert float(model.activity.U.grad[len(model.activity.pool_count):].norm())>0
    if spec['basis']=='gene_conditioner':assert gradients.get('activity.conditioner.2.weight',0)>0
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
    opt.step();fresh.constrain(model,'real');model.activity.constrain()
    # Post-zero-initialization update must open the conditional evidence gradients.
    if spec['id'] in ('A11','A12'):
        opt.zero_grad(set_to_none=True)
        with model.core.reuse_evidence():
            total,parts=objective(model,env[2],env[3],env[5],idx,prepared,hidden,cfg,env[6])
        total.backward()
        assert float(model.activity.tf_projection.weight.grad.norm())>0
    fresh.write(a.armdir/'integration.json',dict(arm=spec['id'],passed=True,initial_gradient_norms=gradients,
        global_gradient_norm=float(norm),discarded_updates=2 if spec['id'] in ('A11','A12') else 1,
        outcome_selection=False,HOLD_outcome_access=False,code_hash=code_hash()))
    print('FINAL_INTEGRATION',spec['id'],'passed',flush=True)


def summarize(a,plan):
    rows=[];streams=defaultdict(set)
    for spec in plan['arms']:
        path=a.folder/spec['id']/'training.json'
        if not path.exists():continue
        r=json.loads(path.read_text());rows.append(dict(arm=spec['id'],epoch=r['epoch'],**r['history'][-1]['scores']))
        for h in r['history']:streams[h['epoch']].add(h['stream_sha256'])
    assert all(len(s)==1 for s in streams.values())
    fresh.write(a.folder/'summary.json',dict(seed=a.seed,rows=rows,HOLD_outcome_access=False,
                complete=len(rows)==len(plan['arms']) and all(r['epoch']==16 for r in rows)))
    print('FINAL_SUMMARY',json.dumps(rows),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=('common','initialize','target','integration','train','summary'))
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,default=123460)
    ap.add_argument('--arm',default='A1');ap.add_argument('--through',type=int,default=1)
    a=ap.parse_args();a.folder=a.out/f's{a.seed}';a.folder.mkdir(parents=True,exist_ok=True)
    plan=json.loads(PLAN.read_text())
    if a.phase=='target':target_stage(a,plan);return
    if a.phase=='summary':summarize(a,plan);return
    env=load_environment()
    idx=torch.randperm(len(env[5]),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor=(idx,prepare(env[4],env[4].roots['fit'][idx]))
    if a.phase=='common':common_stage(a,env,monitor);return
    common=torch.load(a.folder/'common.pt',map_location='cpu',weights_only=True)
    assets=torch.load(a.folder/'assets.pt',map_location='cuda',weights_only=True)
    spec=next(s for s in plan['arms'] if s['id']==a.arm)
    a.armdir=a.folder/a.arm;a.armdir.mkdir(exist_ok=True)
    if a.phase=='initialize':initialize_arm(a,env,monitor,common,assets,spec)
    elif a.phase=='integration':integration(a,env,monitor,common,assets,spec)
    else:
        gate=json.loads((a.armdir/'integration.json').read_text());assert gate['passed'] and gate['code_hash']==code_hash()
        train_stage(a,env,monitor,common,assets,spec)


if __name__=='__main__':main()
