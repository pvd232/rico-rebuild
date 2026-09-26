"""Matched no-AlphaGenome joint-training comparisons and read-only diagnostics.

The student uses the late four-layer raw-prior graph. Teacher bags, supervision,
initial states and scorer remain fixed across arms. Only teacher update routes,
learning rate and an explicitly named anchor differ. HOLD never selects an arm.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from rico.experiments import direct_mil_loss_panel as p
from rico.experiments import direct_mil_1500_semantic_sweep as historical

ARMS = (
    dict(name="frozen", lr=0., route="none", anchor=0.),
    dict(name="joint", lr=1e-3, route="both", anchor=0.),
    dict(name="joint_slow", lr=1e-4, route="both", anchor=0.),
    dict(name="joint_anchored", lr=1e-4, route="both", anchor=.2),
    dict(name="joint_response_only", lr=1e-4, route="response", anchor=0.),
    dict(name="teacher_independent", lr=1e-4, route="none", anchor=0.),
)
TRACE_STEPS = (0, 8, 32)


def write(path, value):
    """Publish one finite JSON observation atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def teacher_outputs(teacher, t, mask=None):
    """Encode every FIT bag in bounded chunks, preserving its canonical order."""
    keys, heads=[],[]
    mask=t['mask'] if mask is None else mask
    for start in range(0,len(mask),128):
        rows=slice(start,start+128)
        k,z=teacher(t['identity'][rows],t['bags'][rows],mask[rows])
        keys.append(k); heads.append(z)
    return torch.cat(keys),torch.cat(heads)


def teacher_loss(k, z, t, data, spec):
    """Retain original teacher supervision; donor keys are stop-gradient targets."""
    logits=k@k.detach().T/.10
    logits=logits.masked_fill(torch.eye(len(k),device=k.device,dtype=torch.bool),-torch.inf)
    retrieval=logits.softmax(1)@data['memory']
    direct=z*t['std']+t['mean']
    terms={'head_normalized_MSE':F.mse_loss(z,t['coeff_z']),
           'head_matched_gene_MSE':F.mse_loss(direct@data['decoder_t'].T,t['matched']),
           'teacher_LOO_normalized_MSE':F.mse_loss((retrieval-t['mean'])/t['std'],t['coeff_z']),
           'teacher_LOO_correlation':1-p.base.rowcorr_t(retrieval,data['memory']).mean(),
           'initial_key_anchor':1-F.cosine_similarity(k,t['initial_keys'],dim=1).mean()}
    total=terms['head_normalized_MSE']+terms['head_matched_gene_MSE']+terms['teacher_LOO_normalized_MSE']+.2*terms['teacher_LOO_correlation']+spec['anchor']*terms['initial_key_anchor']
    return total,terms,retrieval,direct


def named_parameters(student,teacher):
    """Disambiguate parameter ownership across the two trainable networks."""
    return [('student/'+n,v) for n,v in student.named_parameters()]+[('teacher/'+n,v) for n,v in teacher.named_parameters()]


def system_gradient(student,teacher,data,t,spec,part='total',cached=None):
    """Restore both the graph-identity and teacher-key/head derivative boundaries.

    Student-to-teacher routes obey the declared stop-gradient policy. Diagnostic
    gene-PD derivatives instead measure the deployed model's full live-key effect.
    This function never updates optimizer state and only FIT supervision trains.
    """
    student.zero_grad(set_to_none=True); teacher.zero_grad(set_to_none=True)
    teacher.eval()
    with torch.no_grad():
        kv,zv=teacher_outputs(teacher,t) if cached is None else cached
    live=spec['lr']>0
    k=kv.detach().requires_grad_(live); z=zv.detach().requires_grad_(live)
    pd=part in ('FIT_PD','TUNE_PD')
    keys=k if live and (spec['route'] in ('both','response') or pd) else k.detach()
    target=k if live and spec['route']=='both' else k.detach()
    current=dict(data,keys=keys,teacher_targets={'fit':target})
    raw={}
    if part!='teacher_supervision':
        weights=p.architecture.LossWeights(1.,.2,1.)
        if part=='student_response': weights=p.architecture.LossWeights(1.,.2,0.)
        if part=='student_alignment': weights=p.architecture.LossWeights(0.,0.,1.)
        raw,_,_=p.architecture._cached_backward(student,current,'late',32,weights,
                split='tune' if part=='TUNE_PD' else 'fit',
                selected_term='global_gene_PD_loss' if pd else None)
    total,terms,_,_=teacher_loss(k,z,t,data,spec)
    if live and part in ('total','teacher_supervision'):
        total.backward()
    if live and (k.grad is not None or z.grad is not None):
        for start in range(0,len(k),128):
            rows=slice(start,start+128)
            key,head=teacher(t['identity'][rows],t['bags'][rows],t['mask'][rows])
            outputs,derivatives=[],[]
            if k.grad is not None: outputs.append(key); derivatives.append(k.grad[rows])
            if z.grad is not None: outputs.append(head); derivatives.append(z.grad[rows])
            torch.autograd.backward(outputs,derivatives)
    grad={n:None if v.grad is None else v.grad.detach().clone() for n,v in named_parameters(student,teacher)}
    if any(v is not None and not bool(torch.isfinite(v).all()) for v in grad.values()):
        raise RuntimeError('Nonfinite joint gradient')
    return grad,{'student':raw,'teacher_total':float(total.detach()),'teacher':{n:float(v.detach()) for n,v in terms.items()}}


def flat(grad, parameters):
    """Use identical named axes, treating absent derivatives as zero for dot products."""
    return torch.cat([(torch.zeros_like(v) if grad[n] is None else grad[n]).reshape(-1) for n,v in parameters])


def geometry(x,y):
    """Return vector norms and cosine, preserving undefined zero-norm cosines."""
    x=x.double(); y=y.double()
    nx=x.norm(); ny=y.norm(); dot=(x*y).sum()
    return {'left_norm':float(nx),'right_norm':float(ny),'dot':float(dot),
            'cosine':float(dot/(nx*ny)) if float(nx*ny)>0 else None}


def trace(student,teacher,data,t,spec,step,folder):
    """Measure objective composition and actual FIT-to-TUNE PD gradient alignment."""
    params=named_parameters(student,teacher)
    with torch.no_grad(): cache=teacher_outputs(teacher,t)
    parts=('student_response','student_alignment','teacher_supervision','total','FIT_PD','TUNE_PD')
    vectors, inventory={}, {n:{'shape':list(v.shape),'scalars':v.numel(),'terms':{}} for n,v in params}
    for part in parts:
        grad,_=system_gradient(student,teacher,data,t,spec,part,cache)
        vectors[part]=flat(grad,params)
        norms=torch.stack([v.new_zeros(()) if grad[n] is None else grad[n].norm() for n,v in params]).cpu().tolist()
        for (n,v),norm in zip(params,norms):
            inventory[n]['terms'][part]={'connected':grad[n] is not None,'norm':norm}
    residual=vectors['total']-vectors['student_response']-vectors['student_alignment']-vectors['teacher_supervision']
    report={'step':step,'scope':'raw full-parameter gradients; TUNE diagnostic only; no optimizer update',
            'composition_max_abs':float(residual.abs().max()),
            'composition_relative_l2':float(residual.norm()/vectors['total'].norm().clamp_min(1e-12)),
            'parameter_inventory':inventory,
            'norms':{n:float(v.norm()) for n,v in vectors.items()},
            'term_vs_TUNE_PD_loss':{n:geometry(v,vectors['TUNE_PD']) for n,v in vectors.items()},
            'FIT_PD_vs_TUNE_PD':geometry(vectors['FIT_PD'],vectors['TUNE_PD']),
            'response_vs_alignment':geometry(vectors['student_response'],vectors['student_alignment'])}
    write(folder/'traces'/f'{step}.json',report)
    print('JOINT_TRACE',spec['name'],step,'fit_tune_cosine',report['FIT_PD_vs_TUNE_PD']['cosine'],flush=True)
    student.zero_grad(set_to_none=True); teacher.zero_grad(set_to_none=True)
    return report


@torch.no_grad()
def teacher_diagnostics(student,teacher,data,t,args,spec):
    """Separate teacher signal quality, moving-key geometry and cell dependence."""
    k,z=teacher_outputs(teacher,t)
    total,terms,retrieval,direct=teacher_loss(k,z,t,data,spec)
    centered=k-k.mean(0,keepdim=True)
    singular=torch.linalg.svdvals(centered)
    variance=singular.square()
    result={'supervision':{n:float(v) for n,v in terms.items()},
            'key_cosine_with_initial':float(F.cosine_similarity(k,t['initial_keys'],dim=1).mean()),
            'key_gram_RMSE':float(((k@k.T-t['initial_keys']@t['initial_keys'].T).square().mean()).sqrt()),
            'key_centered_stable_rank':float(variance.sum()/variance.max().clamp_min(1e-12)),
            'teacher_LOO_coefficient_correlation':float(p.base.rowcorr_t(retrieval,data['memory']).mean()),
            'teacher_head_coefficient_correlation':float(p.base.rowcorr_t(direct,data['memory']).mean())}
    size=min(128,len(k)); mask=t['mask'][:size]; columns=torch.arange(mask.shape[1],device=mask.device)
    half1=mask & (columns[None]%2==0); half2=mask & (columns[None]%2==1)
    missing=(~half1.any(1))|(~half2.any(1))
    half1[missing]=mask[missing]; half2[missing]=mask[missing]
    a,_=teacher(t['identity'][:size],t['bags'][:size],half1)
    b,_=teacher(t['identity'][:size],t['bags'][:size],half2)
    result['half_bag_key_cosine']=float(F.cosine_similarity(a,b,dim=1).mean())
    result['half_bag_probe_rows']=size; result['half_bag_fallback_rows']=int(missing.sum())
    swapped,_=teacher(t['identity'][:size],t['bags'][:size].roll(1,0),mask.roll(1,0))
    result['bag_permutation_key_cosine']=float(F.cosine_similarity(k[:size],swapped,dim=1).mean())
    captured=[]
    def collect(module,inputs,output):
        """Retain cell pooling logits for this fixed read-only probe."""
        captured.append(output.detach())
    hook=teacher.attn_w.register_forward_hook(collect)
    try: teacher(t['identity'][:size],t['bags'][:size],mask)
    finally: hook.remove()
    weights=captured[0].squeeze(-1).masked_fill(~mask,-1e9).softmax(1)
    result['pool_effective_cells']=float((-(weights*weights.clamp_min(1e-30).log()).sum(1)).exp().mean())
    result['pool_max_weight']=float(weights.max(1).values.mean())
    original=dict(data,keys=t['initial_keys'],teacher_targets={'fit':t['initial_keys']})
    metrics,_=p.evaluate(student,original,args,p.architecture.LossWeights())
    result['TUNE_PD_using_original_teacher_bank']=metrics['tune']['gene_PearsonDelta']
    return result


def make_student(data,seed):
    """Reproduce the no-AG pilot's same-shape shared initialization."""
    p.base.seed_all(seed+23)
    template=p.architecture.Model(data['ag_dims'],hidden=128,layers=4).to(data['device'])
    initial=template.state_dict()
    model=p.initialize(data,seed)
    state=model.state_dict()
    for name,value in initial.items():
        if not name.startswith('blocks.') and name in state and state[name].shape==value.shape:
            state[name]=value
    model.load_state_dict(state)
    return model


def make_teacher(payload,device):
    """Restore the exact saved pretrained single-cell teacher parameters."""
    teacher=p.base.PrivilegedTeacher(payload['data']['identity']['fit'].shape[1],128).to(device)
    teacher.load_state_dict(payload['teacher']['state_dict'],strict=True)
    teacher.eval()
    return teacher


def run_arm(data,t,payload,args,spec,seed,root):
    """Train one fixed-budget matched arm and freeze TUNE selection before HOLD."""
    folder=root/f'{seed}_{spec["name"]}'
    folder.mkdir(exist_ok=False)
    args.seed=seed; args.arm='late'
    student=make_student(data,seed); teacher=make_teacher(payload,data['device'])
    sop=torch.optim.AdamW(student.parameters(),lr=.001,weight_decay=.0001,fused=True)
    top=torch.optim.AdamW(teacher.parameters(),lr=spec['lr'],weight_decay=.0001,fused=True) if spec['lr'] else None
    history=[]; best=-float('inf'); selected=0; started=time.monotonic()
    for step in range(args.steps+1):
        update=None
        if step:
            before={n:v.detach().clone() for n,v in named_parameters(student,teacher)}
            grad,raw=system_gradient(student,teacher,data,t,spec)
            sn=float(torch.nn.utils.clip_grad_norm_(student.parameters(),5.))
            tn=float(torch.nn.utils.clip_grad_norm_(teacher.parameters(),5.)) if top else 0.
            sop.step()
            if top: top.step()
            delta={n:(v.detach()-before[n]) for n,v in named_parameters(student,teacher)}
            update={'raw':raw,'student_raw_gradient_norm':sn,'teacher_raw_gradient_norm':tn,
                    'student_clipping':min(1.,5./(sn+1e-6)),'teacher_clipping':min(1.,5./(tn+1e-6)),
                    'student_displacement':float(torch.stack([v.square().sum() for n,v in delta.items() if n.startswith('student/')]).sum().sqrt()),
                    'teacher_displacement':float(torch.stack([v.square().sum() for n,v in delta.items() if n.startswith('teacher/')]).sum().sqrt())}
            del before,grad,delta
        teacher.eval()
        with torch.no_grad(): keys,head=teacher_outputs(teacher,t)
        current=dict(data,keys=keys,teacher_targets={'fit':keys})
        metrics,_=p.evaluate(student,current,args,p.architecture.LossWeights())
        row={'step':step,'metrics':metrics,'optimizer':update,'seconds':time.monotonic()-started,
             'teacher_key_cosine_with_initial':float(F.cosine_similarity(keys,t['initial_keys'],dim=1).mean())}
        if step in TRACE_STEPS:
            row['teacher_diagnostics']=teacher_diagnostics(student,teacher,data,t,args,spec)
        history.append(row); write(folder/'history.json',history)
        if step and metrics['tune']['gene_PearsonDelta']>best:
            best=metrics['tune']['gene_PearsonDelta']; selected=step
            torch.save({'student':student.state_dict(),'teacher':teacher.state_dict(),'step':step,'spec':spec,'seed':seed},folder/'best.pt')
        if step in TRACE_STEPS: trace(student,teacher,data,t,spec,step,folder)
        if step in (0,1,2,4,8,16,32):
            print('JOINT_STEP',seed,spec['name'],step,'TUNE_PD',metrics['tune']['gene_PearsonDelta'],
                  'TUNE_coeff',metrics['tune']['coefficient_row_correlation'],'FIT_PD',metrics['fit']['gene_PearsonDelta'],flush=True)
    torch.save({'student':student.state_dict(),'teacher':teacher.state_dict(),'step':args.steps,'spec':spec,'seed':seed},folder/'terminal.pt')
    write(folder/'selection.json',{'seed':seed,'variant':spec['name'],'step':selected,'TUNE_PD':best,
          'eligible_steps':list(range(1,args.steps+1)),'HOLD_used':False,'source':os.environ.get('GITHUB_SHA')})
    outcomes={}
    for label in ('best','terminal'):
        saved=torch.load(folder/(label+'.pt'),map_location=data['device'],weights_only=False)
        student.load_state_dict(saved['student']); teacher.load_state_dict(saved['teacher'])
        with torch.no_grad(): keys,_=teacher_outputs(teacher,t)
        with np.load(data['scoring'],allow_pickle=False) as truth:
            np.testing.assert_array_equal(truth['perts_hold'].astype(str),data['perts']['hold'])
            hold=torch.as_tensor(np.asarray(truth['global_delta_hold'],np.float32),device=data['device'],dtype=torch.float64)
        current=dict(data,keys=keys,teacher_targets={'fit':keys},truth_tensors=dict(data['truth_tensors'],hold=hold))
        metrics,outputs=p.evaluate(student,current,args,p.architecture.LossWeights(),include_hold=True)
        outcomes[label]={'step':saved['step'],'FIT_PD':metrics['fit']['gene_PearsonDelta'],
                         'TUNE_PD':metrics['tune']['gene_PearsonDelta'],'HOLD_PD':metrics['hold']['gene_PearsonDelta'],
                         'FIT_coefficient_correlation':metrics['fit']['coefficient_row_correlation'],
                         'TUNE_coefficient_correlation':metrics['tune']['coefficient_row_correlation']}
        scores=p.benchmark_rows(outputs['hold']['gene_delta'],hold).cpu().numpy()
        np.savez_compressed(folder/(label+'_hold_scores.npz'),perts=data['perts']['hold'],scores=scores)
        np.savez_compressed(folder/(label+'_predictions.npz'),**{s+'_coefficients':v['coefficients'].cpu().numpy() for s,v in outputs.items()},
                            **{s+'_query':v['student_query'].cpu().numpy() for s,v in outputs.items()},teacher_keys=keys.cpu().numpy())
    result={'seed':seed,'spec':spec,'selected':outcomes['best'],'terminal':outcomes['terminal'],
            'elapsed_seconds':time.monotonic()-started,'parameters_student':sum(v.numel() for v in student.parameters()),
            'parameters_teacher':sum(v.numel() for v in teacher.parameters()),'source':os.environ.get('GITHUB_SHA'),
            'run_id':os.environ.get('GITHUB_RUN_ID'),'verification':'exploratory; diagnostic composition recorded; no independent replay certification',
            'production_promotion':False}
    write(folder/'result.json',result)
    print('JOINT_RESULT',json.dumps(result),flush=True)
    del student,teacher,sop,top,current,outputs
    torch.cuda.empty_cache()
    return result



def replay_historical(payload,args,root):
    """Replay both old update rules using recovered inputs and the saved teacher.

    This retains the old objective/scorer confounds for fidelity, not as a causal
    comparison. Its pretrained checkpoint comes from the later exact-topology
    audit; bitwise reproduction of the earlier unsaved teacher is not claimed.
    """
    d=SimpleNamespace(**payload['data']); features=payload['features']; family=d.identity
    device=torch.device('cuda'); initial=make_teacher(payload,device)
    with torch.no_grad():
        keys=[]
        for start in range(0,len(d.bags_fit),128):
            rows=slice(start,start+128)
            key,_=initial(torch.as_tensor(d.identity['fit'][rows],device=device),torch.as_tensor(d.bags_fit[rows],device=device),torch.as_tensor(d.masks_fit[rows],device=device))
            keys.append(key)
        initial_keys=torch.cat(keys).cpu().numpy()
    ppi={s:features[s][:,64:] for s in features}
    with np.load(args.stack/'ctrl19_holdout.npz',allow_pickle=False) as archive:
        decoder=archive['cluster_decoder']
        ctrl={'fit':archive['ctrl19_fit'],'tune':archive['cluster_probability_tune']@decoder,'hold':archive['cluster_probability_hold']@decoder}
    with np.load(p.base.BASE_ROOT/'global_control_scoring_truth.npz',allow_pickle=False) as archive:
        truth_fit=archive['global_delta_fit'].copy(); truth_tune=archive['global_delta_tune'].copy()
    outcomes=[]
    for spec in (historical.ARMS[0],historical.ARMS[-1]):
        folder=root/('historical_'+spec.name); folder.mkdir(exist_ok=False)
        if spec.joint_teacher:
            trained=historical.train_joint_arm(spec,features,family,initial,d,device=device)
        else:
            trained=historical.train_arm(spec,features,family,initial_keys,d,device=device)
        coeff={s:historical.predict_coeff(trained,s,features,family,initial_keys,device=device) for s in features}
        base_gene={'fit':coeff['fit']@d.decoder.T+d.shift_fit,'tune':coeff['tune']@d.decoder.T+d.shift_tune_pred,'hold':coeff['hold']@d.decoder.T+d.shift_hold_pred}
        step03,corrected=p.base.step03_select(coeff,base_gene,family,ppi,ctrl,truth_fit,truth_tune)
        write(folder/'tune_freeze.json',{'best':trained['best'],'step03':step03,'HOLD_used':False})
        with np.load(p.base.BASE_ROOT/'global_control_scoring_truth.npz',allow_pickle=False) as archive: truth_hold=archive['global_delta_hold'].copy()
        result={'arm':spec.name,'student_best':trained['best'],'Step02_TUNE_PD':float(p.panel.pearson_rows(base_gene['tune'],truth_tune).mean()),
                'Step02_HOLD_PD':float(p.panel.pearson_rows(base_gene['hold'],truth_hold).mean()),
                'Step03_TUNE_PD':step03['tune_PearsonDelta'],
                'Step03_HOLD_PD':float(p.panel.pearson_rows(corrected['hold'],truth_hold).mean()),
                'caveat':'Historical update rule replay with saved audit teacher; not an unfreeze-only ablation'}
        write(folder/'result.json',result); write(folder/'history.json',trained['history'])
        torch.save(trained,folder/'trained.pt')
        outcomes.append(result); write(root/'historical_replay.json',outcomes)
        print('HISTORICAL_REPLAY_RESULT',json.dumps(result),flush=True)
    del initial
    return outcomes


def prepare(args):
    """Load the no-AG pilot stack and recovered FIT-only cell bags once."""
    captured={}; original=p.prior.repair_panel.full_ag
    def capture(options,raw,verification=False):
        """Preserve raw priors before loading the historical initialization template."""
        captured.update(blocks=raw['blocks'],masks=raw['masks'],normalizers=raw['normalizers'])
        return original(options,raw,verification=verification)
    p.prior.repair_panel.full_ag=capture
    try: data=p.prepare(args)
    finally: p.prior.repair_panel.full_ag=original
    data['ag_dims']={n:v.shape[1] for n,v in data['blocks'].items()}
    data.update(blocks=captured['blocks'],masks=captured['masks'])
    np.savez_compressed(args.out/'raw_normalizers.npz',**captured['normalizers'])
    path=p.base.EXP/'joint_teacher_inputs_20260925/inputs.pt'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!='00243d67faf31f6072ddc79ae477fe6358549a30c267b0f69280dc279a9d3486': raise ValueError('Cell/teacher cache changed')
    payload=torch.load(path,map_location='cpu',weights_only=False)
    source=payload['data']; device=data['device']
    np.testing.assert_array_equal(source['perts']['fit'],data['perts']['fit'])
    np.testing.assert_array_equal(source['coeff']['fit'],data['memory'].cpu().numpy())
    t={name:torch.as_tensor(value,device=device) for name,value in {
        'identity':source['identity']['fit'],'bags':source['bags_fit'],'mask':source['masks_fit'],
        'std':source['coefficient_std'],'mean':source['coefficient_mean'],'matched':source['matched_fit']}.items()}
    t['coeff_z']=(data['memory']-t['mean'])/t['std']
    teacher=make_teacher(payload,device)
    with torch.no_grad(): k,_=teacher_outputs(teacher,t)
    error=float((k-torch.as_tensor(payload['expected_keys'],device=device)).abs().max())
    if error>1e-4: raise ValueError(f'Restored teacher/cell basis does not reproduce saved bank: {error}')
    t['initial_keys']=k.detach()
    data['keys']=k.detach(); data['teacher_targets']={'fit':k.detach()}
    policy={'source':os.environ.get('GITHUB_SHA'),'run_id':os.environ.get('GITHUB_RUN_ID'),
            'primary_student':'late four-layer raw gene-family/PPI/GRN/CORUM graph; no AlphaGenome node features',
            'arms':ARMS,'initial_seed':123460,'updates_per_arm':args.steps,'selection':'all completed updates 1..32; maximum TUNE gene PD; earliest tie',
            'student_objective':'coefficient MSE + 0.2 coefficient correlation loss + teacher cosine loss',
            'teacher_objective':'normalized head MSE + decoded matched-gene MSE + normalized LOO MSE + 0.2 LOO correlation loss; LOO donor keys detached',
            'teacher_anchor':'only anchored arm adds 0.2*(1-cosine(key,initial_key))',
            'teacher_gradient_routes':'joint/both: student retrieval and alignment; response: retrieval only; none: teacher supervision only',
            'optimizer':'Separate AdamW optimizers, student lr=.001, teacher lr in arm; WD=.0001; clip each network at 5',
            'trace_steps':TRACE_STEPS,'confirmation':'baseline+best candidate on seed 123461 only if selected TUNE gain >= .003',
            'input_cache_sha256':digest,'teacher_source_sha256':payload['teacher_sha256'],
            'teacher_initial_key_max_abs_error':error,'bags_shape':list(t['bags'].shape),
            'observed_cells_in_bags':int(t['mask'].sum()),'teacher_TUNE_targets':'unavailable; never fabricated',
            'limitations':'FIT controls and teacher Family64 are in-sample; fixed bags capped at 192 cells; one initial seed; historical replay has objective/scorer confounds; no production promotion',
            'diagnostics':'full parameter term gradients, composition, FIT/TUNE metric alignment, key drift, half-bag stability, bag permutation, pooling entropy, original-bank counterfactual',
            'inputs':data['hashes'],'production_promotion':False}
    write(args.out/'policy.json',policy); write(args.out/'historical_original_summary.json',payload['historical_summary'])
    print('JOINT_PREPARED',error,'cells',int(t['mask'].sum()),flush=True)
    return data,t,payload


def main():
    """Run the registered broad comparison and conditionally confirm a TUNE gain."""
    args=p.arguments(); args.out.mkdir(parents=True,exist_ok=False); root=args.out
    torch.backends.mha.set_fastpath_enabled(False)
    data,t,payload=prepare(args)
    replay_historical(payload,args,root)
    results=[]
    for spec in ARMS:
        results.append(run_arm(data,t,payload,args,spec,123460,root))
        write(root/'results.json',results)
    baseline=results[0]; winner=max(results[1:],key=lambda r:r['selected']['TUNE_PD'])
    effect=winner['selected']['TUNE_PD']-baseline['selected']['TUNE_PD']
    decision={'candidate':winner['spec']['name'],'TUNE_effect':effect,'threshold':.003,
              'confirmation_required':effect>=.003,'HOLD_used_for_decision':False,'production_promotion':False}
    write(root/'decision.json',decision)
    if effect>=.003:
        for spec in (ARMS[0],winner['spec']):
            results.append(run_arm(data,t,payload,args,spec,123461,root)); write(root/'results.json',results)
        decision['second_seed_TUNE_effect']=results[-1]['selected']['TUNE_PD']-results[-2]['selected']['TUNE_PD']
        decision['confirmed']=decision['second_seed_TUNE_effect']>=.003
        write(root/'decision.json',decision)
    print('JOINT_DONE',json.dumps(decision),flush=True)


if __name__=='__main__':
    main()
