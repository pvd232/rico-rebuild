"""Sequential descriptor cross-fitting, mapping capacity and training-budget tests.

Every fitted descriptor transform excludes its query fold. Fold-wide node and
 donor descriptors avoid returning a query label through another node. Frozen
teacher keys, outcome/control definitions and additive correction are conditional
inputs, not an end-to-end cross-fitted claim. No AlphaGenome node features train.
"""
from __future__ import annotations
import hashlib
import json
import os
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools import joint_teacher_panel as joint
from rico.domain.ctrl19_holdout import _DistributionMLP, Ctrl19HoldoutConfig

p = joint.p
SEED = 123460
FOLD_SEED = 20260926
INITIAL_STEPS = 32
FINAL_STEPS = 128


def write(path, value):
    """Persist a finite observation without overwriting a partial JSON file."""
    joint.write(path, value)


def response_descriptor(raw, target, train, widths):
    """Fit preprocessing, rank-64 target projection, grouped ridge and output scale.

    Return all-node predictions in the fixed 210D coefficient coordinate system.
    Reconstructing fold-local rank-64 predictions in this common space avoids
    aligning latent axes using held-out labels. This is a controlled Family210
    rebuild, not a numerical replay of the historical Family64 descriptor.
    """
    parts = []
    stats = {}
    for name, width in widths.items():
        value = raw[name].double()
        fit = value[train]
        mean = fit.mean(0)
        std = fit.std(0, correction=0)
        floor = torch.sqrt(torch.mean(std.square())) * .01
        std = std.clamp_min(max(float(floor), 1e-6))
        scaled = (value - mean) / std
        penalty = 1e5 * (.125 if name == 'ppi_spectral' else 1.)
        parts.append(scaled / penalty**.5)
        stats[name] = {'training_rows': len(train), 'width': width,
                       'std_floor': max(float(floor), 1e-6)}
    x = torch.cat(parts, 1)
    xm = x[train].mean(0)
    x = x-xm
    fit = x[train]
    y = target[train].double()
    ym = y.mean(0)
    u, singular, vh = torch.linalg.svd(y-ym, full_matrices=False)
    basis = vh[:64].T
    projected = (y-ym)@basis
    kernel = fit@fit.T
    alpha = torch.linalg.solve(kernel+torch.eye(len(train),device=x.device,dtype=x.dtype), projected)
    prediction = ((x@fit.T)@alpha)@basis.T + ym
    mean = prediction[train].mean(0)
    scale = prediction[train].std(0, correction=0).clamp_min(1e-6)
    descriptor = ((prediction-mean)/scale).float()
    stats['target_projection'] = {'rank': 64, 'coordinate_output':210,
                                  'fit_rows':len(train), 'training_singular_values':singular[:5].tolist()}
    return descriptor, prediction.float(), stats


def train_controls(descriptor, targets, train, seed):
    """Fit a control-distribution predictor using only the same outer training rows.

    Control-cluster definitions are frozen outcomes. There is no TUNE selection
    of epochs or use of held-fold response/control labels in this fitting call.
    """
    torch.manual_seed(seed)
    cfg = Ctrl19HoldoutConfig(device='cuda',seed=seed,epochs=400)
    model = _DistributionMLP(descriptor.shape[1], cfg).to(descriptor.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001, fused=True)
    x = 1.4*descriptor[train]
    y = targets[train]
    for step in range(400):
        model.train(); optimizer.zero_grad(set_to_none=True)
        loss = F.kl_div(model(x).log_softmax(1), y, reduction='batchmean')
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite control loss')
        loss.backward(); optimizer.step()
    model.eval()
    with torch.no_grad(): probabilities = model(1.4*descriptor).softmax(1)
    return probabilities, {'epochs':400, 'last_training_KL':float(loss), 'training_rows':len(train)}


def to_nodes(value, node_order):
    """Reindex canonical FIT/TUNE/HOLD concatenation onto the graph node axis."""
    result = torch.empty_like(value)
    result[node_order] = value
    return result


def build_regimes(data, payload, args):
    """Build in-sample and whole-fold descriptor/control contexts before fitting students."""
    root = p.base.EXP/'three_tests_inputs_20260926'
    receipt = json.loads((root/'receipt.json').read_text())
    digest = hashlib.sha256((root/'raw.npz').read_bytes()).hexdigest()
    if digest != receipt['sha256']: raise ValueError('Raw input cache changed')
    widths = receipt['widths']
    with np.load(root/'raw.npz',allow_pickle=False) as z:
        for split in ('fit','tune','hold'):
            np.testing.assert_array_equal(z['perts_'+split],data['perts'][split])
        raw = {n:torch.as_tensor(z[n],device='cuda') for n in widths}
        controls_target = torch.as_tensor(z['control_target_fit'],device='cuda')
    n = len(data['memory']); node_order = torch.cat([data['indices'][s] for s in ('fit','tune','hold')])
    original = torch.as_tensor(np.concatenate([payload['features'][s] for s in ('fit','tune','hold')]),device='cuda')
    ppi = original[:,64:]
    generator = np.random.default_rng(FOLD_SEED)
    folds = np.empty(n,np.int64)
    folds[generator.permutation(n)] = np.arange(n)%5
    write(args.out/'fold_assignment.json', {'seed':FOLD_SEED,'perturbations':data['perts']['fit'].tolist(), 'fold':folds.tolist()})
    allrows = torch.arange(n,device='cuda')
    regimes = []
    audit = {'scope':'New descriptor preprocessing, response target truncation, regression, output scaling and control network refitted per outer fold. Teacher, outcome/control definitions, raw graph features and correction frozen.',
             'feature_change':'Reconstruct rank-64 predictions in 210 coefficient axes to avoid fold-SVD alignment leakage. Both reconstructed in-sample and OOF baselines use these 210 descriptors; not exact Family64 parity.',
             'control_training':'Outer-fold in-sample descriptor training; held query labels excluded from the entire feature chain. Not inner-cross-fitted control training.',
             'source':receipt, 'contexts':[]}
    for fold in [-1,0,1,2,3,4]:
        train = allrows if fold == -1 else torch.as_tensor(np.flatnonzero(folds!=fold),device='cuda')
        held = allrows if fold == -1 else torch.as_tensor(np.flatnonzero(folds==fold),device='cuda')
        started = time.monotonic()
        descriptor,prediction,stats = response_descriptor(raw,data['memory'],train,widths)
        controls,cstat = train_controls(descriptor,controls_target,train,SEED+77)
        current = dict(data, controls=to_nodes(controls,node_order))
        current['legacy_input'] = to_nodes(torch.cat((descriptor,ppi,controls),1),node_order)
        current['legacy_identity'] = to_nodes(descriptor,node_order)
        current['query_fit_rows'] = held
        regimes.append(current)
        errors = {}
        for label,rows in [('train',train),('validation',held)]:
            errors[label] = {'coefficient_MSE':float(F.mse_loss(prediction[rows],data['memory'][rows])),
                'coefficient_correlation':float(p.base.rowcorr_t(prediction[rows],data['memory'][rows]).mean()),
                'control_KL':float(F.kl_div(controls[rows].clamp_min(1e-12).log(),controls_target[rows],reduction='batchmean')),
                'descriptor_RMS':float(descriptor[rows].square().mean().sqrt())}
        record={'fold':fold,'train_rows':len(train),'held_rows':len(held),'normalization':stats,'control':cstat,'errors':errors,'seconds':time.monotonic()-started}
        audit['contexts'].append(record); write(args.out/'crossfit_audit.json',audit)
        torch.save({'descriptor':descriptor.cpu(),'controls':controls.cpu(),'query_rows':held.cpu(),'train_rows':train.cpu()},args.out/f'features_fold_{fold}.pt')
        print('FOLD_READY',fold,json.dumps(errors),flush=True)
    original_context = dict(data,legacy_input=to_nodes(torch.cat((original,data['controls'][node_order]),1),node_order),
                            legacy_identity=to_nodes(original[:,:64],node_order),query_fit_rows=allrows)
    return {'original':([original_context],original_context), 'rebuilt_in':([regimes[0]],regimes[0]), 'rebuilt_oof':(regimes[1:],regimes[0])},audit


class SmallMapping(p.architecture.Model):
    """A narrow per-modality mapping with the same query head and no graph propagation."""
    def __init__(self, dims, rank):
        super().__init__(dims,hidden=128,layers=0)
        self.blocks = nn.ModuleDict({n:nn.Sequential(nn.Linear(w,rank),nn.GELU(),nn.LayerNorm(rank)) for n,w in dims.items()})
        self.fusion = nn.Sequential(nn.Linear((rank+1)*len(dims),128),nn.GELU(),nn.LayerNorm(128))


def create_model(kind,data,seed):
    """Use the prior graph initialization or deterministic K1/narrow alternatives."""
    if kind in ('graph','node_only'):
        model=joint.make_student(data,seed)
        if kind=='node_only': model.layers=nn.ModuleList()
        return model
    p.base.seed_all(seed+23)
    if kind=='legacy':
        return joint.historical.MultiPrototypeStudent(data['legacy_input'].shape[1],1).to('cuda')
    if kind=='small8':
        model = SmallMapping({n:v.shape[1] for n,v in data['blocks'].items()},8).to('cuda')
        reference=joint.make_student(data,seed).state_dict(); state=model.state_dict()
        for name,value in reference.items():
            if not name.startswith(('blocks.','fusion.','layers.')) and name in state and state[name].shape==value.shape:
                state[name]=value
        model.load_state_dict(state)
        return model
    raise ValueError(kind)


def embeddings(model,kind,data):
    """Evaluate late readout without allocating the identically-zero off-target changes."""
    if kind=='legacy':
        return data['legacy_identity'],model(data['legacy_input'])
    context=model.context(data['blocks'],data['masks'],data['edges'])
    initial,basal_nodes=context[:2]
    injection=model.intervention(torch.cat((initial,data['controls']),1))
    basal=model.read_node(basal_nodes)+model.read_control(data['controls'])
    changed=basal+F.linear(injection,model.read_node.weight,None)
    z=model.read_output(F.gelu(changed)-F.gelu(basal))
    z=F.layer_norm(z,(model.hidden,),model.identity_scale,None)
    return z,model.query(z,data['controls'])


def loss_and_prediction(model,kind,data,split,local=None):
    """Use all FIT donors and the same loss; apply diagonal exclusion for FIT queries."""
    identity,query=embeddings(model,kind,data)
    fit=data['indices']['fit']; selected=data['indices'][split]
    if local is not None: selected=selected[local]
    logits=F.normalize(query[selected],dim=1)@data['keys'].T/.20
    logits=logits+4*(F.normalize(identity[selected],dim=1)@F.normalize(identity[fit],dim=1).T)
    if split=='fit':
        ids=torch.arange(len(fit),device='cuda') if local is None else local
        logits=logits.masked_fill(F.one_hot(ids,len(fit)).bool(),-torch.inf)
    weights=logits.softmax(1); prediction=weights@data['memory']
    terms={}; total=prediction.new_zeros(())
    if split!='hold':
        target=data['targets'][split] if local is None else data['targets'][split][local]
        terms['coefficient_MSE']=F.mse_loss(prediction,target)
        terms['coefficient_correlation_loss']=1-p.base.rowcorr_t(prediction,target).mean()
        total=terms['coefficient_MSE']+.2*terms['coefficient_correlation_loss']
        if split=='fit':
            keys=data['keys'] if local is None else data['keys'][local]
            terms['teacher_alignment']=1-F.cosine_similarity(query[selected],keys,dim=1).mean()
            total=total+terms['teacher_alignment']
    return total,terms,prediction,weights


def apply_step(model,kind,contexts,optimizer,n):
    """Accumulate query-fold-weighted derivatives before one optimizer update."""
    model.train(); optimizer.zero_grad(set_to_none=True)
    raw={}; loss_value=0.
    for context in contexts:
        rows=context['query_fit_rows']; factor=len(rows)/n
        loss,terms,_,_=loss_and_prediction(model,kind,context,'fit',rows)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite student loss')
        (factor*loss).backward(); loss_value+=factor*float(loss.detach())
        for name,v in terms.items(): raw[name]=raw.get(name,0.)+factor*float(v.detach())
    norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True))
    optimizer.step()
    return dict(loss=loss_value,terms=raw,gradient_norm=norm,clip=min(1.,5./(norm+1e-6)))


@torch.no_grad()
def evaluate(model,kind,contexts,inference):
    """Report FIT under its actual training contexts and TUNE under full-fit inference."""
    model.eval(); n=len(inference['memory'])
    prediction=torch.empty_like(inference['memory']); raw={}
    for context in contexts:
        rows=context['query_fit_rows']
        total,terms,value,_=loss_and_prediction(model,kind,context,'fit',rows)
        prediction[rows]=value
        for name,v in dict(terms,total=total).items(): raw[name]=raw.get(name,0.)+len(rows)/n*float(v)
    result={}
    for split in ('fit','tune'):
        if split=='tune':
            _,terms,prediction,_=loss_and_prediction(model,kind,inference,split)
            terms={n:float(v) for n,v in terms.items()}
        else: terms=raw
        gene=prediction@inference['decoder_t'].T+inference['shift_tensors'][split]
        result[split]={'gene_PD':float(p.benchmark_rows(gene,inference['truth_tensors'][split]).mean()),
                       'coefficient_correlation':float(p.base.rowcorr_t(prediction,inference['targets'][split]).mean()),
                       'loss_terms':terms}
    return result


def gradient_diagnostic(model,kind,contexts,inference):
    """Compare actual FIT and TUNE metric gradients; leave no diagnostic gradients applied."""
    model.eval(); n=len(inference['memory']); vectors={}
    for part in ('training_loss','FIT_PD_loss','TUNE_PD_loss'):
        model.zero_grad(set_to_none=True)
        use=[inference] if part=='TUNE_PD_loss' else contexts
        for context in use:
            split='tune' if part=='TUNE_PD_loss' else 'fit'
            rows=None if split=='tune' else context['query_fit_rows']
            total,_,prediction,_=loss_and_prediction(model,kind,context,split,rows)
            if part!='training_loss':
                shift=inference['shift_tensors'][split]
                truth=inference['truth_tensors'][split]
                if rows is not None: shift=shift[rows]; truth=truth[rows]
                total=1-p.benchmark_rows(prediction@inference['decoder_t'].T+shift,truth).mean()
            factor=1. if split=='tune' else len(rows)/n
            (factor*total).backward()
        vectors[part]=torch.cat([(v.grad if v.grad is not None else torch.zeros_like(v)).flatten() for v in model.parameters()]).detach().double()
    result={'norms':{k:float(v.norm()) for k,v in vectors.items()},'same_parameter_axes':True,
            'FIT_PD_vs_TUNE_PD':joint.geometry(vectors['FIT_PD_loss'],vectors['TUNE_PD_loss']),
            'training_loss_vs_TUNE_PD':joint.geometry(vectors['training_loss'],vectors['TUNE_PD_loss'])}
    model.zero_grad(set_to_none=True)
    return result


@torch.no_grad()
def hold_score(model,kind,inference,folder,label):
    """Score only after the selection record exists; no HOLD result drives decisions."""
    if not (folder/'selection.json').exists(): raise RuntimeError('No frozen TUNE selection')
    with np.load(inference['scoring'],allow_pickle=False) as z:
        np.testing.assert_array_equal(z['perts_hold'].astype(str),inference['perts']['hold'])
        truth=torch.as_tensor(z['global_delta_hold'],dtype=torch.float64,device='cuda')
    model.eval()
    _,_,prediction,weights=loss_and_prediction(model,kind,inference,'hold')
    gene=prediction@inference['decoder_t'].T+inference['shift_tensors']['hold']
    scores=p.benchmark_rows(gene,truth)
    np.savez_compressed(folder/(label+'_hold_scores.npz'),scores=scores.cpu().numpy(),perts=inference['perts']['hold'])
    return {'HOLD_gene_PD':float(scores.mean()),'effective_donors':float((-(weights*weights.clamp_min(1e-30).log()).sum(1)).exp().mean())}


def run_fit(name,kind,regime,regimes,args,root,until=32,resume=None):
    """Run a fixed full-FIT budget; resumptions restore optimizer and random state."""
    contexts,inference=regimes[regime]; n=len(inference['memory'])
    folder=root/name
    folder.mkdir(exist_ok=resume is not None)
    model=create_model(kind,inference,SEED)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=True)
    history=[]; best=-float('inf'); selected=0; start=0
    if resume is not None:
        state=torch.load(resume/'terminal.pt',map_location='cuda',weights_only=False)
        if state['kind']!=kind or state['regime']!=regime: raise ValueError('Resume configuration changed')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu_rng'].cpu()); torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
        history=state['history']; start=state['step']; best=state['best_score']; selected=state['selected']
        oldbest=torch.load(resume/'best.pt',map_location='cpu',weights_only=False)
        torch.save(oldbest,folder/'best.pt')
    started=time.monotonic()
    for step in range(start,until+1):
        if resume is not None and step==start: continue
        update=None if step==0 else apply_step(model,kind,contexts,optimizer,n)
        metrics=evaluate(model,kind,contexts,inference)
        row={'step':step,'metrics':metrics,'optimizer':update,'elapsed_seconds':time.monotonic()-started,
             'run_id':os.environ.get('GITHUB_RUN_ID')}
        history.append(row)
        if step and metrics['tune']['gene_PD']>best:
            best=metrics['tune']['gene_PD']; selected=step
            torch.save({'model':model.state_dict(),'step':step,'kind':kind,'regime':regime},folder/'best.pt')
        if step in (0,32,128):
            write(folder/f'gradient_{step}.json',gradient_diagnostic(model,kind,contexts,inference))
        write(folder/'history.json',history)
        if step in (0,1,8,16,32,64,96,128):
            print('THREE_STEP',name,step,'FIT',metrics['fit']['gene_PD'],'TUNE',metrics['tune']['gene_PD'],flush=True)
    torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':until,'kind':kind,'regime':regime,
                'history':history,'best_score':best,'selected':selected,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},folder/'terminal.pt')
    write(folder/'selection.json',{'selected_step':selected,'TUNE_gene_PD':best,'eligible_steps':list(range(1,until+1)),
          'HOLD_used':False,'teacher':'frozen','kind':kind,'regime':regime})
    terminal_hold=hold_score(model,kind,inference,folder,'terminal')
    saved=torch.load(folder/'best.pt',map_location='cuda',weights_only=False); model.load_state_dict(saved['model'])
    best_hold=hold_score(model,kind,inference,folder,'best')
    result={'name':name,'kind':kind,'regime':regime,'seed':SEED,'updates':until,'selected_step':selected,
            'TUNE_gene_PD':best,**best_hold,'terminal_TUNE_gene_PD':history[-1]['metrics']['tune']['gene_PD'],
            'terminal_HOLD_gene_PD':terminal_hold['HOLD_gene_PD'],'parameters':sum(v.numel() for v in model.parameters()),
            'elapsed_seconds':time.monotonic()-started,'resumed_from':str(resume) if resume else None,
            'scope':'Single-seed exploratory comparison; no production promotion'}
    write(folder/'result.json',result)
    print('THREE_RESULT',json.dumps(result),flush=True)
    del model,optimizer
    torch.cuda.empty_cache()
    return result


def main():
    """Execute the three requested tests sequentially without HOLD-driven choices."""
    args=p.arguments(); args.out.mkdir(parents=True,exist_ok=False); root=args.out; args.arm='late'
    torch.backends.mha.set_fastpath_enabled(False)
    data,t,payload=joint.prepare(args)
    (root/'policy.json').rename(root/'input_preparation.json')
    policy={'source':os.environ.get('GITHUB_SHA'),'run_id':os.environ.get('GITHUB_RUN_ID'),
            'test_order':['whole-fold feature contexts','small mapping versus graph','continue selected candidate and original graph'],
            'initial_updates':32,'extended_updates':128,'seed':SEED,'folds':5,'fold_seed':FOLD_SEED,
            'held_constant':'Frozen teacher, response/control target definitions, donor response memory, scorer, additive correction, raw graph node covariates',
            'descriptor_rebuild':'Fold-local normalized grouped ridge with fold-local rank64 outcome projection; output reconstructed in fixed210 axes rather than globally aligned Family64. Rebuilt in-sample controls isolate this representation change.',
            'legacy_rebuild':'K1 topology retained; input width386 (210 response descriptor+112 PPI+64 control), original width240. Historical0.575 is not a matched budget reference.',
            'anti_leakage':'All node/control/donor descriptors for a training query come from its own excluded-fold model. Non-query labels inside frozen teacher still exist; no end-to-end crossfit claim.',
            'extension':'All initial fits save Adam state. Continue best OOF candidate by TUNE and original graph from32 to128, no optimizer restart.',
            'selection':'Every completed update after0 eligible; higher TUNE genePD only; earlier exact ties. HOLD never selects model/regime/budget.',
            'validation':'Focused fold-label and vectorized-readout checks; not full independent verification suite',
            'production_promotion':False}
    write(root/'policy.json',policy)
    # A forward comparison guards the optimized local late-readout expression.
    probe=joint.make_student(data,SEED).eval()
    with torch.no_grad():
        z,_=embeddings(probe,'graph',data)
        context=probe.context(data['blocks'],data['masks'],data['edges'])
        rows=data['indices']['fit'][:16]
        reference=probe.encode(context,data['edges'],data['controls'],rows,'late')
        error=float((z[rows]-reference).abs().max())
    write(root/'local_readout_check.json',{'maximum_absolute_error':error,'tolerance':1e-5,'rows':16})
    if error>1e-5: raise ValueError('Vectorized late readout changed values')
    del probe,context
    # Deliberately change held-out target rows; all fitted descriptor bytes must stay identical.
    rng=torch.Generator(device='cuda'); rng.manual_seed(20260926)
    toy={'gene_family':torch.randn(90,16,device='cuda',generator=rng)}
    target=torch.randn(90,210,device='cuda',generator=rng); train=torch.arange(75,device='cuda')
    before=response_descriptor(toy,target,train,{'gene_family':16})[0]
    altered=target.clone(); altered[75:]=12345.
    after=response_descriptor(toy,altered,train,{'gene_family':16})[0]
    error=float((before-after).abs().max())
    write(root/'held_target_exclusion_check.json',{'max_descriptor_change':error,'changed_rows':15,'passed':error==0.})
    if error!=0.: raise RuntimeError('Held label affected fitted descriptor')
    regimes,audit=build_regimes(data,payload,args)
    results=[]
    for kind in ('legacy','graph'):
        for regime in ('original','rebuilt_in','rebuilt_oof'):
            name='test1_'+kind+'_'+regime
            results.append(run_fit(name,kind,regime,regimes,args,root))
            write(root/'results.json',results)
    write(root/'test1_complete.json',{'rows':results,'HOLD_used_for_selection':False})
    for kind in ('node_only','small8'):
        name='test2_'+kind+'_rebuilt_oof'
        results.append(run_fit(name,kind,'rebuilt_oof',regimes,args,root))
        write(root/'results.json',results)
    candidates=[r for r in results if r['regime']=='rebuilt_oof']
    winner=max(candidates,key=lambda r:r['TUNE_gene_PD'])
    write(root/'test2_selection.json',{'candidates':[{k:r[k] for k in ('name','kind','TUNE_gene_PD')} for r in candidates],
          'selected':winner['name'],'HOLD_used_for_selection':False,'maximum_extended_updates':128})
    extension=[winner,next(r for r in results if r['name']=='test1_graph_original')]
    for reference in extension:
        name='test3_'+reference['kind']+'_'+reference['regime']
        results.append(run_fit(name,reference['kind'],reference['regime'],regimes,args,root,until=128,resume=root/reference['name']))
        write(root/'results.json',results)
    write(root/'completion.json',{'tests_completed':[1,2,3],'new_initializations':8,'true_resumes':2,'production_promotion':False})
    print('THREE_DONE',json.dumps(results),flush=True)


if __name__=='__main__':
    main()
