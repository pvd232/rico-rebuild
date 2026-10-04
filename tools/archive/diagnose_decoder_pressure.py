"""90-second saved-checkpoint audit of response gains and training conditions."""
import argparse
import copy
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from check_shared_mechanism_decoder import j, rg, evaluate, mechanisms, MechanismActivity, SharedMechanismDecoder
from probe_joint_process_activity import prepare, PreparedEpisodes, sha
from rico.domain.regulatory_response_graph import RegulatoryEpisodes
from rico.domain.resident_regulatory_graph import ResidentRegulatoryEpisodes
from rico.domain.archive.shared_mechanism_decoder import SignedActivitySharedDecoder
from rico.domain.ag_context_route import configure_ag_route


def load_environment(a, training_file='full_training.json', truth_splits=None):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False)
    j.stage.d.PRESERVE_QUERY_CORE=True
    j.c.base.seed_all(123460)
    training=json.loads((a.run/training_file).read_text())
    graph=dict(np.load(a.graph_run/'mechanism_graph.npz',allow_pickle=False))
    assert sha(a.graph_run/'mechanism_graph.npz')==training['graph_sha256']
    ctx,_,fit,ep,keys,shift,refs=j.context(j.ASSETS)
    feature=a.regulatory_assets/'regulatory_features.npz'
    assert sha(feature)=='77bccc5cabf62c6cf743988a0eb857c0983a9c94760f42e0f2dd0355cf8e9ff7'
    data=dict(np.load(feature,allow_pickle=False))
    for k in ('profiles','element_profiles','measured','edge_features','availability','occupancy_profiles','context_occupancy_profiles','region_log_length'):
        data[k]=torch.as_tensor(data[k],device='cuda')
    ep=ResidentRegulatoryEpisodes.from_episode(RegulatoryEpisodes(ep,data),64)
    ctx=dict(ctx,graph=ep.fixed_descriptors,input_references=refs)
    ctx['decoder']=torch.as_tensor(ctx['decoder'],device='cuda')
    shift={s:torch.as_tensor(v,device='cuda') for s,v in shift.items()}
    truth={};offsets={};offset=0
    for s in j.x.SPLITS:
        np.testing.assert_array_equal(graph['perturbations'][graph['splits']==s],ctx['perts'][s])
        offsets[s]=offset;offset+=len(ctx['perts'][s])
        if truth_splits is not None and s not in truth_splits:continue
        t=j.c.load(j.r.SOURCE/'truth'/f'{s}.npz')
        np.testing.assert_array_equal(t['perts'],ctx['perts'][s])
        truth[s]=torch.as_tensor(t['historical'],device='cuda')
    return training,graph,ctx,fit,ep,keys,shift,truth,offsets


def load_model(a,env,label='real',checkpoint_suffix='_full'):
    training,graph,ctx,fit,ep,*_=env
    path=a.run/(label+checkpoint_suffix+'.pt')
    assert sha(path)==training['arms'][label]['checkpoint_sha256']
    saved=torch.load(path,map_location='cuda',weights_only=True)
    model,cfg=rg.model_for(123460,'regulatory',fit,ep,64,architecture='typed',distillation_weight=1.,initial_regulatory_share=.05,execution='resident')
    if 'ag_route' in saved:
        configure_ag_route(model.core,saved['ag_route'],saved.get('context_cap',.1))
    if 'core_active' in saved:model.core.active=saved['core_active']
    model.activity=MechanismActivity(graph)
    decoder=SignedActivitySharedDecoder if saved.get('decoder_mode')=='signed_activity_unit_directions' else SharedMechanismDecoder
    model.shared_decoder=decoder(ctx['decoder'],len(model.activity.outputs))
    model.load_state_dict(saved['state_dict'],strict=True)
    model.activity.enabled=saved['activity_enabled'];model.activity.shuffled=saved['activity_shuffled']
    return model,cfg,saved


def factor_gains(head):
    wp,wm=head.output.weight.chunk(2,-1)
    return ((.5*(wp-wm)@head.input.weight).flatten()*head.output_scale)[:head.basis.shape[1]]*head.factor_scale


def coefficient_query(model,ctx,ep,keys,idx,hidden=None,noise=0.):
    features=ctx['student_features']['fit'];identity=features[idx]
    if noise:
        delta=torch.randn(identity[:,:64].shape,device='cuda',generator=torch.Generator(device='cuda').manual_seed(71551))*features[:,:64].std(0,unbiased=False)*noise
        identity=torch.cat((identity[:,:64]+delta,identity[:,64:]),1)
    desc=prepare(ep,ep.roots['fit'][idx],hidden)
    query=model.query(identity,desc)
    old=model.log_temperature.detach().clone()
    with torch.no_grad():model.log_temperature.add_(np.log(j.a.POLICY['temperature_multiplier']))
    try:coeff,weights=model.retrieve(query,identity,features,keys,ctx['memory'],idx,hidden)
    finally:
        with torch.no_grad():model.log_temperature.copy_(old)
    return coeff,weights


def pressure(head,coeff,activity,shift,target,reliability=1.):
    with torch.no_grad():
        pred=head(coeff,activity);g=factor_gains(head);linear=2*(coeff*g)@head.basis.T
        restore=2*(coeff*(1-g))@head.basis.T
        shape=2*(coeff*(g.median()-g))@head.basis.T
        base=2*coeff@head.basis.T
    result={}
    for name,current,direction in [('linear_gain',pred+shift,linear),('restore_all_gains',pred+shift,restore),('flatten_gains_at_fixed_median',pred+shift,shape),('inherited_gain_with_shift',base+shift,base),('inherited_gain_without_shift',base,base)]:
        alpha=coeff.new_zeros((),requires_grad=True)
        loss=(reliability*(1-j.r.row_pd(current+alpha*direction,target))).mean()
        derivative=torch.autograd.grad(loss,alpha)[0]
        eps=.002
        with torch.no_grad():
            finite=((reliability*(1-j.r.row_pd(current+eps*direction,target))).mean()-(reliability*(1-j.r.row_pd(current-eps*direction,target))).mean())/(2*eps)
        result[name]=dict(loss=float(loss.detach()),derivative=float(derivative),finite_difference=float(finite),descent_direction='decrease' if derivative>0 else 'increase')
    return result


def main():
    p=argparse.ArgumentParser()
    for k in ('run','graph-run','regulatory-assets','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    env=load_environment(a);training,graph,ctx,fit,ep,keys,shift,truth,offsets=env
    model,cfg,saved=load_model(a,env);model.eval()
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor=(idx,prepare(ep,ep.roots['fit'][idx]))
    result=dict(status='in_progress',execution={k:os.environ.get(k) for k in ('GITHUB_SHA','GITHUB_RUN_ID')},checkpoint_sha256=training['arms']['real']['checkpoint_sha256'],config=cfg,
        protocol='Fixed checkpoint; FIT-only gradient/optimizer probes. TUNE/HOLD gain curves descriptive only, no gain selection. FIT donor masking does not undo previous training on these identities.')
    def write():
        (a.out/'pressure.json').write_text(json.dumps(result,indent=2)+'\n')
        print('PRESSURE_PROGRESS',json.dumps({k:v for k,v in result.items() if k not in ('config','curves')}),flush=True)
    result['parity']={name:float((left-right).abs().max()) for name,left,right in (
        ('FIT_target',fit['global_truth'],truth['fit']),('decoder',fit['decoder'],ctx['decoder']),('donor_memory',fit['memory'],ctx['memory']))}
    assert max(result['parity'].values())<1e-6
    reference,_=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
    assert max(abs(reference[k]-training['arms']['real']['after'][k]) for k in reference)<3e-7
    result['reference']=reference;write()
    hidden=j.r.hide_for(ep,idx,torch.Generator(device='cuda').manual_seed(130901),cfg)
    with torch.no_grad():activity=mechanisms(model,idx)
    result['conditions']={}
    for name,mask,noise in [('clean_LOO',None,0.),('clean_hidden',hidden,0.),('noisy_LOO',None,cfg.get('family_noise',0.)),('noisy_hidden',hidden,cfg.get('family_noise',0.))]:
        with torch.no_grad():coeff,_=coefficient_query(model,ctx,ep,keys,idx,mask,noise)
        result['conditions'][name]={'unweighted':pressure(model.shared_decoder,coeff,activity,shift['fit'][idx],truth['fit'][idx]),'weighted':pressure(model.shared_decoder,coeff,activity,shift['fit'][idx],truth['fit'][idx],j.r.weights_for(fit,cfg,idx))}
    write()
    # Check the actual wrapper's noiseless prediction and temperature transform.
    with torch.no_grad():
        prepared=PreparedEpisodes(ep,[(idx,hidden)])
        _,parts,_,weights=j.r.objective(model,ctx,fit,keys,idx,prepared,hidden,cfg)
        weights=weights.pow(1./j.a.POLICY['temperature_multiplier']);weights/=weights.sum(1,keepdim=True)
        coeff,direct=coefficient_query(model,ctx,ep,keys,idx,hidden)
        result['parity']['masked_retrieval_weight']=float((weights-direct).abs().max())
        result['parity']['masked_response']=float(((weights@fit['memory'])-coeff).abs().max())
    assert result['parity']['masked_response']<1e-5
    # One reversible Adam update of the actual decoder, using cached FIT inputs.
    # All other parameters frozen for this attribution diagnostic only.
    head=model.shared_decoder;state=copy.deepcopy(head.state_dict());optimizer=torch.optim.Adam(head.parameters(),lr=.0003)
    with torch.no_grad():before=factor_gains(head).clone()
    loss=cfg['gene_corr']*(j.r.weights_for(fit,cfg,idx)*(1-j.r.row_pd(head(coeff.detach(),activity)+shift['fit'][idx],truth['fit'][idx]))).mean()
    optimizer.zero_grad();loss.backward();optimizer.step()
    with torch.no_grad():
        after=factor_gains(head)
        result['reversible_decoder_update']=dict(condition='clean_hidden',fresh_Adam=True,median_gain_before=float(before.median()),median_gain_after=float(after.median()),mean_gain_change=float((after-before).mean()),fraction_decreased=float((after<before).float().mean()))
    head.load_state_dict(state);del optimizer,loss;write()
    # Cache retrieval once per split. Readout curves never rerun the graph.
    result['curves']={};all_scores={}
    with torch.no_grad():
        g=factor_gains(head)
        for split in j.x.SPLITS:
            coeffs=[];preds=[]
            n=len(ctx['perts'][split])
            for ix in torch.arange(n,device='cuda').split(128):
                if split=='fit':co,_=coefficient_query(model,ctx,ep,keys,ix)
                else:
                    # Fixed descriptors are nested; use the resident episode compiler.
                    identity=ctx['student_features'][split][ix];desc=prepare(ep,ep.roots[split][ix])
                    query=model.query(identity,desc);old=model.log_temperature.clone()
                    model.log_temperature.add_(np.log(j.a.POLICY['temperature_multiplier']))
                    co,_=model.retrieve(query,identity,ctx['student_features']['fit'],keys,ctx['memory'])
                    model.log_temperature.copy_(old)
                ac=mechanisms(model,ix+offsets[split]);coeffs.append(co);preds.append(head(co,ac))
            co=torch.cat(coeffs);pred=torch.cat(preds);linear=2*(co*g)@head.basis.T
            rows=[]
            for kind,values in [('linear_multiplier',(.5,.75,1.,1.5,2.)),('restore_fraction',(0.,.5,1.)),('flatten_fraction',(0.,.5,1.))]:
                for value in values:
                    if kind=='linear_multiplier':v=pred+(value-1)*linear
                    else:
                        delta=(1-g) if kind=='restore_fraction' else (g.median()-g)
                        v=pred+value*2*(co*delta)@head.basis.T
                    score=j.r.row_pd(v+shift[split],truth[split])
                    rows.append(dict(kind=kind,value=value,PD=float(score.mean())))
                    all_scores[split+'_'+kind+'_'+str(value)]=score.cpu().numpy()
            result['curves'][split]=rows
            result.setdefault('shift_only_PD',{})[split]=float(j.r.row_pd(shift[split],truth[split]).mean())
    result.update(status='complete',seconds=time.perf_counter()-started)
    write();np.savez_compressed(a.out/'pressure_scores.npz',**all_scores)
    print('PRESSURE_RESULT',json.dumps(result),flush=True)


if __name__=='__main__':main()
