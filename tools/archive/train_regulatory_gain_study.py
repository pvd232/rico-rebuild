"""Matched resident training: diagnose gain incentives and test a fixed bound."""
import argparse
import copy
from collections import defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from rico.domain.regulatory_gain_control import evidence_maps,map_geometry,project_spectral_ball_,signed_gain_pressure
from rico.domain.typed_regulatory_response_graph import TypedRegulatoryResponseCore
from rico.domain.regulatory_response_graph import RegulatoryEpisodes
from probe_regulatory_checkpoint_reliance import j,rg,predict
from probe_cis_source_paths import SourceTrace,geometry
from probe_cis_content_mixing import row_pd

SEED=123460
ROOT=Path('/home/machina/rico-controlstate-stopping-experiment')
REFERENCE=ROOT/'direct_mil_regulatory_graph/36673106677-1'
BASELINE=ROOT/'direct_mil_joint_hetero/36659796544-1/hetero/s123460'
PROBE_EPOCHS=(1,2,4,8,12,16)


def emit(tag,value):print(tag,json.dumps(value),flush=True)


@torch.no_grad()
def predictions(model,ctx,keys,shift,fit):
    saved=model.log_temperature.clone();result={}
    try:
        model.log_temperature.add_(np.log(j.a.POLICY['temperature_multiplier']))
        for split in ('fit','tune','hold'):
            identity=ctx['student_features'][split]
            query=model.query(identity,ctx['graph'][split])
            idx=torch.arange(len(identity),device='cuda') if split=='fit' else None
            coeff,_=model.retrieve(query,identity,ctx['student_features']['fit'],keys,ctx['memory'],idx=idx)
            result[split]=np.asarray(j.a.POLICY['response_gain']*(coeff.cpu().numpy()@ctx['decoder'].T)+shift[split],np.float32)
    finally:model.log_temperature.copy_(saved)
    return result


def score(pred,truth):
    return {s:float(row_pd(value,truth[s]).mean()) for s,value in pred.items()}


def evaluated_pressure(model,ctx,fit,ep,keys,shift,truth,idx):
    """FIT and TUNE objective derivatives only; never update on TUNE."""
    result={};maps=evidence_maps(model.core)
    for split in ('fit','tune'):
        identity=ctx['student_features'][split]
        graph=ctx['graph'][split]
        selected=idx if split=='fit' else None
        if selected is not None:identity=identity[selected];graph=ep.build(selected)
        query=model.query(identity,graph)
        similarity=model.embed(query,identity)@model.embed(keys,ctx['student_features']['fit']).T
        logits=similarity/(model.log_temperature.exp()*j.a.POLICY['temperature_multiplier'])
        if selected is not None:logits=logits.scatter(1,selected[:,None],-torch.inf)
        coeff=logits.softmax(1)@fit['memory']
        shifts=torch.as_tensor(shift[split],device='cuda')
        target=torch.as_tensor(truth[split],device='cuda')
        if selected is not None:shifts=shifts[selected];target=target[selected]
        gene=j.a.POLICY['response_gain']*(coeff@fit['decoder'].T)+shifts
        loss=(1-j.r.row_pd(gene,target)).mean()
        gradients=torch.autograd.grad(loss,maps,allow_unused=True)
        result[split]=dict(loss=float(loss.detach()),pressure=signed_gain_pressure(maps,gradients))
        del query,similarity,logits,coeff,gene,loss,gradients
    return result


@torch.no_grad()
def evidence_profile(model,ep,idx):
    core=model.core;trace=SourceTrace(model)
    try:
        for ids in idx[:64].split(64):core.one(ep.reference_fields(ep.prepare(ep.roots['fit'][ids])))
        cache=trace.pop()
    finally:trace.close()
    evidence=cache['scale']*cache['region_evidence']
    total=cache['scale']*sum(cache[k] for k in ('region_evidence','tf_response','root_gene_return','other_gene_return'))
    encoded,gates=core.all_evidence();offset=len(ep.regulatory['occupancy_gene'])
    rms=lambda v:float(v.square().mean().sqrt())
    graph_hidden=core.graph_input(cache['graph'])
    evidence_hidden=core.graph_input(evidence)
    return dict(maps=map_geometry(evidence_maps(core)),region_embedding_rms=rms(encoded),
        encoder_scale=float(core.region_encoder.log_scale.exp()),cis_gate_mean=float(gates[offset:].mean()),
        occupancy_gate_mean=float(gates[:offset].mean()),regulatory_shares=[float(x.regulatory_share_logit.sigmoid()) for x in core.layers],
        evidence_message=geometry(cache['region_evidence']),graph_rms=rms(cache['graph']),
        evidence_graph_contribution_rms=rms(evidence),all_cis_graph_contribution_rms=rms(total),
        graph_hidden_rms=rms(graph_hidden),evidence_hidden_rms=rms(evidence_hidden),
        evidence_to_graph_hidden_rms_ratio=rms(evidence_hidden)/max(rms(graph_hidden),1e-30),
        graph_input_spectral_norm=float(torch.linalg.matrix_norm(core.graph_input.weight,2)))


class EvidenceShuffle:
    """Paired assay bundles shuffled within evidence-coverage strata.

    Cis links/topology, regulator identity and edge features stay fixed. Rebuild
    regulator-specific occupancy inputs coherently from the permuted channels.
    This null tests assay assignment, while retaining biological topology.
    """
    def __init__(self,ep,assets):
        self.ep=ep;self.a=ep.regulatory
        self.original={k:self.a[k] for k in ('profiles','element_profiles','measured','occupancy_profiles','context_occupancy_profiles')}
        mapping=json.loads((assets/'K562_binding_mapping.json').read_text())
        axis={str(v):i for i,v in enumerate(self.a['hgnc_ids'])};self.tracks=defaultdict(list)
        cats=['no_modification_label','CRISPR_insertion_label','stable_expression_label']
        for t in mapping['tracks']:
            if t['hgnc_id'] in axis:self.tracks[(axis[t['hgnc_id']],cats.index(t['assay_context_from_current_metadata']))].append(t['channel']+11)
        self.regions=torch.as_tensor(self.a['occupancy_region'],device='cuda')
        coverage=torch.cat((self.a['availability'][:,None],self.a['measured'][:,2:]),1).cpu().numpy()
        self.strata=defaultdict(list)
        for i,row in enumerate(coverage):self.strata[tuple(row)].append(i)
        self.rebuild()
        for key in ('occupancy_profiles','context_occupancy_profiles'):
            torch.testing.assert_close(self.a[key],self.original[key],rtol=1e-5,atol=2e-6)
        self.restore()

    def rebuild(self):
        for key in ('occupancy_profiles','context_occupancy_profiles'):self.a[key]=self.original[key].clone()
        for (gene,cat),channels in self.tracks.items():
            rows=torch.as_tensor(np.flatnonzero(self.a['occupancy_gene']==gene),device='cuda')
            regions=self.regions[rows];channel=torch.as_tensor(channels,device='cuda')
            for dst,src in [('occupancy_profiles','element_profiles'),('context_occupancy_profiles','profiles')]:
                self.a[dst][rows,cat*16:(cat+1)*16]=self.a[src][regions[:,None],channel[None,:]].mean(1)

    def apply(self,seed):
        self.restore();rng=np.random.default_rng(seed);p=np.arange(self.ep.region_count)
        for rows in self.strata.values():
            if len(rows)>1:
                order=rng.permutation(rows);p[order]=np.roll(order,1)
        perm=torch.as_tensor(p,device='cuda')
        for key in ('profiles','element_profiles','measured'):self.a[key]=self.original[key][perm]
        self.rebuild()
        return dict(seed=seed,moved=int((p!=np.arange(len(p))).sum()),total=len(p),strata=len(self.strata),permutation_sha256=hashlib.sha256(p.tobytes()).hexdigest())

    def restore(self):self.a.update(self.original)


@torch.no_grad()
def ablations(model,ctx,fit,ep,keys,shift,truth,shuffle):
    original_class=model.core.__class__;before=j.state_hash(model.state_dict().items())
    reference_ep=copy.copy(ep);reference_ep.__class__=RegulatoryEpisodes;reference_ep.cache={}
    result={};controls={}
    try:
        # Reference execution supports relation masks and uses the same weights.
        model.core.__class__=TypedRegulatoryResponseCore
        model.core.episode=reference_ep
        for case in ('real','cis_off','all_regulatory_off'):
            model.core.active[8:]=[True]*4
            if case=='cis_off':model.core.active[10:12]=[False]*2
            if case=='all_regulatory_off':model.core.active[8:]=[False]*4
            result[case]=score(predict(model,ctx,keys,shift),{s:truth[s] for s in ('tune','hold')})
        model.core.active[8:]=[True]*4
        for seed in (20260930,20260931,20260932):
            controls[str(seed)]=shuffle.apply(seed)
            result[f'assay_shuffle_{seed}']=score(predict(model,ctx,keys,shift),{s:truth[s] for s in ('tune','hold')})
            shuffle.restore()
        restored=score(predict(model,ctx,keys,shift),{s:truth[s] for s in ('tune','hold')})
        assert restored==result['real']
    finally:
        shuffle.restore();model.core.active[8:]=[True]*4;model.core.__class__=original_class;model.core.episode=ep
    assert before==j.state_hash(model.state_dict().items())
    return dict(scores=result,shuffles=controls,state_unchanged=True,restoration_exact=True)


@torch.no_grad()
def baseline_profile(ctx,fit,ep,keys,shift,truth,idx):
    model,_=j.model_for(SEED,'hetero',fit,ep.original,64)
    model.load_state_dict(torch.load(BASELINE/'model.pt',map_location='cuda',weights_only=True)['state_dict'],strict=True)
    model.eval();bctx=dict(ctx,graph={s:ep.original.descriptor(ep.original.roots[s]) for s in ('fit','tune','hold')})
    outputs=[]
    def hook(module,inputs,output):outputs.append(output)
    handle=model.core.layers[1].register_forward_hook(hook)
    try:model.query(ctx['student_features']['fit'][idx],ep.original.build(idx))
    finally:handle.remove()
    graph=torch.cat([x[0] for x in outputs]);details={k:torch.cat([x[1][k] for x in outputs]) for k in ('message','contribution')}
    sg=model.core.layers[0].self_projection.weight
    maps={name:float(torch.linalg.matrix_norm(op.value.weight@sg,2)) for name,op in model.core.layers[1].messages.items()}
    pred=predictions(model,bctx,keys,shift,fit)
    for s in ('tune','hold'):
        old=j.c.load(BASELINE/f'{s}.npz');np.testing.assert_allclose(pred[s],old['gene_delta'],atol=5e-6,rtol=5e-4)
    record=dict(checkpoint_sha256=j.c.base.sha(BASELINE/'model.pt'),scores=score(pred,truth),
        composed_gene_self_to_relation_gains=maps,graph_rms=float(graph.square().mean().sqrt()),
        message_rms_by_relation=details['message'].square().mean((0,2)).sqrt().cpu().tolist(),
        contribution_rms_by_relation=details['contribution'].square().mean((0,2)).sqrt().cpu().tolist(),
        graph_input_spectral_norm=float(torch.linalg.matrix_norm(model.core.graph_input.weight,2)))
    del model,pred,outputs,graph,details;gc.collect();torch.cuda.empty_cache()
    return record


def train_arm(args,label,ctx,fit,ep,keys,shift,truth,shuffle,idx):
    folder=args.out/label/'s123460';folder.mkdir(parents=True,exist_ok=False)
    capped=label!='unconstrained'
    shuffle.restore()
    shuffle_receipt=shuffle.apply(20260930) if label=='capped_shuffled' else None
    model,cfg=rg.model_for(SEED,'regulatory',fit,ep,64,architecture='typed',distillation_weight=1.,initial_regulatory_share=.05,execution='resident')
    opt=j.optimizer(model,cfg)
    initial=dict(full_sha256=j.state_hash(model.state_dict().items()),shared_sha256=j.shared_hash(model),
        cuda_rng_sha256=j.state_hash([('rng',torch.cuda.get_rng_state())]))
    archived=json.loads((REFERENCE/'regulatory/s123460/initialization.json').read_text())
    for key,value in initial.items():assert value==archived[key],(key,value,archived[key])
    j.c.write(folder/'initialization.json',initial)
    model.eval();state=torch.cuda.get_rng_state().clone()
    diagnostics=[dict(epoch=0,profile=evidence_profile(model,ep,idx),scores=score(predictions(model,ctx,keys,shift,fit),truth))]
    assert torch.equal(state,torch.cuda.get_rng_state())
    order_gen=torch.Generator(device='cuda').manual_seed(SEED+29)
    hide_gen=torch.Generator(device='cuda').manual_seed(SEED+7441)
    stream=hashlib.sha256();history=[];updates=[];pressure=[];maps=evidence_maps(model.core)
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,17):
        epoch_start=time.perf_counter();lr=.001 if epoch<=8 else .0003
        for group in opt.param_groups:group['lr']=lr*group['multiplier']
        model.train();order=torch.randperm(len(keys),device='cuda',generator=order_gen);sums=defaultdict(float);norms=[]
        for step,start_row in enumerate(range(0,len(keys),128)):
            ix=order[start_row:start_row+128];hidden=j.r.hide_for(ep,ix,hide_gen,cfg)
            stream.update(ix.cpu().numpy().tobytes());stream.update(hidden.cpu().numpy().tobytes());stream.update(torch.cuda.get_rng_state().cpu().numpy().tobytes())
            model.core.capture_remaining=int(step==0);model.core.records=[]
            total,parts,_,_=j.r.objective(model,ctx,fit,keys,ix,ep,hidden,cfg)
            if step==0 and epoch in PROBE_EPOCHS:
                terms={}
                for name,term in parts.items():
                    gs=torch.autograd.grad(term,maps,retain_graph=True,allow_unused=True)
                    terms[name]=dict(loss=float(term.detach()),**signed_gain_pressure(maps,gs))
                pressure.append(dict(epoch=epoch,step=step,scope='Actual noisy/withheld training minibatch; full FIT reconstruction',terms=terms))
            opt.zero_grad(set_to_none=True);total.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);norms.append(float(norm))
            before=map_geometry(maps);previous=[p.detach().clone() for p in maps]
            opt.step()
            unconstrained=map_geometry(maps)
            actual=[p.detach()-old for p,old in zip(maps,previous)]
            actual_direction=signed_gain_pressure(previous,[-d for d in actual])
            if capped:project_spectral_ball_(maps,1.)
            model.core.constrain();model.core.records=[];model.core.capture_remaining=0
            after=map_geometry(maps)
            if capped:
                assert max(after['first_max'],after['second_max'])<=1.+2e-5
                assert after['combined_max']<=1.+3e-5
            updates.append(dict(epoch=epoch,step=step,before=before,adam_proposal=unconstrained,after=after,
                actual_adam_first_order_combined_log_gain=actual_direction['combined_log_gain_descent'],
                adam_update_norms=[float(d.norm()) for d in actual],
                projection_norms=[float((p-old-d).norm()) for p,old,d in zip(maps,previous,actual)]))
            for name,value in parts.items():sums[name]+=len(ix)*float(value.detach())
            del total,parts,actual,previous
        model.eval();state=torch.cuda.get_rng_state().clone()
        pred=predictions(model,ctx,keys,shift,fit)
        row=dict(epoch=epoch,losses={k:v/len(keys) for k,v in sums.items()},scores=score(pred,truth),
            max_gradient_norm=max(norms),clipped_steps=sum(n>5 for n in norms),maps=map_geometry(maps),
            seconds=time.perf_counter()-epoch_start,elapsed=time.perf_counter()-start)
        if epoch in PROBE_EPOCHS:
            diag=dict(epoch=epoch,profile=evidence_profile(model,ep,idx),
                evaluated_pressure=evaluated_pressure(model,ctx,fit,ep,keys,shift,truth,idx))
            diagnostics.append(diag)
            original_one=model.core.one_resident
            def without_evidence(pack,encoded,gates):
                return original_one(pack,encoded*0,gates)
            # This broader zero-encoding check also changes attention; label it.
            model.core.one_resident=without_evidence
            try:diag['zero_region_encoding_scores']=score(predictions(model,ctx,keys,shift,fit),truth)
            finally:model.core.one_resident=original_one
            emit('PRESSURE',dict(arm=label,epoch=epoch,training=pressure[-1]['terms'],evaluated=diag['evaluated_pressure']))
        assert torch.equal(state,torch.cuda.get_rng_state()),'Diagnostics changed training RNG'
        history.append(row)
        for name,value in [('history',history),('diagnostics',diagnostics),('updates',updates),('loss_pressure',pressure)]:j.c.write(folder/f'{name}.json',value)
        emit('EPOCH',dict(arm=label,**row))
    digest=stream.hexdigest()
    expected='e378dda87a92566ff886435d8b60d96fdce334c60e2cc574071ce52c5daa5b4b'
    assert digest==expected,('Training stream drift',digest)
    for split,value in pred.items():j.c.save(folder/f'{split}.npz',perts=ctx['perts'][split],gene_delta=value)
    torch.save(dict(state_dict=j.stage.cpu(model.state_dict()),optimizer=j.stage.cpu(opt.state_dict()),seed=SEED,epoch=16,config=cfg,gain_bound=1. if capped else None),folder/'model.pt')
    record=dict(scores=history[-1]['scores'],seconds=time.perf_counter()-start,training_stream_sha256=digest,
        peak_GPU_allocated_GB=torch.cuda.max_memory_allocated()/1e9,checkpoint_sha256=j.c.base.sha(folder/'model.pt'),
        gain_bound=1. if capped else None,shuffle=shuffle_receipt,initialization=initial)
    if label=='unconstrained':
        record['archived_replay']={}
        for split in ('tune','hold'):
            old=j.c.load(REFERENCE/'regulatory/s123460'/f'{split}.npz')['gene_delta']
            err=float(np.abs(pred[split]-old).max());pd_diff=float(row_pd(pred[split],truth[split]).mean()-row_pd(old,truth[split]).mean())
            assert abs(pd_diff)<2e-6,('Unconstrained replay score drift',split,pd_diff)
            record['archived_replay'][split]=dict(max_abs=err,PD_difference=pd_diff)
    if label!='capped_shuffled':record['ablations']=ablations(model,ctx,fit,ep,keys,shift,truth,shuffle)
    j.c.write(folder/'result.json',record);emit('FINISHED_ARM',dict(arm=label,**record))
    shuffle.restore();del model,opt,pred,maps
    gc.collect();torch.cuda.empty_cache()
    return record


def preflight(args,ctx,fit,ep,keys,shift,truth,shuffle,idx):
    start=time.perf_counter()
    reference_ep=copy.copy(ep);reference_ep.__class__=RegulatoryEpisodes;reference_ep.cache={}
    checkpoint=torch.load(REFERENCE/'regulatory/s123460/model.pt',map_location='cuda',weights_only=True)['state_dict']
    rows={}
    for execution,episode in [('reference',reference_ep),('resident',ep)]:
        model,cfg=rg.model_for(SEED,'regulatory',fit,episode,64,architecture='typed',distillation_weight=1.,initial_regulatory_share=.05,execution=execution)
        model.load_state_dict(checkpoint,strict=True);model.eval();maps=evidence_maps(model.core)
        project_spectral_ball_(maps,1.)
        hidden=j.r.hide_for(episode,idx,torch.Generator(device='cuda').manual_seed(132331),cfg)
        total,parts,query,weights=j.r.objective(model,ctx,fit,keys,idx,episode,hidden,cfg)
        gradients=torch.autograd.grad(total,maps)
        rows[execution]=dict(query=query.detach(),gradients=[g.detach() for g in gradients],losses={k:float(v) for k,v in parts.items()})
        del total,parts,query,weights,gradients
        if execution=='resident':
            evidence_profile(model,ep,idx)
            evaluated_pressure(model,ctx,fit,ep,keys,shift,truth,idx)
            controls=ablations(model,ctx,fit,ep,keys,shift,truth,shuffle)
        del model,maps;gc.collect();torch.cuda.empty_cache()
    torch.testing.assert_close(rows['reference']['query'],rows['resident']['query'],atol=2e-6,rtol=2e-5)
    errors=[]
    for a,b in zip(rows['reference']['gradients'],rows['resident']['gradients']):
        torch.testing.assert_close(a,b,atol=3e-6,rtol=1e-3);errors.append(float((a-b).abs().max()))
    record=dict(passed=True,seconds=time.perf_counter()-start,gradient_max_abs=max(errors),
        query_max_abs=float((rows['reference']['query']-rows['resident']['query']).abs().max()),
        losses={k:v['losses'] for k,v in rows.items()},controls=controls,
        script_sha256=j.c.base.sha(Path(__file__)),projection_sha256=j.c.base.sha(Path('src/rico/domain/regulatory_gain_control.py')))
    j.c.write(args.out/'preflight.json',record);emit('PREFLIGHT',record)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--arms',nargs='+',default=['unconstrained','capped'],choices=['unconstrained','capped','capped_shuffled'])
    parser.add_argument('--allow-conditional-shuffle',action='store_true')
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args();args.assets=REFERENCE/'regulatory_assets'
    args.architecture,args.execution,args.chunk='typed','resident',64
    j.stage.d.PRESERVE_QUERY_CORE=True;torch.backends.mha.set_fastpath_enabled(False);j.c.base.seed_all(SEED)
    ctx,_,fit,ep,keys,shift,_=rg.setup(args)
    truth={'fit':fit['global_truth'].cpu().numpy()}
    for split in ('tune','hold'):
        raw=j.c.load(j.r.SOURCE/'truth'/f'{split}.npz');np.testing.assert_array_equal(raw['perts'],ctx['perts'][split]);truth[split]=raw['historical']
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(132161))[:128]
    shuffle=EvidenceShuffle(ep,args.assets)
    if args.preflight_only:
        preflight(args,ctx,fit,ep,keys,shift,truth,shuffle,idx)
        return
    with torch.random.fork_rng(devices=[0]):baseline=baseline_profile(ctx,fit,ep,keys,shift,truth,idx)
    j.c.write(args.out/'baseline.json',baseline);emit('BASELINE',baseline)
    protocol=dict(seed=SEED,epochs=16,arms=args.arms,source_commit=os.environ.get('GITHUB_SHA'),
        bound='After AdamW, project layer0 region_self and layer1 region_to_gene value into spectral-norm ball radius1; other parameters and optimizer moments unchanged.',
        pressure='Actual training minibatch per-loss derivatives at epochs1,2,4,8,12,16. Positive signed pressure means ordinary gradient descent increases gain. Actual Adam changes recorded separately at every step. Degenerate initial top modes flagged.',
        evaluation='Every epoch FIT ordinary leave-one-out plus TUNE/HOLD, all with gain2/temperature0.975/ridge100. Fixed epoch16, no outcome-based stopping.',
        objective='Unchanged coefficient0.1 + genePearson0.2 + teacherAlignment1 + full FIT varpro0.1 + metricGram0.1; inherited reliability and augmentation.',
        shuffle_trigger='Capped final TUNE > heterogeneous baseline, own all-regulatory-off, and mean of three assay shuffles, each by >1e-5. HOLD never used for trigger. If enabled, run exactly one matched capped shuffled-assay training arm.',
        probe_indices=idx.cpu().tolist(),asset_receipt_sha256=j.c.base.sha(args.assets/'asset_receipt.json'),
        source_sha256={p:j.c.base.sha(Path(p)) for p in [__file__,'src/rico/domain/regulatory_gain_control.py','src/rico/domain/resident_regulatory_graph.py','src/rico/domain/typed_regulatory_response_graph.py','src/rico/experiments/archive/direct_mil_expanded_recovery.py']})
    j.c.write(args.out/'protocol.json',protocol)
    records={}
    for arm in args.arms:
        records[arm]=train_arm(args,arm,ctx,fit,ep,keys,shift,truth,shuffle,idx);j.c.write(args.out/'results.json',records)
    if 'capped' in records:
        scores=records['capped']['ablations']['scores'];shuffled=np.mean([scores[f'assay_shuffle_{s}']['tune'] for s in (20260930,20260931,20260932)])
        eligible=bool(all(records['capped']['scores']['tune']>v+1e-5 for v in (baseline['scores']['tune'],scores['all_regulatory_off']['tune'],shuffled)))
        decision=dict(eligible=eligible,enabled=args.allow_conditional_shuffle,trained_shuffle_launched=eligible and args.allow_conditional_shuffle)
        j.c.write(args.out/'shuffle_decision.json',decision);emit('SHUFFLE_DECISION',decision)
        if eligible and args.allow_conditional_shuffle and 'capped_shuffled' not in records:
            records['capped_shuffled']=train_arm(args,'capped_shuffled',ctx,fit,ep,keys,shift,truth,shuffle,idx)
    j.c.write(args.out/'results.json',records);emit('COMPLETE',{k:v['scores'] for k,v in records.items()})


if __name__=='__main__':main()
