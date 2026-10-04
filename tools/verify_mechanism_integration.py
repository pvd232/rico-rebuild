"""Capped end-to-end activity route and joint expression-readout verification."""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from probe_joint_process_activity import prepare,PreparedEpisodes,sha
from rico.domain.archive.mechanism_activity import MechanismActivity, JointGeneReadout
from rico.domain.regulatory_gain_control import evidence_maps,map_geometry,project_spectral_ball_,signed_gain_pressure
from rico.domain.regulatory_response_graph import RegulatoryEpisodes
from rico.domain.resident_regulatory_graph import ResidentRegulatoryEpisodes
from rico.experiments.archive import direct_mil_regulatory_graph as rg

j=rg.j


@torch.no_grad()
def route_checks(activity,graph,readout):
    result={};lookup={str(v):i for i,v in enumerate(graph['perturbations'])}
    for label,candidates,cut,channel_prefix in (
        ('mitochondrial_ribosome',('MRPL18','MRPS14'),'mitochondrial_stress_engagement_unknown','stress_'),
        ('cytosolic_ribosome',('RPL31','RPS6'),'collision_engagement_unknown','stress_'),
        ('RNA_processing',('U2AF1','SF3B2','EXOSC8'),None,'RNA_process_target_unknown')):
        measured=None
        channels=[i for i,n in enumerate(activity.outputs) if n.startswith(channel_prefix)]
        assert channels,(label,'missing output channel')
        for candidate in candidates:
            if candidate not in lookup:continue
            q=torch.tensor([lookup[candidate]],device='cuda');full=activity.raw_outputs(q)
            if cut:
                disabled=activity.raw_outputs(q,disabled_relations=(cut,));diff=(full-disabled)[:,:,channels]
            else:
                diff=full[:,:,channels];disabled=full.clone();disabled[:,:,channels]=0.
            maximum=float(diff.abs().max())
            if maximum>1e-15:
                gene=int(diff.abs().sum((0,2)).argmax())
                zero=full.new_zeros((1,activity.n_genes))
                prediction_change=readout(zero,activity.bound_outputs(full))-readout(zero,activity.bound_outputs(disabled))
                relative_RMS=float(prediction_change.square().mean().sqrt()/readout.response_scale)
                assert relative_RMS>1e-7,(label,'calibrated route below sensitivity floor',relative_RMS)
                measured=dict(calibrated_prediction_relative_RMS=relative_RMS,perturbation=candidate,hgnc_id=str(graph['hgnc_ids'][lookup[candidate]]),
                    output_gene=str(graph['output_genes'][gene]),output_hgnc=str(graph['output_hgnc'][gene]),
                    intervention=cut or 'RNA_process_target_unknown output edges disabled',
                    maximum_output_change=maximum,changed_gene_count=int(diff.abs().sum((0,2)).gt(1e-15).sum()),
                    full=full[0,gene,channels].cpu().tolist(),cut=disabled[0,gene,channels].cpu().tolist())
                break
        assert measured,(label,'silent route');result[label]=measured
    return result


def mechanisms(model,rows):
    if torch.is_grad_enabled() and len(rows)>32:
        return torch.cat([activation_checkpoint(model.activity,q,use_reentrant=False) for q in rows.split(32)])
    return torch.cat([model.activity(q) for q in rows.split(128)])


@torch.no_grad()
def evaluate(model,ctx,keys,shift,truth,monitor,offsets):
    model.eval();saved=model.log_temperature.clone();scores={};arrays={}
    try:
        model.log_temperature.add_(np.log(j.a.POLICY['temperature_multiplier']))
        for split in j.x.SPLITS:
            if split=='fit':idx,descriptor=monitor;identity=ctx['student_features'][split][idx];target=truth[split][idx];off=shift[split][idx];rows=idx
            else:idx=None;descriptor=ctx['graph'][split];identity=ctx['student_features'][split];target=truth[split];off=shift[split];rows=torch.arange(len(identity),device='cuda')+offsets[split]
            query=model.query(identity,descriptor)
            coeff,_=model.retrieve(query,identity,ctx['student_features']['fit'],keys,ctx['memory'],idx)
            base=2.*(coeff@ctx['decoder'].T)
            prediction=model.gene_readout(base,mechanisms(model,rows))+off if hasattr(model,'activity') else base+off
            pd=j.r.row_pd(prediction,target);scores[split+'_PD']=float(pd.mean());arrays[split]=dict(pd=pd,prediction=prediction)
    finally:model.log_temperature.copy_(saved)
    return scores,arrays


def objective(model,ctx,fit,keys,idx,prepared,hidden,cfg,shift):
    total,parts,_,weights=j.r.objective(model,ctx,fit,keys,idx,prepared,hidden,cfg)
    calibrated=weights.pow(1./j.a.POLICY['temperature_multiplier']);calibrated=calibrated/calibrated.sum(1,keepdim=True)
    base=2.*((calibrated@fit['memory'])@fit['decoder'].T)
    prediction=model.gene_readout(base,mechanisms(model,idx))+shift['fit'][idx] if hasattr(model,'activity') else base+shift['fit'][idx]
    reliability=j.r.weights_for(fit,cfg,idx) if cfg.get('reliability')=='all' else 1.
    loss=cfg['gene_corr']*(reliability*(1.-j.r.row_pd(prediction,fit['global_truth'][idx]))).mean()
    total=total-parts['gene_correlation']+loss;parts['gene_correlation']=loss
    return total,parts


def train(model,opt,ctx,fit,keys,ep,idx,prepared,hidden,cfg,shift,truth,monitor,offsets,arm,label,epochs,out,write):
    """Matched fixed-budget continuation; every FIT row appears once per epoch."""
    order_rng=torch.Generator(device='cuda').manual_seed(123489)
    hide_rng=torch.Generator(device='cuda').manual_seed(130901)
    stream=hashlib.sha256();history=[]
    groups=('core.region_encoder.','core.occupancy_encoder.','core.cis_encoder.','core.student.')+(
        ('activity.','gene_readout.') if hasattr(model,'activity') else ())
    torch.cuda.manual_seed(343434)
    for epoch in range(1,(epochs or 1)+1):
        start=time.perf_counter();model.train()
        lr=(.001 if epoch<=8 else .0003) if epochs else .0003
        for group in opt.param_groups:group['lr']=lr*group['multiplier']
        order=torch.randperm(len(keys),device='cuda',generator=order_rng) if epochs else idx
        sums={};norms=[];hidden_stream=[];count=0
        for step,ix in enumerate(order.split(128) if epochs else (idx,)):
            if epochs:
                hidden=j.r.hide_for(ep,ix,hide_rng,cfg);prepared=PreparedEpisodes(ep,[(ix,hidden)])
            hidden_stream.append(hidden.detach());count+=len(ix)
            total,parts=objective(model,ctx,fit,keys,ix,prepared,hidden,cfg,shift)
            if model.ag_projection_bound and step==0 and epoch in (1,8,16):
                weights=evidence_maps(model.core)
                arm.setdefault('AG_signed_loss_pressure',{})[str(epoch)]={
                    name:signed_gain_pressure(weights,torch.autograd.grad(loss,weights,allow_unused=True,retain_graph=True))
                    for name,loss in parts.items()}
            if label=='real' and step==0 and epoch in (1,8,16):
                pressure={}
                for name,loss in parts.items():
                    g=torch.autograd.grad(loss,[model.gene_readout.gain_logit,model.activity.relation_logits],allow_unused=True,retain_graph=True)
                    pressure[name]=[None if x is None else (-x.detach()).cpu().tolist() for x in g]
                arm.setdefault('signed_loss_pressure',{})[str(epoch)]=pressure
            opt.zero_grad(set_to_none=True);total.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);norms.append(norm.detach())
            if step==0:
                gradients={prefix:float(torch.stack([v.grad.detach().square().sum() for n,v in model.named_parameters() if n.startswith(prefix) and v.grad is not None]).sum().sqrt()) for prefix in groups}
                assert all(v>0 for v in gradients.values()),gradients
                if hasattr(model,'activity'):
                    arm['activity_gradients']={n:float(v.grad.norm()) if v.grad is not None else None for n,v in model.activity.named_parameters()}
                    assert all(arm['activity_gradients'][n]>0 for n in ('relation_logits','output_logits','process_source_logits'))
                    before=float(model.gene_readout.gain_logit.detach())
            if model.ag_projection_bound and step==0:before_AG=map_geometry(evidence_maps(model.core))
            opt.step();model.core.constrain()
            if model.ag_projection_bound:
                if step==0:after_Adam_AG=map_geometry(evidence_maps(model.core))
                project_spectral_ball_(evidence_maps(model.core),model.ag_projection_bound)
                if step==0:
                    arm.setdefault('AG_projection_updates',[]).append(dict(epoch=epoch,before=before_AG,after_Adam=after_Adam_AG,after_projection=map_geometry(evidence_maps(model.core))))
            if hasattr(model,'activity'):model.gene_readout.constrain()
            if step==0 and hasattr(model,'activity'):arm.setdefault('gain_updates',[]).append(dict(epoch=epoch,before=before,after=float(model.gene_readout.gain_logit.detach())))
            for name,value in parts.items():sums[name]=sums.get(name,0.)+len(ix)*value.detach()
            del total,parts
        stream.update(order.cpu().numpy().tobytes());stream.update(torch.stack(hidden_stream).cpu().numpy().tobytes())
        row=dict(epoch=epoch,lr=lr,examples=count,updates=len(norms),losses={k:float(v/count) for k,v in sums.items()},
            max_gradient_norm=float(torch.stack(norms).max()),clipped_steps=int(torch.stack(norms).gt(5.).sum()),
            gradient_groups=gradients,training_seconds=time.perf_counter()-start,peak_GPU_bytes=torch.cuda.max_memory_allocated())
        row['AG_map_geometry']=map_geometry(evidence_maps(model.core))
        if model.ag_projection_bound:
            assert max(row['AG_map_geometry'][k] for k in ('first_max','second_max'))<=model.ag_projection_bound+1e-5,row['AG_map_geometry']
            assert row['AG_map_geometry']['combined_max']<=model.ag_projection_bound**2+1e-5,row['AG_map_geometry']
        if epochs:
            row['scores'],_=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
            if hasattr(model,'activity'):
                row['readout_gain']=float(.1*model.gene_readout.gain_logit.sigmoid())
                row['activity_rho']=float(.8*model.activity.propagation_logit.sigmoid())
            checkpoint=out/(label+'_latest.pt')
            torch.save(dict(state_dict=j.stage.cpu(model.state_dict()),optimizer=j.stage.cpu(opt.state_dict()),epoch=epoch,config=cfg,ag_projection_bound=model.ag_projection_bound),checkpoint)
        history.append(row);arm.update(history=history,losses=row['losses'],gradient_norm=row['max_gradient_norm'],gradient_groups=gradients,training_stream_sha256=stream.hexdigest())
        write();print('EPOCH',label,json.dumps(row),flush=True)
    arm['trained_epochs']=epochs;arm['training_updates']=sum(r['updates'] for r in history)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--regulatory-assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--epochs',type=int,choices=(0,16),default=0);p.add_argument('--ag-projection-bound',type=float,default=0.);a=p.parse_args()
    if a.ag_projection_bound<0:p.error('--ag-projection-bound must be zero (off) or positive')
    started=time.perf_counter();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False);j.stage.d.PRESERVE_QUERY_CORE=True;j.c.base.seed_all(123460)
    receipt=json.loads((a.out/'graph_receipt.json').read_text());assert sha(a.out/'mechanism_graph.npz')==receipt['graph_sha256']
    graph=dict(np.load(a.out/'mechanism_graph.npz',allow_pickle=False))
    result=dict(status='in_progress',graph=receipt,script_sha256=sha(__file__),checkpoint_sha256=sha(a.checkpoint),arms={},
        protocol=dict(epochs=a.epochs,steps=1 if not a.epochs else 16*14,batch_size=128 if a.epochs else 32,calibration_FIT_queries=128,teacher_alignment=1.,joint_optimization=True,ag_projection_bound=a.ag_projection_bound,ag_projection_rule='Cap each original AG evidence-map singular value at the bound before training and after every Adam update; moments preserved; zero disables the constraint',
            expression_readout='Shared SiLU gene readout of AG-backed retrieved expression and target-specific mechanism channels; no baseline-error targets',
            null='Permute terminal output gene identities after activity calculation; exact per-query channel coverage and norms retained',
            inference='Twelve bounded directed activity updates; transcription and RNA-processing terminal outputs never feed back as protein activity',
            scope=('Fixed 16-epoch continuation from the same reviewed checkpoint and Adam state; final epoch chosen in advance; FIT PD uses fixed 128-query monitor; HOLD is development evidence' if a.epochs else 'Integration and route checks with one matched update, not a converged accuracy comparison; HOLD is development evidence')))
    result_name='full_training.json' if a.epochs else 'integration.json'
    write=lambda:(a.out/result_name).write_text(json.dumps(result,indent=2)+'\n');write()
    ctx,_,fit,ep,keys,shift,_=j.context(j.ASSETS)
    np.testing.assert_array_equal(graph['output_genes'],j.c.load(j.r.SOURCE/'inputs.npz')['genes'].astype(str))
    agpath=a.regulatory_assets/'asset_receipt.json';assert sha(agpath)=='a03feb053398b3e9ae09005ddb407f8b3db2d5da784fb23dc92ab10e60ff7846'
    ar=json.loads(agpath.read_text());feature=a.regulatory_assets/'regulatory_features.npz';assert sha(feature)==ar['assets']['regulatory_features.npz']
    data=dict(np.load(feature,allow_pickle=False));np.testing.assert_array_equal(data['hgnc_ids'],j.c.load(j.ASSETS/'assets/ag_normalization.npz')['hgnc_ids'])
    for k in ('profiles','element_profiles','measured','edge_features','availability','occupancy_profiles','context_occupancy_profiles','region_log_length'):data[k]=torch.as_tensor(data[k],device='cuda')
    ep=ResidentRegulatoryEpisodes.from_episode(RegulatoryEpisodes(ep,data),64);ctx=dict(ctx,graph=ep.fixed_descriptors)
    ctx['decoder']=torch.as_tensor(ctx['decoder'],device='cuda');shift={s:torch.as_tensor(v,device='cuda') for s,v in shift.items()}
    truth={};offsets={};offset=0
    for s in j.x.SPLITS:
        np.testing.assert_array_equal(graph['perturbations'][graph['splits']==s],ctx['perts'][s]);offsets[s]=offset;offset+=len(ctx['perts'][s])
        t=j.c.load(j.r.SOURCE/'truth'/f'{s}.npz');np.testing.assert_array_equal(t['perts'],ctx['perts'][s]);truth[s]=torch.as_tensor(t['historical'],device='cuda')
    order=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161));idx=order[:32]
    saved=torch.load(a.checkpoint,map_location='cuda',weights_only=True);score_arrays={};fit_reference=None;initial_hash=None
    for label in ('AG_continuation','real','target_shuffled'):
        arm_start=time.perf_counter();model,cfg=rg.model_for(123460,'regulatory',fit,ep,64,architecture='typed',distillation_weight=1.,initial_regulatory_share=.05,execution='resident')
        model.load_state_dict(saved['state_dict'],strict=True);model.ag_projection_bound=a.ag_projection_bound;opt=j.optimizer(model,cfg);opt.load_state_dict(copy.deepcopy(saved['optimizer']))
        hidden=j.r.hide_for(ep,idx,torch.Generator(device='cuda').manual_seed(142331),cfg);prepared=PreparedEpisodes(ep,[(idx,hidden)])
        monitor_idx=order[:128] if a.epochs else idx
        monitor=(monitor_idx,prepare(ep,ep.roots['fit'][monitor_idx]));original={n:v.detach().clone() for n,v in model.named_parameters() if v.requires_grad}
        arm=result['arms'][label]={}
        if label!='AG_continuation':
            model.activity=MechanismActivity(graph);model.activity.calibrate(order[:128]);model.activity.shuffled=label=='target_shuffled'
            arm['activity_calibration']={n:float(v) for n,v in zip(model.activity.outputs,model.activity.calibration)}
            model.gene_readout=JointGeneReadout(len(model.activity.outputs),fit_reference)
            current_hash=j.state_hash(list(model.activity.named_parameters())+[("readout."+n,v) for n,v in model.gene_readout.named_parameters()])
            if initial_hash is None:initial_hash=current_hash
            else:assert current_hash==initial_hash
            assert all(x.is_cuda for x in model.activity.buffers()) and all(x.is_cuda for x in model.activity.parameters())
            if label=='real':
                result['route_checks']=route_checks(model.activity,graph,model.gene_readout)
                with torch.no_grad():
                    packed=model.activity.states(idx[:2]);model.activity.execution='reference'
                    reference=model.activity.states(idx[:2]);model.activity.execution='vectorized'
                    torch.testing.assert_close(packed,reference,rtol=1e-5,atol=1e-7)
                    result['vectorized_reference_max_abs']=float((packed-reference).abs().max())
                    correct=model.activity(idx);model.activity.shuffled=True;wrong=model.activity(idx);model.activity.shuffled=False
                    torch.testing.assert_close(correct.square().sum(1),wrong.square().sum(1),rtol=1e-6,atol=1e-5)
                    assert torch.equal(correct.ne(0).any(1),wrong.ne(0).any(1))
                    result['null_coverage_scale_verified']=True
                write();print('ROUTES_VERIFIED',json.dumps(result['route_checks']),flush=True)
            opt.add_param_group(dict(params=list(model.activity.parameters())+list(model.gene_readout.parameters()),lr=.0003,multiplier=1.,weight_decay=0.))
            arm['new_parameters']=sum(p.numel() for p in model.activity.parameters())+sum(p.numel() for p in model.gene_readout.parameters())
        actual=[id(p) for group in opt.param_groups for p in group['params'] if p.requires_grad]
        assert len(actual)==len(set(actual)) and set(actual)=={id(p) for p in model.parameters() if p.requires_grad}
        for group in opt.param_groups:group['lr']=.0003*group['multiplier']
        arm['unconstrained_initial'],initial=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        if label=='AG_continuation':
            reference=json.loads((a.checkpoint.parent/'result.json').read_text())
            for s in ('tune','hold'):assert abs(arm['unconstrained_initial'][s+'_PD']-reference[s+'_PD'])<3e-7
            fit_reference=float((initial['fit']['prediction']-shift['fit'][monitor_idx]).square().mean().sqrt())
            result['FIT_expression_reference_RMS']=fit_reference
        if a.ag_projection_bound:
            project_spectral_ball_(evidence_maps(model.core),a.ag_projection_bound)
            arm['initial'],_=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        else:arm['initial']=arm['unconstrained_initial']
        arm['initial_AG_map_geometry']=map_geometry(evidence_maps(model.core))
        # Measure actual training movement separately from the initial projection.
        original={n:v.detach().clone() for n,v in model.named_parameters() if n in original}
        train(model,opt,ctx,fit,keys,ep,idx,prepared,hidden,cfg,shift,truth,monitor,offsets,arm,label,a.epochs,a.out,write)
        if a.epochs:
            streams=[v['training_stream_sha256'] for v in result['arms'].values() if 'training_stream_sha256' in v]
            assert len(set(streams))==1,'Matched FIT/hiding streams drifted'
        arm['after'],after=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        for s in j.x.SPLITS:score_arrays[label+'_'+s]=after[s]['pd'].cpu().numpy()
        arm['backbone_update_norm']=float(torch.stack([(v.detach()-original[n]).square().sum() for n,v in model.named_parameters() if n in original]).sum().sqrt())
        assert arm['backbone_update_norm']>0
        if label=='real':
            model.activity.enabled=False;arm['mechanism_disabled'],off=evaluate(model,ctx,keys,shift,truth,monitor,offsets);model.activity.enabled=True
            arm['mechanism_prediction_RMS']={s:float((after[s]['prediction']-off[s]['prediction']).square().mean().sqrt()) for s in j.x.SPLITS}
            assert arm['mechanism_prediction_RMS']['fit']>1e-7
            model.core.active[8:]=[False]*4;arm['AG_backbone_relations_disabled'],off=evaluate(model,ctx,keys,shift,truth,monitor,offsets);model.core.active[8:]=[True]*4
            arm['AG_backbone_prediction_RMS']={s:float((after[s]['prediction']-off[s]['prediction']).square().mean().sqrt()) for s in j.x.SPLITS}
            assert arm['AG_backbone_prediction_RMS']['fit']>1e-6
        checkpoint=a.out/(label+('_full' if a.epochs else '')+'.pt');torch.save(dict(state_dict=j.stage.cpu(model.state_dict()),optimizer=j.stage.cpu(opt.state_dict()),graph_sha256=receipt['graph_sha256'],steps=arm['training_updates'],epoch=a.epochs,config=cfg,ag_projection_bound=a.ag_projection_bound),checkpoint)
        arm['checkpoint_sha256']=sha(checkpoint);arm['seconds']=time.perf_counter()-arm_start;write();print('ARM_COMPLETE',label,json.dumps(arm['after']),flush=True)
        del model,opt,original;gc.collect();torch.cuda.empty_cache()
    np.savez_compressed(a.out/('full_per_perturbation_scores.npz' if a.epochs else 'per_perturbation_scores.npz'),**score_arrays)
    result.update(status='complete',seconds=time.perf_counter()-started,max_cuda_allocated_bytes=torch.cuda.max_memory_allocated());write()
    print('COMPLETE',result['seconds'],flush=True)


if __name__=='__main__':main()
