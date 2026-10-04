"""Matched shared-decoder check and fixed-budget joint training, on CUDA."""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from verify_mechanism_integration import j,rg,MechanismActivity,mechanisms
from probe_joint_process_activity import prepare,PreparedEpisodes,sha
from rico.domain.archive.shared_mechanism_decoder import SharedMechanismDecoder, CalibratedSharedMechanismDecoder, SignedActivitySharedDecoder
from rico.domain.regulatory_gain_control import evidence_maps,project_spectral_ball_,map_geometry
from rico.domain.regulatory_response_graph import RegulatoryEpisodes
from rico.domain.resident_regulatory_graph import ResidentRegulatoryEpisodes


def predict(model,coefficient,rows):
    activity=mechanisms(model,rows)
    if torch.is_grad_enabled():
        return checkpoint(model.shared_decoder,coefficient,activity,use_reentrant=False)
    return model.shared_decoder(coefficient,activity)


@torch.no_grad()
def evaluate(model,ctx,keys,shift,truth,monitor,offsets,*,cache=None):
    model.eval();saved=model.log_temperature.clone();scores={};arrays={}
    try:
        model.log_temperature.add_(np.log(j.a.POLICY['temperature_multiplier']))
        for split in j.x.SPLITS:
            if split=='fit':
                idx,desc=monitor;identity=ctx['student_features'][split][idx]
                target=truth[split][idx];off=shift[split][idx];rows=idx
            else:
                idx=None;desc=ctx['graph'][split];identity=ctx['student_features'][split]
                target=truth[split];off=shift[split];rows=torch.arange(len(identity),device='cuda')+offsets[split]
            if cache is not None and split in cache:
                coeff=cache[split]
            else:
                query=model.query(identity,desc)
                coeff,_=model.retrieve(query,identity,ctx['student_features']['fit'],keys,ctx['memory'],idx)
                if cache is not None:cache[split]=coeff
            prediction=predict(model,coeff,rows)+off
            pd=j.r.row_pd(prediction,target)
            scores[split+'_PD']=float(pd.mean());arrays[split]=dict(pd=pd,prediction=prediction)
    finally:model.log_temperature.copy_(saved)
    return scores,arrays


def objective(model,ctx,fit,keys,idx,prepared,hidden,cfg,shift):
    if cfg.get('clean_prediction_only'):
        # Differentiable deployed-condition prediction: no feature noise,
        # random donor withholding, response teacher or reconstruction target.
        identity=ctx['student_features']['fit'][idx]
        query=model.query(identity,prepared.build(idx,hidden))
        _,weights=model.retrieve(query,identity,ctx['student_features']['fit'],keys,fit['memory'],idx,hidden)
        weights=weights.pow(1./j.a.POLICY['temperature_multiplier'])
        weights=weights/weights.sum(1,keepdim=True)
        prediction=predict(model,weights@fit['memory'],idx)+shift['fit'][idx]
        loss=cfg['gene_corr']*(1-j.r.row_pd(prediction,fit['global_truth'][idx])).mean()
        return loss,dict(gene_correlation=loss)
    total,parts,_,weights=j.r.objective(model,ctx,fit,keys,idx,prepared,hidden,cfg)
    weights=weights.pow(1./j.a.POLICY['temperature_multiplier'])
    weights=weights/weights.sum(1,keepdim=True)
    prediction=predict(model,weights@fit['memory'],idx)+shift['fit'][idx]
    reliability=j.r.weights_for(fit,cfg,idx) if cfg.get('reliability')=='all' else 1.
    loss=cfg['gene_corr']*(reliability*(1-j.r.row_pd(prediction,fit['global_truth'][idx]))).mean()
    total=total-parts['gene_correlation']+loss;parts['gene_correlation']=loss
    return total,parts


def main():
    p=argparse.ArgumentParser();p.add_argument('--graph-run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--regulatory-assets',type=Path,required=True);p.add_argument('--full',action='store_true')
    p.add_argument('--preserve-factor-gains',action='store_true')
    p.add_argument('--signed-activity',action='store_true')
    p.add_argument('--reset-backbone-moments',action='store_true')
    p.add_argument('--clean-prediction-only',action='store_true')
    p.add_argument('--integration-steps',type=int,default=3)
    p.add_argument('--probe-epochs',type=int,choices=(1,2,3,4),default=0)
    a=p.parse_args()
    if a.full and a.probe_epochs:p.error('--full and --probe-epochs are mutually exclusive')
    training_run=bool(a.full or a.probe_epochs)
    epochs=16 if a.full else (a.probe_epochs or 1)
    output_name='training_probe' if a.probe_epochs else ('full_training' if a.full else 'integration')
    a.out.mkdir(parents=True,exist_ok=True);started=time.perf_counter();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.mha.set_fastpath_enabled(False)
    j.stage.d.PRESERVE_QUERY_CORE=True;j.c.base.seed_all(123460)
    graph=dict(np.load(a.graph_run/'mechanism_graph.npz',allow_pickle=False))
    graph_receipt=json.loads((a.graph_run/'graph_receipt.json').read_text())
    assert sha(a.graph_run/'mechanism_graph.npz')==graph_receipt['graph_sha256']
    ctx,_,fit,ep,keys,shift,_=j.context(j.ASSETS)
    feature=a.regulatory_assets/'regulatory_features.npz'
    assert sha(feature)=='77bccc5cabf62c6cf743988a0eb857c0983a9c94760f42e0f2dd0355cf8e9ff7'
    data=dict(np.load(feature,allow_pickle=False))
    np.testing.assert_array_equal(data['hgnc_ids'],j.c.load(j.ASSETS/'assets/ag_normalization.npz')['hgnc_ids'])
    np.testing.assert_array_equal(graph['output_genes'],j.c.load(j.r.SOURCE/'inputs.npz')['genes'].astype(str))
    for k in ('profiles','element_profiles','measured','edge_features','availability','occupancy_profiles','context_occupancy_profiles','region_log_length'):
        data[k]=torch.as_tensor(data[k],device='cuda')
    ep=ResidentRegulatoryEpisodes.from_episode(RegulatoryEpisodes(ep,data),64);ctx=dict(ctx,graph=ep.fixed_descriptors)
    ctx['decoder']=torch.as_tensor(ctx['decoder'],device='cuda');shift={s:torch.as_tensor(v,device='cuda') for s,v in shift.items()}
    truth={};offsets={};offset=0
    for s in j.x.SPLITS:
        np.testing.assert_array_equal(graph['perturbations'][graph['splits']==s],ctx['perts'][s]);offsets[s]=offset;offset+=len(ctx['perts'][s])
        t=j.c.load(j.r.SOURCE/'truth'/f'{s}.npz');np.testing.assert_array_equal(t['perts'],ctx['perts'][s]);truth[s]=torch.as_tensor(t['historical'],device='cuda')
    order=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))
    monitor=(order[:128],prepare(ep,ep.roots['fit'][order[:128]]))
    saved=torch.load(a.checkpoint,map_location='cuda',weights_only=True)
    result=dict(status='in_progress',graph_sha256=graph_receipt['graph_sha256'],parent_sha256=sha(a.checkpoint),
        protocol=dict(full=a.full,probe_epochs=a.probe_epochs,epochs=epochs if training_run else 0,updates_per_arm=14*epochs if training_run else 3,
            decoder_mode='signed_activity_unit_directions' if a.signed_activity else ('inherited_linear_gains_fixed_at_one' if a.preserve_factor_gains else 'free_linear_gains'),
            all_backbone_parameters_trainable=True,teacher_alignment=1.,AG_projection_bound=1.,
            readout='All 210 response-factor/gene-basis products and 13 mechanism channels enter one 64-unit dense hidden layer; paired SiLU and one output map; no output skip',
            initialization='FIT input RMS only, both feature blocks unit energy, initial mechanism pattern 50% of retrieved expression RMS; no response labels used',
            bounds='Absolute spectral norm <=1.5 on both decoder maps; fixed FIT-derived scale; no constraint on distance from initialization',
            controls='Same decoder, initialization, parent, Adam state, FIT/hiding streams and learning rates; zero mechanism versus real versus target-shuffled',
            learning_rate='Backbone continues at .0003 for epochs1-8 then .0001; new parameters .001 then .0003; integration uses same initial rates',
            selection='Fixed endpoint; integration gate uses FIT only; TUNE and HOLD reported, not used to choose/checkpoint/stop; HOLD development evidence'),arms={})
    target=a.out/(output_name+'.json')
    if not training_run:result['protocol']['updates_per_arm']=a.integration_steps
    if a.signed_activity:
        result['protocol'].update(initialization='FIT input RMS fixes a 25% per-query mechanism bound; signed gains initially share .05 total L1 budget; readout-aligned directions with small distinct perpendicular parts; no response targets used for calibration',
            channel_parameterization='Each free activity-column norm is replaced by a unit direction and signed gain, with total gain L1 <=1; same mixed hidden units, fixed inherited linear response map',
            learning_rate='Backbone .0003 with inherited moments; new directions/activity/output .001; new signed gains .05; all jointly optimized',
            bounds='Effective input/output spectral <=1.5; factor gains fixed at one; per-query activity prediction RMS <=25% of fixed FIT response RMS while channel RMS <=1')
    if a.reset_backbone_moments:
        result['protocol']['optimizer_intervention']='Clear inherited Adam moments and step counters; retain all weights, groups, rates, objective and matched data streams'
    if a.clean_prediction_only:
        if not a.reset_backbone_moments:p.error('Changed objective requires --reset-backbone-moments')
        result['protocol'].update(teacher_alignment=0.,objective='0.2 * unweighted mean (1 - deployed gene Pearson); no other loss',
            training_condition='Clean identity, ordinary query-excluded FIT donors, no random hiding; all modules jointly trainable',
            optimizer_intervention='Fresh Adam moments for the changed objective; same groups/rates and FIT order as the fresh-Adam full-objective control',
            interpretation='Joint finishing-regime test; objective terms, augmentation and reliability weighting change together, so this cannot isolate any single one')
    write=lambda:target.write_text(json.dumps(result,indent=2)+'\n')
    initial_decoder=None;calibration=None;per_scores={}
    for label in ('decoder_control','real','target_shuffled'):
        start=time.perf_counter();model,cfg=rg.model_for(123460,'regulatory',fit,ep,64,architecture='typed',distillation_weight=1.,initial_regulatory_share=.05,execution='resident')
        model.load_state_dict(saved['state_dict'],strict=True);opt=j.optimizer(model,cfg);opt.load_state_dict(copy.deepcopy(saved['optimizer']))
        if a.clean_prediction_only:cfg=dict(cfg,clean_prediction_only=True,alignment=0.)
        project_spectral_ball_(evidence_maps(model.core),1.)
        # A private initialization RNG prevents new modules changing training RNG.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(718181);torch.cuda.manual_seed(718181)
            model.activity=MechanismActivity(graph);model.activity.calibrate(order[:128])
            decoder_class=SignedActivitySharedDecoder if a.signed_activity else (CalibratedSharedMechanismDecoder if a.preserve_factor_gains else SharedMechanismDecoder)
            model.shared_decoder=decoder_class(ctx['decoder'],len(model.activity.outputs))
        if initial_decoder is None:
            model.eval()
            with torch.no_grad():
                query=model.query(ctx['student_features']['fit'][order[:128]],monitor[1])
                prior=model.log_temperature.clone();model.log_temperature.add_(np.log(j.a.POLICY['temperature_multiplier']))
                coeff,_=model.retrieve(query,ctx['student_features']['fit'][order[:128]],ctx['student_features']['fit'],keys,ctx['memory'],order[:128])
                model.log_temperature.copy_(prior)
                calibration=model.shared_decoder.calibrate(coeff,model.activity(order[:128]))
            initial_decoder=copy.deepcopy(model.shared_decoder.state_dict())
            result['calibration']=calibration
        else:model.shared_decoder.load_state_dict(initial_decoder,strict=True)
        model.activity.enabled=label!='decoder_control';model.activity.shuffled=label=='target_shuffled'
        backbone_groups=len(opt.param_groups)
        new_parameters=list(model.activity.parameters())+[p for n,p in model.shared_decoder.named_parameters() if n!='activity_gain']
        opt.add_param_group(dict(params=new_parameters,lr=.001,multiplier=1.,weight_decay=0.))
        if a.signed_activity:opt.add_param_group(dict(params=[model.shared_decoder.activity_gain],lr=.05,multiplier=1.,weight_decay=0.))
        inherited_optimizer=copy.deepcopy(opt.state_dict()) if a.reset_backbone_moments and label=='real' else None
        if a.reset_backbone_moments:opt.state.clear()
        actual=[id(p) for g in opt.param_groups for p in g['params'] if p.requires_grad]
        assert len(actual)==len(set(actual)) and set(actual)=={id(p) for p in model.parameters() if p.requires_grad}
        assert all(v.is_cuda for v in model.parameters()) and all(v.is_cuda for v in model.activity.buffers())
        arm=result['arms'][label]={};arm['initial'],initial=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        arm['initial_parameter_sha256']=j.state_hash(model.named_parameters())
        if label=='real':
            model.activity.enabled=False;_,off=evaluate(model,ctx,keys,shift,truth,monitor,offsets);model.activity.enabled=True
            ref=(off['fit']['prediction']-shift['fit'][monitor[0]]).square().mean().sqrt()
            arm['initial_mechanism_relative_RMS']=float((initial['fit']['prediction']-off['fit']['prediction']).square().mean().sqrt()/ref)
            if a.signed_activity:assert 0<arm['initial_mechanism_relative_RMS']<=.01251
            else:assert .49<arm['initial_mechanism_relative_RMS']<.51
        if a.signed_activity:arm['initial_decoder_geometry']=model.shared_decoder.geometry()
        order_rng=torch.Generator(device='cuda').manual_seed(123489);hide_rng=torch.Generator(device='cuda').manual_seed(130901)
        stream=hashlib.sha256();history=[];torch.cuda.manual_seed(343434)
        before={n:v.detach().clone() for n,v in model.named_parameters()}
        for epoch in range(1,epochs+1):
            model.train(not a.clean_prediction_only);lr=.0003 if epoch<=8 else .0001
            for group in opt.param_groups[:backbone_groups]:group['lr']=lr*group['multiplier']
            opt.param_groups[backbone_groups]['lr']=.001 if epoch<=8 else .0003
            if a.signed_activity:opt.param_groups[backbone_groups+1]['lr']=.05 if epoch<=8 else .015
            indices=torch.randperm(len(keys),device='cuda',generator=order_rng)
            if not training_run:indices=indices[:32*a.integration_steps]
            stream.update(indices.cpu().numpy().tobytes());losses={};norms=[];count=0;tick=time.perf_counter()
            for step,idx in enumerate(indices.split(128 if training_run else 32)):
                hidden=(torch.zeros(len(keys),dtype=torch.bool,device='cuda') if a.clean_prediction_only else j.r.hide_for(ep,idx,hide_rng,cfg))
                prepared=PreparedEpisodes(ep,[(idx,hidden)])
                stream.update(hidden.cpu().numpy().tobytes())
                total,parts=objective(model,ctx,fit,keys,idx,prepared,hidden,cfg,shift)
                term_gradients=None
                if inherited_optimizer is not None and epoch==1 and step==0:
                    parameters=[v for v in model.parameters() if v.requires_grad]
                    term_gradients={name:torch.autograd.grad(value,parameters,retain_graph=True,allow_unused=True)
                                    for name,value in parts.items()}
                if label!='decoder_control' and step==0 and epoch in (1,8,16,epochs):
                    named=[(n,v) for n,v in model.named_parameters() if n.startswith(('activity.','shared_decoder.'))]
                    gradients=torch.autograd.grad(parts['gene_correlation'],[v for n,v in named],retain_graph=True,allow_unused=True)
                    pressure={n:None if g is None else float(g.norm()) for (n,v),g in zip(named,gradients)}
                    assert all(pressure[n] is not None and pressure[n]>0 for n in ('activity.relation_logits','activity.process_source_logits','activity.output_logits','shared_decoder.input.weight','shared_decoder.output.weight'))
                    arm.setdefault('actual_expression_loss_gradients',{})[str(epoch)]=pressure
                    if a.signed_activity:
                        g=torch.autograd.grad(parts['gene_correlation'],model.shared_decoder.activity_gain,retain_graph=True)[0]
                        arm.setdefault('signed_gain_loss_gradients',{})[str(epoch)]=g.detach().cpu().tolist()
                opt.zero_grad(set_to_none=True);total.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);norms.append(float(norm))
                if term_gradients is not None:before_step=copy.deepcopy(model.state_dict())
                opt.step();model.core.constrain();project_spectral_ball_(evidence_maps(model.core),1.);model.shared_decoder.constrain()
                if term_gradients is not None:
                    named=[(n,v) for n,v in model.named_parameters() if v.requires_grad]
                    def directional_change():
                        delta=[v.detach()-before_step[n] for n,v in named]
                        return dict(parameter_update_norm=float(sum(d.square().sum() for d in delta).sqrt()),
                            weighted_loss_first_order_change={name:float(sum((g*d).sum() for g,d in zip(gs,delta) if g is not None))
                                                             for name,gs in term_gradients.items()})
                    pressure=dict(fresh_Adam=directional_change(),interpretation='Gradient dot actual constrained update on the identical FIT minibatch; negative means locally decreases that weighted loss')
                    after_step=copy.deepcopy(model.state_dict());after_optimizer=copy.deepcopy(opt.state_dict())
                    model.load_state_dict(before_step,strict=True);opt.load_state_dict(inherited_optimizer)
                    opt.step();model.core.constrain();project_spectral_ball_(evidence_maps(model.core),1.);model.shared_decoder.constrain()
                    pressure['inherited_Adam']=directional_change()
                    model.load_state_dict(after_step,strict=True);opt.load_state_dict(after_optimizer)
                    arm['matched_optimizer_pressure']=pressure
                    del term_gradients,before_step,after_step,after_optimizer,inherited_optimizer
                    inherited_optimizer=None
                if a.signed_activity:arm.setdefault('gain_updates',[]).append(dict(epoch=epoch,step=step+1,gains=model.shared_decoder.activity_gain.detach().cpu().tolist()))
                for name,value in parts.items():losses[name]=losses.get(name,0.)+len(idx)*float(value.detach())
                count+=len(idx);del total,parts
            row=dict(epoch=epoch,updates=len(norms),examples=count,losses={k:v/count for k,v in losses.items()},max_gradient_norm=max(norms),clipped_steps=sum(n>5 for n in norms),seconds=time.perf_counter()-tick)
            row['scores'],epoch_predictions=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
            if a.probe_epochs and label!='decoder_control':
                model.activity.enabled=False
                try:row['mechanism_disabled'],epoch_off=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
                finally:model.activity.enabled=True
                row['mechanism_prediction_RMS']={s:float((epoch_predictions[s]['prediction']-epoch_off[s]['prediction']).square().mean().sqrt()) for s in j.x.SPLITS}
                row['mechanism_relative_RMS']=row['mechanism_prediction_RMS']['fit']/float(ref)
                del epoch_off
            del epoch_predictions
            row['decoder_geometry']=model.shared_decoder.geometry()
            assert max(row['decoder_geometry'][k] for k in ('input_spectral','output_spectral'))<=1.50001
            history.append(row);arm['history']=history;write();print('EPOCH',label,json.dumps(row),flush=True)
            if training_run:
                torch.save(dict(state_dict=j.stage.cpu(model.state_dict()),optimizer=j.stage.cpu(opt.state_dict()),config=cfg,epoch=epoch,
                    graph_sha256=graph_receipt['graph_sha256'],activity_enabled=model.activity.enabled,activity_shuffled=model.activity.shuffled,decoder_mode=result['protocol']['decoder_mode']),a.out/(label+'_latest.pt'))
                print(f'::notice title=Shared decoder {label} epoch {epoch}::'+json.dumps(dict(scores=row['scores'],max_gradient_norm=row['max_gradient_norm'],seconds=row['seconds'])),flush=True)
        arm['after'],after=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        arm['parameter_update_norms']={prefix:float(torch.stack([(v.detach()-before[n]).square().sum() for n,v in model.named_parameters() if n.startswith(prefix)]).sum().sqrt()) for prefix in ('core.','activity.','shared_decoder.')}
        assert arm['parameter_update_norms']['core.']>0 and arm['parameter_update_norms']['shared_decoder.']>0
        if label=='real':
            assert arm['parameter_update_norms']['activity.']>0
            model.activity.enabled=False;arm['mechanism_disabled'],off=evaluate(model,ctx,keys,shift,truth,monitor,offsets);model.activity.enabled=True
            arm['mechanism_prediction_RMS']={s:float((after[s]['prediction']-off[s]['prediction']).square().mean().sqrt()) for s in j.x.SPLITS}
            arm['final_mechanism_relative_RMS']=arm['mechanism_prediction_RMS']['fit']/float(ref)
            if a.signed_activity:
                arm['max_per_query_mechanism_relative_RMS']={s:float((after[s]['prediction']-off[s]['prediction']).square().mean(1).sqrt().max()/model.shared_decoder.response_rms) for s in j.x.SPLITS}
                assert max(arm['max_per_query_mechanism_relative_RMS'].values())<=.2501
            arm['mechanism_remains_substantial']=arm['final_mechanism_relative_RMS']>=.05
            # This is a PRE-FLIGHT launch gate. A trained model suppressing its
            # evidence is a scientific result, not a reason to discard its run.
            if not training_run and not a.signed_activity:assert arm['mechanism_remains_substantial'],'Mechanism became effectively silent during pre-flight'
            arm['FIT_loss_improved']=arm['after']['fit_PD']>arm['initial']['fit_PD']
        if a.probe_epochs:
            # Separate the new nonlinear readout from the updated backbone.
            # The baseline factor sum keeps the entire trained AG backbone.
            original=model.shared_decoder.forward
            model.shared_decoder.forward=lambda coeff,activity:2*coeff@ctx['decoder'].T
            try:arm['inherited_decoder'],inherited=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
            finally:model.shared_decoder.forward=original
            arm['new_decoder_prediction_RMS']={s:float((after[s]['prediction']-inherited[s]['prediction']).square().mean().sqrt()) for s in j.x.SPLITS}
            del inherited
        arm['training_stream_sha256']=stream.hexdigest();arm['AG_map_geometry']=map_geometry(evidence_maps(model.core))
        checkpoint_path=a.out/(label+('_probe' if a.probe_epochs else ('_full' if a.full else ''))+'.pt')
        torch.save(dict(state_dict=j.stage.cpu(model.state_dict()),optimizer=j.stage.cpu(opt.state_dict()),config=cfg,graph_sha256=graph_receipt['graph_sha256'],activity_enabled=model.activity.enabled,activity_shuffled=model.activity.shuffled,decoder_mode=result['protocol']['decoder_mode']),checkpoint_path)
        arm['checkpoint_sha256']=sha(checkpoint_path)
        # Strict reload and score replay catches unsaved calibration/state errors.
        model.load_state_dict(torch.load(checkpoint_path,map_location='cuda',weights_only=True)['state_dict'],strict=True)
        replay,_=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        assert max(abs(replay[k]-arm['after'][k]) for k in replay)<3e-7
        arm['replay_verified']=True;arm['seconds']=time.perf_counter()-start
        for s in j.x.SPLITS:per_scores[label+'_'+s]=after[s]['pd'].cpu().numpy()
        write();print('ARM_COMPLETE',label,json.dumps(arm['after']),flush=True)
        del model,opt,before,initial,after;gc.collect();torch.cuda.empty_cache()
    assert len({arm['training_stream_sha256'] for arm in result['arms'].values()})==1
    assert len({arm['initial_parameter_sha256'] for arm in result['arms'].values()})==1
    result.update(status='complete',seconds=time.perf_counter()-started,peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                  ready_for_full_run=result['arms']['real']['FIT_loss_improved'] and not a.signed_activity)
    np.savez_compressed(a.out/('probe_scores.npz' if a.probe_epochs else ('full_scores.npz' if a.full else 'integration_scores.npz')),**per_scores)
    write();print('COMPLETE',result['seconds'],result['ready_for_full_run'],flush=True)


if __name__=='__main__':main()

