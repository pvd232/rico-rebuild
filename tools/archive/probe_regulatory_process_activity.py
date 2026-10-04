"""Capped joint AG regulatory graph + directed process input integration check."""
import argparse
import copy
import gzip
import inspect
import json
from pathlib import Path
import time

import numpy as np
import torch

from probe_joint_process_activity import PreparedEpisodes, evaluate, objective, prepare, sha
from rico.domain.archive.directed_process_activity import DirectedProcessActivity, propagate_activity
from rico.domain.archive.regulatory_process_activity import RegulatoryProcessCore
from rico.domain.regulatory_response_graph import RegulatoryEpisodes
from rico.domain.resident_regulatory_graph import ResidentRegulatoryEpisodes
from rico.experiments.archive import direct_mil_regulatory_graph as rg
from rico.experiments.archive import direct_mil_joint_hetero as j


def toy_verification():
    device = 'cuda'
    matrix = torch.sparse_coo_tensor(torch.tensor([[1, 2], [0, 1]], device=device),
                                    torch.ones(2, device=device), (3, 3)).coalesce().to_sparse_csr()
    seed = torch.tensor([[-1., 0., 0.]], device=device, requires_grad=True)
    coeff = torch.tensor(.5, device=device, requires_grad=True)
    state = propagate_activity(seed, [matrix], [coeff], .4, 2)
    expected = torch.tanh(.2 * torch.tanh(.2 * torch.tanh(seed[0, 0])))
    torch.testing.assert_close(state[0, 2], expected)
    assert float(propagate_activity(seed, [matrix], [coeff], .4, 1)[0, 2]) == 0.
    backward = propagate_activity(torch.tensor([[0., 0., -1.]], device=device), [matrix], [coeff], .4, 2)
    assert float(backward[0, 0]) == 0.
    inhibitory = propagate_activity(seed, [matrix], [-coeff], .4, 1)
    assert float(inhibitory[0, 1]) > 0.
    ds, dc = torch.autograd.grad(state[0, 2], [seed, coeff])
    assert float(ds[0, 0]) > 0 and float(dc.abs()) > 0
    cycle = torch.sparse_coo_tensor(torch.tensor([[1, 2, 0], [0, 1, 2]],device=device),
                                    torch.ones(3,device=device),(3,3)).coalesce().to_sparse_csr()
    bounded = propagate_activity(seed.detach(), [cycle], [torch.tensor(1.,device=device)], .8, 40)
    assert bool(torch.isfinite(bounded).all()) and float(bounded.abs().max()) <= 1.
    return dict(two_hop_value=float(state[0,2].detach()), expected=float(expected.detach()),
                reverse_flow_zero=True, one_hop_distal_zero=True, inhibitory_sign=True,
                source_gradient=float(ds[0,0]), coupling_gradient=float(dc), cycle_bound=True)


@torch.no_grad()
def real_witness(activity, graph, folder):
    seeds = {}
    for q, node in zip(graph['seed_query'],graph['seed_node']):
        if graph['splits'][q] == 'fit':
            seeds.setdefault(int(node),set()).add(int(q))
    matrices=[getattr(activity,f'real_adjacency_{r}') for r in range(4)]
    coefficients=activity.coefficients();rho=.8*activity.propagation_logit.sigmoid()
    for edge,(s,t,r) in enumerate(zip(graph['edge_source'],graph['edge_target'],graph['edge_role'])):
        if r == 0 or graph['output_group'][t] < 0:
            continue
        candidates=seeds.get(int(s),set())-seeds.get(int(t),set())
        if not candidates:
            continue
        q=min(candidates);take=activity.seed_query==q
        seed=activity.seed_value.new_zeros(activity.n_states).index_add(0,activity.seed_node[take],
                       activity.seed_value[take]*activity.seed_effects()[activity.seed_role[take]])[None]
        before=propagate_activity(seed,matrices,coefficients,rho,2)
        if abs(float(before[0,t]))<1e-7:
            continue
        other=graph['edge_role']==r;other[edge]=False
        indices=torch.as_tensor(np.stack([graph['edge_target'][other],graph['edge_source'][other]]),device='cuda')
        values=torch.as_tensor(graph['edge_weight'][other],device='cuda')
        cut=torch.sparse_coo_tensor(indices,values,(activity.n_states,activity.n_states),device='cuda').coalesce().to_sparse_csr()
        changed=list(matrices);changed[int(r)]=cut
        after=propagate_activity(seed,changed,coefficients,rho,2)
        difference=float(before[0,t]-after[0,t])
        if abs(difference)<1e-8:
            continue
        with gzip.open(folder/'edge_witnesses.jsonl.gz','rt') as f:
            witness=next(row for row in map(json.loads,f) if row['edge']==edge)
        return dict(perturbation=str(graph['perturbations'][q]),hgnc_id=str(graph['hgnc_ids'][q]),
                    **witness, destination_seed=float(seed[0,t]),
                    destination_state=float(before[0,t]),state_with_edge_cut=float(after[0,t]),
                    edge_cut_change=difference)
    raise AssertionError('No witnessed intervention-to-downstream effect verified')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=1)
    parser.add_argument('--regulatory-assets',type=Path,required=True)
    args=parser.parse_args();assert 1<=args.steps<=13
    start=time.perf_counter()
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False)
    j.stage.d.PRESERVE_QUERY_CORE=True;j.c.base.seed_all(123460)
    receipt=json.loads((args.assets/'graph_receipt.json').read_text())
    assert sha(args.assets/'directed_process_graph.npz')==receipt['graph_sha256']
    with np.load(args.assets/'directed_process_graph.npz',allow_pickle=False) as z:
        graph={k:z[k] for k in z.files}
    result=dict(status='in_progress',graph_sha256=receipt['graph_sha256'],
                original_checkpoint_sha256=sha(args.checkpoint),script_sha256=sha(__file__),
                module_sha256=sha(inspect.getfile(DirectedProcessActivity)),
                shared_core_sha256=sha(inspect.getfile(RegulatoryProcessCore)),
                helper_sha256=sha(inspect.getfile(objective)),
                toy_verification=toy_verification(),protocol=dict(steps=args.steps,batch_size=128,
                seed=123460,learning_rate=.0003,teacher_alignment='inherited unchanged',
                objective='Deployed gene-Pearson readout; inherited coefficient/alignment/reconstruction/metric losses',
                joint='All previously trainable backbone/student/scorer parameters remain trainable',
                sharing=receipt['sharing'],null=receipt['null_semantics'],
                calibration='FIT median nonzero initial message sets typical 2% hidden contribution; smooth radial bound; per-query amplitudes preserved',
                selection='Fixed updates; no TUNE/HOLD selection; HOLD remains development evidence'),
                graph=receipt,arms={})
    out=args.assets/'comparison.json'
    write=lambda:out.write_text(json.dumps(result,indent=2)+'\n')
    write()
    ctx,_,fit,ep,keys,shift,_=j.context(j.ASSETS)
    ag_receipt_path=args.regulatory_assets/'asset_receipt.json'
    assert sha(ag_receipt_path)=='a03feb053398b3e9ae09005ddb407f8b3db2d5da784fb23dc92ab10e60ff7846'
    ag_receipt=json.loads(ag_receipt_path.read_text())
    assert ag_receipt['schema']=='rico.regulatory_element_context.v2'
    feature_path=args.regulatory_assets/'regulatory_features.npz'
    assert sha(feature_path)==ag_receipt['assets']['regulatory_features.npz']
    with np.load(feature_path,allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    np.testing.assert_array_equal(data['hgnc_ids'],j.c.load(j.ASSETS/'assets/ag_normalization.npz')['hgnc_ids'])
    for name in ('profiles','element_profiles','measured','edge_features','availability',
                 'occupancy_profiles','context_occupancy_profiles','region_log_length'):
        data[name]=torch.as_tensor(data[name],device='cuda')
    ep=ResidentRegulatoryEpisodes.from_episode(RegulatoryEpisodes(ep,data),64)
    ctx=dict(ctx,graph=ep.fixed_descriptors)
    result['regulatory_graph']=dict(asset_receipt_sha256=sha(ag_receipt_path),
        features_sha256=sha(feature_path),coverage=ag_receipt['coverage'],
        relations=rg.RELATIONS,core='RegulatoryProcessCore(ResidentTypedRegulatoryCore)',
        fusion='Process message and complete AG graph meet in shared student preactivation',
        limitation='No explicit process-to-TF mechanistic bridge is asserted')
    (args.assets/'regulatory_asset_receipt.json').write_text(ag_receipt_path.read_text())
    result['resident_source_sha256']=sha(inspect.getfile(RegulatoryProcessCore.__bases__[0]))
    ctx['decoder']=torch.as_tensor(ctx['decoder'],device='cuda')
    shift={s:torch.as_tensor(v,device='cuda') for s,v in shift.items()}
    for s in j.x.SPLITS:
        np.testing.assert_array_equal(graph['perturbations'][graph['splits']==s],ctx['perts'][s])
    all_roots=torch.cat([ep.roots[s] for s in j.x.SPLITS])
    root_to_row=torch.full((len(ep.row),),-1,dtype=torch.long,device='cuda')
    root_to_row[all_roots]=torch.arange(len(all_roots),device='cuda')
    truth={}
    for s in j.x.SPLITS:
        target=j.c.load(j.r.SOURCE/'truth'/f'{s}.npz')
        np.testing.assert_array_equal(target['perts'],ctx['perts'][s])
        truth[s]=torch.as_tensor(target['historical'],device='cuda')
    saved=torch.load(args.checkpoint,map_location='cuda',weights_only=True)
    fit_rows=torch.as_tensor(np.flatnonzero(graph['splits']=='fit'),device='cuda')
    covered=torch.as_tensor(graph['coverage'],device='cuda')
    batches=None;score_arrays={};initial_program_hash=None;initial_coverage={}
    for label in ('ag_continuation','directed','rewired'):
        arm_start=time.perf_counter()
        model,cfg=rg.model_for(123460,'regulatory',fit,ep,64,architecture='typed',
                               distillation_weight=1.,initial_regulatory_share=.05,execution='resident')
        model.load_state_dict(saved['state_dict'],strict=True)
        opt=j.optimizer(model,cfg);opt.load_state_dict(copy.deepcopy(saved['optimizer']))
        original={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
        RegulatoryProcessCore.attach(model.core,None,root_to_row)
        if batches is None:
            order=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))
            gen=torch.Generator(device='cuda').manual_seed(142331)
            batches=[(order[i*128:(i+1)*128],None) for i in range(args.steps)]
            batches=[(idx,j.r.hide_for(ep,idx,gen,cfg)) for idx,_ in batches]
            prepared=PreparedEpisodes(ep,batches)
            monitor=(batches[0][0],prepare(ep,ep.roots['fit'][batches[0][0]]))
            score_arrays['fit_monitor_indices']=monitor[0].cpu().numpy()
            model.eval()
            with torch.no_grad():
                reference_norm=float(model.core.preactivation(ctx['student_features']['fit'],ctx['graph']['fit']).norm(dim=1).median())
            result['fit_hidden_reference_norm']=reference_norm
        arm=result['arms'][label]=dict(steps=[])
        activity=None
        if label!='ag_continuation':
            activity=DirectedProcessActivity(graph,model.core.graph_input.out_features,reference_norm,label)
            current_hash=j.state_hash(activity.named_parameters())
            if initial_program_hash is None:initial_program_hash=current_hash
            else:assert current_hash==initial_program_hash
            own_coverage=torch.as_tensor(graph['direct_coverage'] if label=='direct' else graph['coverage'],device='cuda')
            activity.calibrate(fit_rows,own_coverage)
            model.core.process_activity=activity;model.core.process_enabled=True
            opt.add_param_group(dict(params=list(activity.parameters()),lr=.0003,multiplier=1.,weight_decay=0.))
            assert all(x.is_cuda for x in activity.parameters()) and all(x.is_cuda for x in activity.buffers())
            if label=='directed':result['real_route_verification']=real_witness(activity,graph,args.assets)
            with torch.no_grad():
                messages=activity(torch.arange(len(all_roots),device='cuda'))
                norms=messages.norm(dim=1)/reference_norm
                actual=norms>1e-9
                assert not bool((actual & ~own_coverage).any()), 'Activity outside structural coverage'
                initial_coverage[label]=actual.cpu().numpy()
                if label=='rewired':
                    np.testing.assert_array_equal(initial_coverage['directed'],initial_coverage['rewired'])
                torch.testing.assert_close(norms[fit_rows][actual[fit_rows]].median(),norms.new_tensor(.02),atol=2e-6,rtol=1e-4)
                assert float(norms.max())<.1
                arm['initially_cancelled_inputs']=graph['perturbations'][(own_coverage & ~actual).cpu().numpy()].tolist()
                arm['initial_scale']=dict(fit_median_fraction=float(norms[fit_rows][actual[fit_rows]].median()),
                                          all_max_fraction=float(norms.max()),fit_rms_fraction=float(norms[fit_rows].square().mean().sqrt()),
                                          calibration=float(activity.calibration))
            arm['parameters']=sum(p.numel() for p in activity.parameters())
            activity.clear_cache()
        ids=[id(p) for g in opt.param_groups for p in g['params'] if p.requires_grad]
        assert len(ids)==len(set(ids)) and set(ids)=={id(p) for p in model.parameters() if p.requires_grad}
        for g in opt.param_groups:g['lr']=.0003*g['multiplier']
        arm['initial'],initial_arrays=evaluate(model,ctx,keys,shift,truth,monitor)
        if label=='ag_continuation':
            reference=json.loads((args.checkpoint.parent/'result.json').read_text())
            assert sha(args.checkpoint)==reference['checkpoint_sha256']
            for split in ('tune','hold'):
                assert abs(arm['initial'][split+'_PD']-reference[split+'_PD'])<3e-7
            result['reference_result']=reference
            # Independent reference graph implementation verifies the new
            # resident relation-disable operation before using it as a control.
            pack=ep.reference_fields(monitor[1]['packs'][0])
            with torch.no_grad():
                encoded,gates=model.core.all_evidence()
                for enabled in (True,False):
                    model.core.active[8:]=[enabled]*4
                    torch.testing.assert_close(model.core.one_resident(pack,encoded,gates),
                                               model.core.one(pack,False),rtol=2e-4,atol=2e-6)
                model.core.active[8:]=[True]*4
            result['resident_AG_on_off_reference_parity']=True
        torch.cuda.manual_seed(343434)
        for step,(idx,hidden) in enumerate(batches):
            model.train()
            if activity:activity.clear_cache()
            total,parts=objective(model,ctx,fit,keys,idx,prepared,hidden,cfg,shift)
            if step==0 and label=='directed':
                pressure={}
                for name,term in parts.items():
                    grads=torch.autograd.grad(term,[activity.gain_logit,activity.propagation_logit,activity.relation_logits],retain_graph=True,allow_unused=True)
                    pressure[name]=[(-g.detach()).cpu().tolist() if g is not None else None for g in grads]
                arm['signed_loss_pressure']=dict(parameters=['gain_logit','propagation_logit','relation_logits'],negative_derivatives=pressure)
            before={n:p.detach().clone() for n,p in activity.named_parameters()} if activity else {}
            opt.zero_grad(set_to_none=True);total.backward()
            joint_gradients={}
            for prefix in ('core.region_encoder.','core.occupancy_encoder.','core.cis_encoder.',
                           'core.layers.','core.student.'):
                terms=[p.grad.detach().square().sum() for n,p in model.named_parameters()
                       if n.startswith(prefix) and p.grad is not None]
                joint_gradients[prefix]=float(torch.stack(terms).sum().sqrt()) if terms else 0.
            assert all(v>0 for v in joint_gradients.values()), joint_gradients
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            grad={n:float(p.grad.detach().norm()) if p.grad is not None else None for n,p in activity.named_parameters()} if activity else {}
            if activity:
                assert grad['program']>0 and grad['seed_logits']>0
                if label!='direct':assert grad['relation_logits']>0 and grad['propagation_logit']>0
            opt.step();model.core.constrain()
            row=dict(step=step+1,losses={k:float(v.detach()) for k,v in parts.items()},total=float(total.detach()),
                     gradient_norm=float(norm),activity_gradients=grad,joint_gradients=joint_gradients)
            if activity:
                row['optimizer_update_norms']={n:float((p.detach()-before[n]).norm()) for n,p in activity.named_parameters()}
            arm['steps'].append(row);write()
            print(label,json.dumps(row),flush=True)
        if activity:activity.clear_cache()
        arm['after'],after_arrays=evaluate(model,ctx,keys,shift,truth,monitor)
        arm['shared_parameter_update_norm']=float(torch.stack([(p.detach()-original[n]).square().sum()
                                       for n,p in model.named_parameters() if n in original]).sum().sqrt())
        assert arm['shared_parameter_update_norm']>0
        for s in j.x.SPLITS:
            score_arrays[label+'_'+s]=after_arrays[s]['pd'].cpu().numpy()
            score_arrays[label+'_initial_'+s]=initial_arrays[s]['pd'].cpu().numpy()
        if activity:
            model.core.process_enabled=False
            arm['input_disabled'],disabled=evaluate(model,ctx,keys,shift,truth,monitor)
            arm['disabled_prediction_rms']={s:float((after_arrays[s]['prediction']-disabled[s]['prediction']).square().mean().sqrt()) for s in j.x.SPLITS}
            for s in j.x.SPLITS:score_arrays[label+'_disabled_'+s]=disabled[s]['pd'].cpu().numpy()
            model.core.process_enabled=True
            if label!='direct':
                activity.set_mode('direct')
                arm['propagation_disabled'],cut=evaluate(model,ctx,keys,shift,truth,monitor)
                arm['propagation_prediction_rms']={s:float((after_arrays[s]['prediction']-cut[s]['prediction']).square().mean().sqrt()) for s in j.x.SPLITS}
                for s in j.x.SPLITS:score_arrays[label+'_propagation_disabled_'+s]=cut[s]['pd'].cpu().numpy()
                activity.set_mode(label)
            arm['learned_couplings']=activity.coefficients().detach().cpu().tolist()
            arm['seed_effects']=activity.seed_effects().detach().cpu().tolist()
            arm['propagation_rho']=float(.8*activity.propagation_logit.detach().sigmoid())
            arm['max_gain_fraction']=float(.1*activity.gain_logit.detach().sigmoid())
            with torch.no_grad():arm['final_program_frobenius']=float(activity.program.norm())
        if label=='directed':
            before_ablation=j.state_hash(model.state_dict().items())
            model.core.active[8:]=[False]*4
            arm['AG_relations_disabled'],ag_off=evaluate(model,ctx,keys,shift,truth,monitor)
            arm['AG_disabled_prediction_rms']={s:float((after_arrays[s]['prediction']-ag_off[s]['prediction']).square().mean().sqrt()) for s in j.x.SPLITS}
            assert arm['AG_disabled_prediction_rms']['fit']>1e-6
            assert arm['disabled_prediction_rms']['fit']>1e-6
            for split in j.x.SPLITS:score_arrays[label+'_AG_disabled_'+split]=ag_off[split]['pd'].cpu().numpy()
            model.core.active[8:]=[True]*4
            restored,restored_arrays=evaluate(model,ctx,keys,shift,truth,monitor)
            arm['AG_restore_prediction_max_abs']={}
            for split in j.x.SPLITS:
                left,right=after_arrays[split]['prediction'],restored_arrays[split]['prediction']
                arm['AG_restore_prediction_max_abs'][split]=float((left-right).abs().max())
                # CUDA segmented reductions can vary at float32 rounding scale.
                # Assert exact saved state, and record rather than hide the
                # measured prediction replay error.
                torch.testing.assert_close(left,right,rtol=1e-6,atol=5e-7)
            assert before_ablation==j.state_hash(model.state_dict().items())
            arm['AG_restore_state_exact']=True
        path=args.assets/(label+'.pt')
        torch.save(dict(state_dict=j.stage.cpu(model.state_dict()),optimizer=j.stage.cpu(opt.state_dict()),
                        steps=args.steps,arm=label,graph_sha256=receipt['graph_sha256']),path)
        arm['checkpoint_sha256']=sha(path);arm['seconds']=time.perf_counter()-arm_start
        print('ARM_COMPLETE',label,json.dumps(arm['after']),flush=True);write()
        del model,opt,original,activity
    np.savez_compressed(args.assets/'per_perturbation_scores.npz',**score_arrays)
    result.update(status='complete',seconds=time.perf_counter()-start,max_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                  checks=dict(original_checkpoint_reproduced=True,actual_route_edge_cut=True,
                              directed_vs_rewired_coverage_matched=True,fit_median_scale_matched=True,
                              finite_gradients_and_coupling_updates=True,optimizer_coverage=True,
                              all_prior_buffers_on_gpu=True,explicit_two_step_state_updates=True,
                              complete_AG_core_present=True,AG_and_process_prediction_sensitivity=True,
                              nonzero_AG_encoder_and_process_gradients=True))
    write();print('COMPLETE',result['seconds'],flush=True)


if __name__=='__main__':main()
