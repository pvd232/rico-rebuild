"""Capped matched directed-activity comparison; exact artifacts and diagnostics."""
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
from rico.domain.archive.joint_process_activity import JointProcessCore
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
    parser.add_argument('--steps',type=int,default=4)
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
                shared_core_sha256=sha(inspect.getfile(JointProcessCore)),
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
    ctx=dict(ctx,graph={s:prepare(ep,ep.roots[s]) for s in j.x.SPLITS})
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
    for label in ('hetero_continuation','direct','directed','rewired'):
        arm_start=time.perf_counter()
        model,cfg=j.model_for(123460,'hetero',fit,ep,64)
        model.load_state_dict(saved['state_dict'],strict=True)
        opt=j.optimizer(model,cfg);opt.load_state_dict(copy.deepcopy(saved['optimizer']))
        original={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
        JointProcessCore.attach(model.core,None,root_to_row)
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
        if label!='hetero_continuation':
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
        if label=='hetero_continuation':
            assert abs(arm['initial']['tune_PD']-.6625077597087649)<2e-7
            assert abs(arm['initial']['hold_PD']-.6188527202431726)<2e-7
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
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            grad={n:float(p.grad.detach().norm()) if p.grad is not None else None for n,p in activity.named_parameters()} if activity else {}
            if activity:
                assert grad['program']>0 and grad['seed_logits']>0
                if label!='direct':assert grad['relation_logits']>0 and grad['propagation_logit']>0
            opt.step();model.core.constrain()
            row=dict(step=step+1,losses={k:float(v.detach()) for k,v in parts.items()},total=float(total.detach()),
                     gradient_norm=float(norm),activity_gradients=grad)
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
                              all_prior_buffers_on_gpu=True,explicit_two_step_state_updates=True))
    write();print('COMPLETE',result['seconds'],flush=True)


if __name__=='__main__':main()
