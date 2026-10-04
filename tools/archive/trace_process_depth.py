"""GPU depth trace and leakage-free, equally fitted activity readouts."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from rico.domain.archive.mechanism_activity import MechanismActivity
from rico.domain.archive.shared_process_programs import ProcessPrograms

DEPTHS=(0,1,2,4,8,12)
ROOT=Path('/home/machina/rico-controlstate-stopping-experiment')
FRESH=ROOT/'direct_mil_fresh_process_depth/36786631837-1'
MATURE=ROOT/'direct_mil_process_programs/36780362934-1/program_real.pt'
GRAPH=ROOT/'direct_mil_mechanisms/36715056818-1/mechanism_graph.npz'
TRUTH=ROOT/'direct_mil_external_splits/36560927982-1/expanded/truth'
EXPECTED=dict(graph='bf5ea1c8aabe70df381d64f1ceb98a7dd94800a656db3b2ed3433e17d230abb5',
    fresh='757963132a10b41d8daf5cf7cb07baf1f5567bbc89714fbf2edd5cae71e1911b',
    one_pass='c6384676075e9a577216505046fc47d7eafa783ddeaf9dbb4cecd202ea671fc7',
    mature='e459d8550b5bdd8cc486e0a07d3b236e56c74264a66820fce3847626be7c2b00')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def pd(x,y):
    x=x-x.mean(-1,keepdim=True);y=y-y.mean(-1,keepdim=True)
    return (x*y).sum(-1)/(x.norm(dim=-1)*y.norm(dim=-1)).clamp_min(1e-8)


def write(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)


def load_program(graph,label):
    path={'fresh':FRESH/'zero_update_initialization.pt','one_pass':FRESH/'propagated_real.pt','mature':MATURE}[label]
    assert sha(path)==EXPECTED[label]
    saved=torch.load(path,map_location='cuda',weights_only=True)
    if label=='fresh':assert saved['training_updates']==0
    base=MechanismActivity(graph);base.execution='fused'
    prefix='activity.' if label=='fresh' else 'activity.base.'
    base.load_state_dict({k[len(prefix):]:v for k,v in saved['state_dict'].items() if k.startswith(prefix)},strict=True)
    program=ProcessPrograms(base,graph,1)
    if label!='fresh':
        torch.testing.assert_close(program.program_seed_nodes,saved['state_dict']['activity.program_seed_nodes'],rtol=0,atol=0)
    return program,dict(path=str(path),sha256=EXPECTED[label],readout_validation_eligible=label=='fresh')


@torch.no_grad()
def trace(program,graph,queries,keep_process=False,transport=True):
    b=program.base;rho=.8*b.propagation_logit.sigmoid()
    eg=b.coefficients()[b.edge_role]*b.edge_weight*torch.where(b.edge_unknown,b.source_gains()[b.edge_source],1.)
    row_bound=eg.new_zeros(b.n_states).index_add(0,b.edge_target,eg.abs())
    component_mask=torch.zeros(b.n_states,device='cuda',dtype=torch.bool);component_mask[b.component_target]=True
    contraction=rho*(row_bound+.5*component_mask)
    mass=np.ones(b.n_states,np.float32)
    for i,name in enumerate(b.names):
        if name!='complex_required_component':np.add.at(mass,graph[f'edge_{i}_index'][1],np.abs(graph[f'edge_{i}_weight']))
    denominator=torch.as_tensor(mass,device='cuda')
    raw_edge_mass=b.edge_weight.abs()*denominator[b.edge_target]
    stats={k:[] for k in DEPTHS};last_increment=[];infinity_increments=[];pooling_error=0.
    process={k:[] for k in DEPTHS};pooled={k:[] for k in DEPTHS}
    totals={k:[] for k in DEPTHS}
    for ix in queries.split(128):
        seed=b.process_seed(ix,program.program_seed_nodes);h0=seed.tanh();previous=None
        def observer(k,state):
            nonlocal previous
            if k>0:
                step=(state-previous).abs().amax()
                infinity_increments.append(torch.stack((step.new_tensor(k),step)))
                if k==12:last_increment.append(step)
            if k in DEPTHS:
                x=state.index_select(1,program.process_nodes)
                mean=x.new_zeros((len(x),len(program.pool_count))).index_add(1,program.pool_index,x)/program.pool_count
                pooled[k].append(mean)
                if keep_process:process[k].append(x)
                energy=state.square().sum();initial=h0.square().sum()
                process_energy=x.square().sum();projection_energy=(mean.square()*program.pool_count).sum()
                grouped_abs=x.new_zeros(mean.shape).index_add(1,program.pool_index,x.abs())
                net_abs=(mean.abs()*program.pool_count).sum()
                vals=[energy,initial,(state-h0).square().sum(),state.masked_fill(seed!=0,0.).square().sum(),
                    process_energy,projection_energy,grouped_abs.sum(),net_abs,
                    (state.abs()>.95).sum().to(state.dtype),(state.abs()>1e-8).sum().to(state.dtype),
                    state.new_tensor(state.numel()),(state-previous).square().sum() if k else energy.new_zeros(())]
                stats[k].append(torch.stack(vals))
                if transport:
                    src=state.index_select(1,b.edge_source)
                    msg=src*eg
                    incoming=state.new_zeros(state.shape).index_add(1,b.edge_target,msg)
                    active_mass=state.new_zeros(state.shape).index_add(1,b.edge_target,(src.abs()>1e-8)*raw_edge_mass)
                    reachable=active_mass>0
                    retention=(1.+active_mass)/denominator[None]
                    totals[k].append(torch.stack((msg.abs().sum(),incoming.abs().sum(),
                        retention.masked_fill(~reachable,0.).sum(),reachable.sum().to(state.dtype),
                        (rho*incoming).square().sum())))
            previous=state
        final=b.states(ix,seed=seed,observer=observer)
        # Compare the observer's pooled endpoint against the production API.
        if int(ix[0])==int(queries[0]):
            ref=program.pool_states(final)
            captured=F.normalize(pooled[12][-1],dim=1,eps=1e-8)
            pooling_error=float((captured-ref).abs().max())
            torch.testing.assert_close(captured,ref,rtol=2e-6,atol=1e-9)
    summary={}
    for k in DEPTHS:
        v=torch.stack(stats[k]).sum(0)
        entry=dict(state_RMS=float((v[0]/v[10]).sqrt()),relative_change_from_seed=float((v[2]/v[1].clamp_min(1e-30)).sqrt()),
            unseeded_state_norm_relative_to_seed=float((v[3]/v[1].clamp_min(1e-30)).sqrt()),
            process_projection_energy_retained=float(v[5]/v[4].clamp_min(1e-30)),
            process_pooling_signed_mass_retained=float(v[7]/v[6].clamp_min(1e-30)),
            saturation_fraction_all_states=float(v[8]/v[10]),active_state_count=int(v[9]),
            last_update_norm_relative_to_state=float((v[11]/v[0].clamp_min(1e-30)).sqrt()))
        if transport:
            t=torch.stack(totals[k]).sum(0)
            entry.update(ordinary_message_signed_mass_retained=float(t[1]/t[0].clamp_min(1e-30)),
                mean_active_denominator_ratio=float(t[2]/t[3].clamp_min(1)),
                ordinary_incoming_norm_relative_to_seed=float((t[4]/v[1].clamp_min(1e-30)).sqrt()))
        summary[str(k)]=entry
    increments=torch.stack(infinity_increments)
    linf=float(contraction.max())
    result=dict(depths=summary,rho=float(rho),fixed_parameter_Linf_contraction_upper_bound=linf,
        max_abs_increment_by_step={str(k):float(increments[increments[:,0]==k,1].max()) for k in range(1,13)},
        depth12_fixed_point_error_Linf_upper_bound=float(torch.stack(last_increment).max())*linf/(1-linf),
        fixed_point_bound_scope='State iteration for fixed parameters and intervention; floating-point measurement of an exact-arithmetic bound. Does not bound normalized pooled features or expression error.',
        queries=len(queries),states=b.n_states,process_states=len(program.process_nodes),groups=len(program.pool_count),
        observer_endpoint_pooling_parity=True,observer_pooling_max_abs_error=pooling_error)
    return result,{k:torch.cat(v) for k,v in process.items() if v},{k:torch.cat(v) for k,v in pooled.items()}


@torch.no_grad()
def kernel_geometry(kernel):
    n=len(kernel);diag=kernel.diag().clamp_min(0);active=diag>1e-16
    norm=diag.sqrt().clamp_min(1e-8);cos=kernel/norm[:,None]/norm[None]
    count=active.sum();pair_count=(count*(count-1)).clamp_min(1)
    centered=kernel-kernel.mean(0)[None]-kernel.mean(1)[:,None]+kernel.mean()
    trace=centered.diag().sum().clamp_min(0)
    return dict(nonzero_queries=int(count),mean_pairwise_cosine=float((cos.sum()-cos.diag().sum())/pair_count),
        centered_participation_rank=float(trace.square()/centered.square().sum().clamp_min(1e-30)),
        norm_quantiles=torch.quantile(diag[active].sqrt(),diag.new_tensor([0.,.1,.5,.9,1.])).cpu().tolist())


@torch.no_grad()
def ridge_predict(kernel,train,test,y):
    kt=kernel[train][:,train];ke=kernel[test][:,train]
    mu=kt.mean(0);grand=mu.mean()
    kt=kt-mu[None]-mu[:,None]+grand
    ke=ke-mu[None]-ke.mean(1,keepdim=True)+grand
    scale=kt.diag().mean().clamp_min(1e-8)
    kt=kt/scale;ke=ke/scale
    mean=y[train].mean(0);centered=y[train]-mean
    chol,info=torch.linalg.cholesky_ex(kt+.01*len(train)*torch.eye(len(train),device='cuda'))
    torch._assert_async((info==0).all(),'Ridge Cholesky failed')
    pred=ke@torch.cholesky_solve(centered,chol)+mean
    return pred


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    assert sha(GRAPH)==EXPECTED['graph'];graph=dict(np.load(GRAPH,allow_pickle=False))
    result=dict(status='running',revision=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        graph_sha256=EXPECTED['graph'],device=torch.cuda.get_device_name(),
        protocol=dict(depths=DEPTHS,readout='Centered linear kernel ridge, lambda .01, training-kernel mean diagonal scaled to one; fitted intercept, all 5000 genes, no response compression.',
            validation='Fixed 80/20 identity split within FIT, seed829711; primary activity parameters are zero-update and have never seen response targets. Trained states are geometry-only.',
            external_scores='Same readout procedure refitted on all FIT for TUNE and HOLD reporting; no depth, regularization, or checkpoint selection from those scores.',
            representations=['unpooled named process states','group means before per-query normalization','group means after per-query L2 normalization'],
            grouping='Existing two-round FIT-identity graph refinement is held fixed; it uses annotations/identities, not response outcomes.',
            scope='Readout probes test accessible response information with a fixed linear estimator; their scores are not full heterogeneous-model predictions.'),
        snapshots={},readouts={},input_hashes={str(GRAPH):EXPECTED['graph']})
    write(a.out/'trace.json',result)
    queries=torch.arange(len(graph['hgnc_ids']),device='cuda')
    nfit=int((graph['splits']=='fit').sum());allfit=torch.arange(nfit,device='cuda')
    truth=[];ranges={};offset=0
    for split in ('fit','tune','hold'):
        path=TRUTH/(split+'.npz');z=dict(np.load(path,allow_pickle=True));expected=graph['perturbations'][graph['splits']==split]
        np.testing.assert_array_equal(z['perts'],expected)
        assert np.all(graph['splits'][offset:offset+len(expected)]==split)
        truth.append(torch.as_tensor(z['historical'],device='cuda',dtype=torch.float32))
        ranges[split]=torch.arange(offset,offset+len(expected),device='cuda');offset+=len(expected)
        result['input_hashes'][str(path)]=sha(path)
    y=torch.cat(truth);assert y.shape[1]==len(graph['output_genes'])
    order=torch.randperm(nfit,device='cuda',generator=torch.Generator(device='cuda').manual_seed(829711))
    train,validation=order[:int(.8*nfit)],order[int(.8*nfit):]
    result['FIT_validation']=dict(train=len(train),validation=len(validation),
        train_id_sha256=hashlib.sha256('\n'.join(graph['hgnc_ids'][train.cpu().numpy()].astype(str)).encode()).hexdigest(),
        validation_ids=graph['hgnc_ids'][validation.cpu().numpy()].astype(str).tolist())
    result['mean_response_baseline']={}
    for split,ix in dict(validation=validation,tune=ranges['tune'],hold=ranges['hold']).items():
        tr=train if split=='validation' else allfit
        result['mean_response_baseline'][split]=float(pd(y[tr].mean(0)[None].expand(len(ix),-1),y[ix]).mean())
    scores={};arrays={}
    for label in ('fresh','one_pass','mature'):
        tick=time.perf_counter();program,receipt=load_program(graph,label)
        trace_result,process,pooled=trace(program,graph,queries,keep_process=label=='fresh',transport=label=='fresh')
        snap=result['snapshots'][label]=dict(receipt=receipt,**trace_result,feature_geometry={})
        for depth in DEPTHS:
            raw=pooled[depth];unit=F.normalize(raw,dim=1,eps=1e-8)
            representations={'pooled_raw':raw,'pooled_unit':unit}
            if label=='fresh':representations={'unpooled':process[depth],**representations}
            snap['feature_geometry'][str(depth)]={}
            for name,x in representations.items():
                kernel=x@x.T
                snap['feature_geometry'][str(depth)][name]=kernel_geometry(kernel[:nfit,:nfit])
                if label!='fresh':continue
                key=f'{name}_depth{depth}';record=result['readouts'][key]={}
                for split,ix in dict(validation=validation,external=torch.cat((ranges['tune'],ranges['hold']))).items():
                    tr=train if split=='validation' else allfit
                    prediction=ridge_predict(kernel,tr,ix,y);p=pd(prediction,y[ix])
                    rmse=(prediction-y[ix]).square().mean(1).sqrt()
                    if split=='validation':
                        record['validation_PD']=float(p.mean());record['validation_RMSE']=float(rmse.mean())
                        scores[key]=p;arrays[key+'_validation']=p.cpu().numpy()
                    else:
                        nt=len(ranges['tune'])
                        for s,sl in (('tune',slice(None,nt)),('hold',slice(nt,None))):
                            record[s+'_PD']=float(p[sl].mean());record[s+'_RMSE']=float(rmse[sl].mean())
                            arrays[key+'_'+s]=p[sl].cpu().numpy()
                del kernel
        snap['seconds']=time.perf_counter()-tick
        write(a.out/'trace.json',result);print('DEPTH_SNAPSHOT',label,json.dumps(snap),flush=True)
        if label=='fresh':print('DEPTH_READOUTS',json.dumps(result['readouts']),flush=True)
        del program,process,pooled,representations,raw,unit
        gc.collect();torch.cuda.empty_cache()
    result['paired_validation_differences']={}
    comparisons=[(f'{name}_depth12',f'{name}_depth0') for name in ('unpooled','pooled_raw','pooled_unit')]
    comparisons += [(f'pooled_raw_depth{k}',f'unpooled_depth{k}') for k in (0,12)]
    comparisons += [(f'pooled_unit_depth{k}',f'pooled_raw_depth{k}') for k in (0,12)]
    for left,right in comparisons:
        d=scores[left]-scores[right]
        ix=torch.randint(len(d),(2000,len(d)),device='cuda',generator=torch.Generator(device='cuda').manual_seed(556611))
        result['paired_validation_differences'][left+'__minus__'+right]=dict(mean=float(d.mean()),conditional_CI95=torch.quantile(d[ix].mean(1),d.new_tensor([.025,.975])).cpu().tolist())
    result.update(status='complete',seconds=time.perf_counter()-started,peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated())
    np.savez_compressed(a.out/'readout_scores.npz',**arrays)
    write(a.out/'trace.json',result);print('DEPTH_TRACE_RESULT',json.dumps(result),flush=True)


if __name__=='__main__':
    with torch.no_grad():main()
