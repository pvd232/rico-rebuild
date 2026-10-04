"""Replay final checkpoints and locate useful/harmful routes without training."""
import argparse
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from verify_mechanism_integration import j,rg,evaluate,MechanismActivity,JointGeneReadout
from probe_joint_process_activity import prepare,sha
from rico.domain.regulatory_gain_control import evidence_maps,map_geometry
from rico.domain.regulatory_response_graph import RegulatoryEpisodes
from rico.domain.resident_regulatory_graph import ResidentRegulatoryEpisodes



def structural_coverage(graph):
    """Compare source additions at identical depth without response outcomes."""
    from scipy import sparse
    n=len(graph['state_ids']);q=len(graph['hgnc_ids'])
    seed=sparse.csr_matrix((np.ones(len(graph['seed_query']),bool),
        (graph['seed_query'],graph['seed_node'])),shape=(q,n))
    names=list(map(str,graph['relation_names']));outputs=list(map(str,graph['output_relations']))
    scenarios={
      'full':(names,outputs,True),
      'inherited_signaling_TF_only':([r for r in names if r.startswith('omnipath_') or r=='complex_required_component'],[r for r in outputs if r.startswith(('curated_','ag_'))],False),
      'without_eclip_targets':(names,[r for r in outputs if r not in ('eclip_RNA_binding_unknown','RNA_process_target_unknown')],True),
      'without_GO_CAM':([r for r in names if not r.startswith('gocam_')],outputs,True),
      'without_stress_engagement':([r for r in names if 'engagement' not in r],outputs,True),
      'without_process_seeds':(names,outputs,False),
    }
    result={};masks={}
    for label,(edges,terminal,use_process) in scenarios.items():
        ix=np.concatenate([graph[f'edge_{names.index(r)}_index'] for r in edges],axis=1)
        reverse=sparse.csr_matrix((np.ones(ix.shape[1],bool),(ix[0],ix[1])),shape=(n,n))
        sources=np.unique(np.concatenate([graph[f'output_{outputs.index(r)}_index'][0] for r in terminal]))
        reachable=np.zeros(n,bool);reachable[sources]=True
        for _ in range(12):reachable|=reverse@reachable
        covered=reachable[graph['query_gene_nodes']]
        if use_process:covered|=seed@reachable
        masks[label]=covered
        result[label]={split:int(covered[graph['splits']==split].sum()) for split in ('fit','tune','hold')}
    np.testing.assert_array_equal(masks['full'],graph['coverage'])
    result['added_to_inherited_at_same_depth']={split:int((masks['full']&~masks['inherited_signaling_TF_only']&(graph['splits']==split)).sum()) for split in ('fit','tune','hold')}
    return result


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--regulatory-assets',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False);j.stage.d.PRESERVE_QUERY_CORE=True;j.c.base.seed_all(123460)
    training=json.loads((a.run/'full_training.json').read_text());assert training['status']=='complete'
    graph=dict(np.load(a.run/'mechanism_graph.npz',allow_pickle=False))
    assert sha(a.run/'mechanism_graph.npz')==training['graph']['graph_sha256']
    ctx,_,fit,ep,keys,shift,_=j.context(j.ASSETS)
    data=dict(np.load(a.regulatory_assets/'regulatory_features.npz',allow_pickle=False))
    assert sha(a.regulatory_assets/'regulatory_features.npz')=='77bccc5cabf62c6cf743988a0eb857c0983a9c94760f42e0f2dd0355cf8e9ff7'
    for k in ('profiles','element_profiles','measured','edge_features','availability','occupancy_profiles','context_occupancy_profiles','region_log_length'):data[k]=torch.as_tensor(data[k],device='cuda')
    ep=ResidentRegulatoryEpisodes.from_episode(RegulatoryEpisodes(ep,data),64);ctx=dict(ctx,graph=ep.fixed_descriptors)
    ctx['decoder']=torch.as_tensor(ctx['decoder'],device='cuda');shift={s:torch.as_tensor(v,device='cuda') for s,v in shift.items()}
    truth={};offsets={};offset=0
    for s in j.x.SPLITS:
        np.testing.assert_array_equal(graph['perturbations'][graph['splits']==s],ctx['perts'][s]);offsets[s]=offset;offset+=len(ctx['perts'][s])
        t=j.c.load(j.r.SOURCE/'truth'/f'{s}.npz');np.testing.assert_array_equal(t['perts'],ctx['perts'][s]);truth[s]=torch.as_tensor(t['historical'],device='cuda')
    monitor_idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor=(monitor_idx,prepare(ep,ep.roots['fit'][monitor_idx]))
    result=dict(status='in_progress',execution={k:os.environ.get(k) for k in ('GITHUB_SHA','GITHUB_RUN_ID','GITHUB_RUN_ATTEMPT')},training_receipt_sha256=sha(a.run/'full_training.json'),graph_sha256=training['graph']['graph_sha256'],
        script_sha256=sha(__file__),structural_coverage=structural_coverage(graph),replay={},interventions={},protocol='Fixed saved checkpoints; no updates or checkpoint selection; HOLD development evidence')
    parent=a.regulatory_assets.parent/'regulatory/s123460/model.pt'
    assert sha(parent)==training['checkpoint_sha256']
    parent_state=torch.load(parent,map_location='cpu',weights_only=True)['state_dict']
    w1=parent_state['core.layers.0.region_self_projection.weight'];w2=parent_state['core.layers.1.messages.region_to_gene.value.weight']
    result['initial_AG_map_geometry']=map_geometry((w1,w2));del parent_state,w1,w2
    arrays={};write=lambda:(a.out/'diagnostics.json').write_text(json.dumps(result,indent=2)+'\n');write()
    saved_real=None
    for label in ('AG_continuation','target_shuffled','real'):
        checkpoint=a.run/(label+'_full.pt');assert sha(checkpoint)==training['arms'][label]['checkpoint_sha256']
        saved=torch.load(checkpoint,map_location='cuda',weights_only=True)
        model,cfg=rg.model_for(123460,'regulatory',fit,ep,64,architecture='typed',distillation_weight=1.,initial_regulatory_share=.05,execution='resident')
        if label!='AG_continuation':
            model.activity=MechanismActivity(graph);model.activity.shuffled=label=='target_shuffled'
            model.gene_readout=JointGeneReadout(len(model.activity.outputs),float(saved['state_dict']['gene_readout.response_scale']))
        model.load_state_dict(saved['state_dict'],strict=True)
        score,pred=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        for s in ('tune','hold'):assert abs(score[s+'_PD']-training['arms'][label]['after'][s+'_PD'])<3e-7
        result['replay'][label]=dict(scores=score,checkpoint_sha256=sha(checkpoint),legacy_AG_map_geometry=map_geometry(evidence_maps(model.core)))
        for s in j.x.SPLITS:arrays[label+'_'+s]=pred[s]['pd'].cpu().numpy()
        write();print('REPLAY',label,json.dumps(score),flush=True)
        if label=='real':saved_real=(model,score,pred)
        else:del model
        del saved;gc.collect();torch.cuda.empty_cache()
    model,score,pred=saved_real
    result['learned_activity']={
        'relation_coefficients':dict(zip(model.activity.names,model.activity.coefficients().cpu().tolist())),
        'output_gains':{name:dict(min=float(g.min()),max=float(g.max()),mean=float(g.mean()),negative_fraction=float(g.lt(0).float().mean())) for name,g in zip(model.activity.outputs,torch.where(model.activity.output_sign[:,None]!=0,model.activity.output_sign[:,None]*model.activity.output_logits.sigmoid(),model.activity.output_logits.tanh()))},
        'process_source_min':float(model.activity.process_source_logits.tanh().min()),'process_source_max':float(model.activity.process_source_logits.tanh().max()),
        'gain':float(.1*model.gene_readout.gain_logit.sigmoid()),'rho':float(.8*model.activity.propagation_logit.sigmoid()),
        'input_projection_deviation':float((model.gene_readout.input.weight-model.gene_readout.initial_input).norm()),
        'output_projection_deviation':float((model.gene_readout.output.weight-model.gene_readout.initial_output).norm())}
    original_readout=model.gene_readout.forward
    original=model.activity.raw_outputs
    relations=model.activity.names;outputs=model.activity.outputs
    cuts={
        'mechanism_off':None,
        'shared_readout_identity':None,
        'AG_backbone_and_readout_identity':None,
        'targets_shuffled_at_checkpoint':None,
        'AG_backbone_relations_off':None,
        'OmniPath_signaling_off':([r for r in relations if r.startswith('omnipath_')],[]),
        'GO_CAM_routes_off':([r for r in relations if r.startswith('gocam_')],[]),
        'protein_product_activity_bridge_off':(['product_state_to_activity_unknown'],[]),
        'stress_engagement_off':([r for r in relations if 'engagement' in r],[]),
        'RNA_targets_off':([],[i for i,r in enumerate(outputs) if 'RNA' in r]),
        'RNA_process_targets_off':([],[i for i,r in enumerate(outputs) if r=='RNA_process_target_unknown']),
        'AG_activity_terminals_off':([],[i for i,r in enumerate(outputs) if r in ('ag_proximal','ag_distal','stress_ag_proximal','stress_ag_distal')]),
        'curated_TF_terminals_off':([],[i for i,r in enumerate(outputs) if 'curated_' in r]),
    }
    for name,cut in cuts.items():
        if name=='mechanism_off':model.activity.enabled=False
        elif name=='shared_readout_identity':model.gene_readout.forward=lambda base,mechanism:base
        elif name=='AG_backbone_and_readout_identity':
            model.core.active[8:]=[False]*4;model.gene_readout.forward=lambda base,mechanism:base
        elif name=='targets_shuffled_at_checkpoint':model.activity.shuffled=True
        elif name=='AG_backbone_relations_off':model.core.active[8:]=[False]*4
        else:
            disabled,channels=cut
            def raw(q,disabled=tuple(disabled),channels=channels):
                value=original(q,disabled_relations=disabled)
                if channels:value[:,:,channels]=0.
                return value
            model.activity.raw_outputs=raw
        changed,cp=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        row=dict(scores=changed,delta_from_real={s:changed[s+'_PD']-score[s+'_PD'] for s in j.x.SPLITS},
            prediction_RMS={s:float((cp[s]['prediction']-pred[s]['prediction']).square().mean().sqrt()) for s in j.x.SPLITS})
        for s in ('tune','hold'):
            delta=cp[s]['pd']-pred[s]['pd'];covered=torch.as_tensor(graph['coverage'][graph['splits']==s],device='cuda')
            row[s+'_coverage_groups']={str(flag):dict(n=int((covered==flag).sum()),mean_PD_change=float(delta[covered==flag].mean())) for flag in (False,True)}
            arrays[name+'_'+s]=cp[s]['pd'].cpu().numpy()
            order=delta.argsort(descending=True)[:10].cpu().tolist()
            row[s+'_most_improved_when_disabled']=[dict(perturbation=str(ctx['perts'][s][i]),delta=float(delta[i])) for i in order]
        result['interventions'][name]=row
        model.activity.enabled=True;model.activity.shuffled=False;model.core.active[8:]=[True]*4;model.activity.raw_outputs=original;model.gene_readout.forward=original_readout
        write();print('INTERVENTION',name,json.dumps(changed),flush=True)
    result.update(status='complete',seconds=time.perf_counter()-started,max_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    np.savez_compressed(a.out/'diagnostic_scores.npz',**arrays);write();print('COMPLETE',result['seconds'],flush=True)


if __name__=='__main__':main()
