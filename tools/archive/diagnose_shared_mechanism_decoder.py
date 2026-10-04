"""Saved-checkpoint decomposition of decoder flexibility and biological input."""
import argparse
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from check_shared_mechanism_decoder import j,rg,evaluate,MechanismActivity,SharedMechanismDecoder
from probe_joint_process_activity import prepare,sha
from rico.domain.regulatory_response_graph import RegulatoryEpisodes
from rico.domain.resident_regulatory_graph import ResidentRegulatoryEpisodes


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--graph-run',type=Path,required=True);p.add_argument('--regulatory-assets',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False);j.stage.d.PRESERVE_QUERY_CORE=True;j.c.base.seed_all(123460)
    training=json.loads((a.run/'full_training.json').read_text());assert training['status']=='complete'
    graph=dict(np.load(a.graph_run/'mechanism_graph.npz',allow_pickle=False))
    assert sha(a.graph_run/'mechanism_graph.npz')==training['graph_sha256']
    ctx,_,fit,ep,keys,shift,_=j.context(j.ASSETS)
    feature=a.regulatory_assets/'regulatory_features.npz'
    assert sha(feature)=='77bccc5cabf62c6cf743988a0eb857c0983a9c94760f42e0f2dd0355cf8e9ff7'
    data=dict(np.load(feature,allow_pickle=False))
    for k in ('profiles','element_profiles','measured','edge_features','availability','occupancy_profiles','context_occupancy_profiles','region_log_length'):
        data[k]=torch.as_tensor(data[k],device='cuda')
    ep=ResidentRegulatoryEpisodes.from_episode(RegulatoryEpisodes(ep,data),64);ctx=dict(ctx,graph=ep.fixed_descriptors)
    ctx['decoder']=torch.as_tensor(ctx['decoder'],device='cuda');shift={s:torch.as_tensor(v,device='cuda') for s,v in shift.items()}
    truth={};offsets={};offset=0
    for s in j.x.SPLITS:
        np.testing.assert_array_equal(graph['perturbations'][graph['splits']==s],ctx['perts'][s]);offsets[s]=offset;offset+=len(ctx['perts'][s])
        t=j.c.load(j.r.SOURCE/'truth'/f'{s}.npz');np.testing.assert_array_equal(t['perts'],ctx['perts'][s]);truth[s]=torch.as_tensor(t['historical'],device='cuda')
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor=(idx,prepare(ep,ep.roots['fit'][idx]));result=dict(status='in_progress',training_sha256=sha(a.run/'full_training.json'),arms={},
        execution={k:os.environ.get(k) for k in ('GITHUB_SHA','GITHUB_RUN_ID','GITHUB_RUN_ATTEMPT')},
        protocol='Saved checkpoints only; no training, selection, or proposed deployment of an intervention. HOLD is development evidence.')
    arrays={};write=lambda:(a.out/'diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')
    for label in ('decoder_control','real','target_shuffled'):
        path=a.run/(label+'_full.pt');assert sha(path)==training['arms'][label]['checkpoint_sha256']
        saved=torch.load(path,map_location='cuda',weights_only=True)
        model,cfg=rg.model_for(123460,'regulatory',fit,ep,64,architecture='typed',distillation_weight=1.,initial_regulatory_share=.05,execution='resident')
        model.activity=MechanismActivity(graph);model.shared_decoder=SharedMechanismDecoder(ctx['decoder'],len(model.activity.outputs))
        model.load_state_dict(saved['state_dict'],strict=True)
        enabled=saved['activity_enabled'];shuffled=saved['activity_shuffled']
        model.activity.enabled=enabled;model.activity.shuffled=shuffled
        reference,pred=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        assert max(abs(reference[k]-training['arms'][label]['after'][k]) for k in reference)<3e-7
        arm=result['arms'][label]=dict(reference=reference,checkpoint_sha256=sha(path),interventions={})
        head=model.shared_decoder;original=head.forward
        wp,wm=head.output.weight.chunk(2,-1)
        effective=(.5*(wp-wm)@head.input.weight).flatten()*head.output_scale
        gains=effective[:ctx['decoder'].shape[1]]*head.factor_scale
        arm['response_factor_gains']=gains.cpu().tolist()
        cuts=['inherited_factor_decoder','linear_part_only','unit_linear_factor_gains','AG_backbone_relations_off']
        if label!='decoder_control':cuts+=['mechanism_off']
        if label=='real':cuts+=['targets_shuffled_at_checkpoint']
        for name in cuts:
            if name=='inherited_factor_decoder':head.forward=lambda coeff,activity:2*coeff@ctx['decoder'].T
            elif name=='linear_part_only':head.forward=lambda coeff,activity:head.features(coeff,activity)@effective
            elif name=='unit_linear_factor_gains':head.forward=lambda coeff,activity:original(coeff,activity)+2*(coeff*(1-gains))@ctx['decoder'].T
            elif name=='AG_backbone_relations_off':model.core.active[8:]=[False]*4
            elif name=='mechanism_off':model.activity.enabled=False
            elif name=='targets_shuffled_at_checkpoint':model.activity.shuffled=True
            score,changed=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
            row=dict(scores=score,delta_from_full={s:score[s+'_PD']-reference[s+'_PD'] for s in j.x.SPLITS},
                prediction_RMS={s:float((changed[s]['prediction']-pred[s]['prediction']).square().mean().sqrt()) for s in j.x.SPLITS})
            arm['interventions'][name]=row
            for s in j.x.SPLITS:arrays[label+'_'+name+'_'+s]=changed[s]['pd'].cpu().numpy()
            head.forward=original;model.activity.enabled=enabled;model.activity.shuffled=shuffled;model.core.active[8:]=[True]*4
            write();print('DIAGNOSTIC',label,name,json.dumps(row),flush=True)
        del model,head,saved,pred,changed;gc.collect();torch.cuda.empty_cache()
    result.update(status='complete',seconds=time.perf_counter()-started);write()
    np.savez_compressed(a.out/'diagnostic_scores.npz',**arrays)


if __name__=='__main__':main()
