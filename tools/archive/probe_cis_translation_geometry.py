"""Locate cis dimensional concentration; frozen, FIT-defined interventions."""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from probe_cis_source_paths import SourceTrace, geometry
from probe_cis_content_mixing import readout,row_pd
from probe_regulatory_checkpoint_reliance import j,rg,predict


def translate(pre,weight):
    return torch.einsum('nhi,hoi->nho',pre,weight.reshape(2,32,64)).reshape(-1,64)


def spectrum(weight,initial=None):
    s = torch.linalg.svdvals(weight.double())
    result = dict(singular_max=float(s.max()),singular_min=float(s.min()),
        singular_median=float(s.median()),condition=float(s.max()/s.min()),singular_values=s.cpu().tolist())
    if initial is not None:result['relative_frobenius_change']=float((weight-initial).norm()/initial.norm())
    return result


@torch.no_grad()
def atlas_geometry(core,region_ids):
    assets=core.episode.regulatory
    values={}
    for ids in region_ids.split(256):
        encoded,fields=core.region_encoder(assets['profiles'][ids],assets['element_profiles'][ids],assets['measured'][ids],assets['availability'][ids])
        fields['region_after_self']=core.layers[0].region_self_projection(encoded)
        fields['region_after_cis_value']=core.layers[1].messages['region_to_gene'].value(fields['region_after_self'])
        for key,value in fields.items():values.setdefault(key,[]).append(value)
    return {key:geometry(torch.cat(parts)) for key,parts in values.items()}


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    start=time.perf_counter()
    root=Path('/home/machina/rico-controlstate-stopping-experiment/direct_mil_regulatory_graph')
    args.assets=root/'36673106677-1/regulatory_assets'
    args.architecture,args.execution,args.chunk='typed','reference',64
    j.stage.d.PRESERVE_QUERY_CORE=True;torch.backends.mha.set_fastpath_enabled(False);j.c.base.seed_all(123460)
    ctx,_,fit,ep,keys,shift,_=rg.setup(args)
    truth={s:j.c.load(j.r.SOURCE/'truth'/f'{s}.npz') for s in ('tune','hold')}
    for s in truth:np.testing.assert_array_equal(truth[s]['perts'],ctx['perts'][s])
    fit_index=torch.randperm(len(ep.roots['fit']),generator=torch.Generator(device='cuda').manual_seed(132161),device='cuda')[:256]
    fit_region_ids=np.unique(ep.regulatory['edge_regions'][np.isin(ep.regulatory['edge_genes'],ep.roots['fit'].cpu().numpy())])
    region_ids=torch.as_tensor(fit_region_ids,device='cuda')
    out=dict(models={},fit_indices=fit_index.cpu().tolist(),fit_linked_regions=len(region_ids),script_sha256=j.c.base.sha(Path(__file__)),
        protocol='All original model weights, attention, gates and earlier computations fixed. PCA directions and scale matching use the predetermined FIT256 sample only. Polar translation replaces singular values with one while preserving left/right singular vectors; scalar control matches its FIT RMS. No outcome-based choice of direction or scale.',
        asset_receipt_sha256=j.c.base.sha(args.assets/'asset_receipt.json'))
    for label,run,gate,alignment in [('learned','36673106677-1','learned',1.),('unit','36681002022-1','unit',1.),('alignment_off','36673391364-1','learned',0.)]:
        folder=root/run/'regulatory/s123460'
        model,_=rg.model_for(123460,'regulatory',fit,ep,64,architecture='typed',distillation_weight=alignment,initial_regulatory_share=.05,cis_gate=gate)
        core=model.core
        initial_geometry=atlas_geometry(core,region_ids)
        initial_self=core.layers[0].region_self_projection.weight.clone()
        initial_value=core.layers[1].messages['region_to_gene'].value.weight.clone()
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=True)['state_dict'],strict=True);model.eval()
        before=j.state_hash(model.state_dict().items())
        trained_geometry=atlas_geometry(core,region_ids)
        ws=core.layers[0].region_self_projection.weight
        wv=core.layers[1].messages['region_to_gene'].value.weight
        combined=wv@ws
        us,ss,vs=torch.linalg.svd(ws);uv,sv,vv=torch.linalg.svd(wv);uc,sc,vc=torch.linalg.svd(combined)
        polar_value=uv@vv;polar_combined=uc@vc
        trace=SourceTrace(model)
        try:
            baseline=predict(model,ctx,keys,shift);cache=trace.pop()
            for ids in fit_index.split(64):core.one(ep.prepare(ep.roots['fit'][ids]))
            fc=trace.pop()
        finally:trace.close()
        mean=fc['region_evidence'].mean(0,keepdim=True)
        _,_,pc=torch.linalg.svd(fc['region_evidence']-mean,full_matrices=False)
        norm=float((translate(fc['pre_value'],polar_value).square().mean()/fc['region_evidence'].square().mean()).sqrt())
        norm_combined=float((translate(fc['pre_self'],polar_combined).square().mean()/fc['region_evidence'].square().mean()).sqrt())
        record=dict(checkpoint_sha256=j.c.base.sha(folder/'model.pt'),initial_geometry=initial_geometry,trained_geometry=trained_geometry,
            maps=dict(region_self=spectrum(ws,initial_self),cis_value=spectrum(wv,initial_value),combined=spectrum(combined,initial_value@initial_self)),
            scalar_match_value=norm,scalar_match_combined=norm_combined,fit_message_geometry={k:geometry(fc[k].flatten(1)) for k in ['pre_self','pre_value','region_evidence']},
            results={},max_decomposition_error=max(trace.errors),verification={})
        offset=0
        for split in ('tune','hold'):
            n=len(ctx['perts'][split]);c={k:v[offset:offset+n] for k,v in cache.items()};offset+=n
            replay=readout(model,ctx,keys,shift,split,c['graph']);np.testing.assert_array_equal(replay,baseline[split])
            torch.testing.assert_close(translate(c['pre_value'],wv),c['region_evidence'],atol=4e-6,rtol=3e-5)
            torch.testing.assert_close(translate(c['pre_self'],combined),c['region_evidence'],atol=4e-6,rtol=3e-5)
            record['verification'][split]=dict(exact_cached_head=True,translated_evidence_reconstruction=True)
            zero=c['graph']-c['scale']*c['region_evidence']
            centered=c['region_evidence']-mean
            first_pc=(centered@pc[0:1].T)@pc[0:1]
            variants=dict(real=c['region_evidence'],remove_evidence=torch.zeros_like(c['region_evidence']),
                remove_fit_pc1=c['region_evidence']-first_pc,retain_fit_pc1_and_mean=mean+first_pc,
                polar_cis_value=translate(c['pre_value'],polar_value),scalar_match_cis_value=norm*c['region_evidence'],
                polar_combined_maps=translate(c['pre_self'],polar_combined),scalar_match_combined=norm_combined*c['region_evidence'])
            base_pd=row_pd(replay,truth[split]['historical'])
            for case,evidence in variants.items():
                pred=replay if case=='real' else readout(model,ctx,keys,shift,split,zero+c['scale']*evidence)
                pd=row_pd(pred,truth[split]['historical'])
                record['results'].setdefault(case,{})[split]=dict(PD=float(pd.mean()),delta_PD=float((pd-base_pd).mean()),per_pert_PD=pd.tolist(),per_pert_delta=(pd-base_pd).tolist())
        assert before==j.state_hash(model.state_dict().items());record['parameters_unchanged']=True
        out['models'][label]=record
        print(label,json.dumps({k:{s:round(v['PD'],9) for s,v in vs.items()} for k,vs in record['results'].items()}),flush=True)
        print('GEOMETRY',label,json.dumps(trained_geometry),flush=True)
        print('SPECTRA',label,json.dumps({k:{a:b for a,b in v.items() if a!='singular_values'} for k,v in record['maps'].items()}),flush=True)
        j.c.write(args.out/'cis_translation_geometry.json',out)
        del model,core,trace,cache,fc,c
        gc.collect();torch.cuda.empty_cache()
    out['complete']=True;out['seconds']=time.perf_counter()-start
    j.c.write(args.out/'cis_translation_geometry.json',out);print('COMPLETE',out['seconds'],flush=True)


if __name__=='__main__':main()
