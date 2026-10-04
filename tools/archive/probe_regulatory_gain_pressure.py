"""Bounded checkpoint-only attribution using the saved optimizer state."""
import argparse
import json
from pathlib import Path
import time

import torch

from train_regulatory_gain_study import j,rg,SEED,REFERENCE,predictions,score,evaluated_pressure
from rico.domain.regulatory_gain_control import evidence_maps,map_geometry,signed_gain_pressure


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    start=time.perf_counter();args.assets=REFERENCE/'regulatory_assets'
    args.architecture,args.execution,args.chunk='typed','resident',64
    j.stage.d.PRESERVE_QUERY_CORE=True;torch.backends.mha.set_fastpath_enabled(False);j.c.base.seed_all(SEED)
    ctx,_,fit,ep,keys,shift,_=rg.setup(args)
    truth={'fit':fit['global_truth'].cpu().numpy()}
    for split in ('tune','hold'):
        raw=j.c.load(j.r.SOURCE/'truth'/f'{split}.npz')
        assert (raw['perts']==ctx['perts'][split]).all();truth[split]=raw['historical']
    folder=REFERENCE/'regulatory/s123460'
    saved=torch.load(folder/'model.pt',map_location='cuda',weights_only=True)
    model,cfg=rg.model_for(SEED,'regulatory',fit,ep,64,architecture='typed',distillation_weight=1.,initial_regulatory_share=.05,execution='resident')
    model.load_state_dict(saved['state_dict'],strict=True)
    opt=j.optimizer(model,cfg);opt.load_state_dict(saved['optimizer'])
    model.eval();before_hash=j.state_hash(model.state_dict().items())
    maps=evidence_maps(model.core);original=[w.detach().clone() for w in maps]
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(132161))[:128]
    result=dict(checkpoint_sha256=j.c.base.sha(folder/'model.pt'),script_sha256=j.c.base.sha(Path(__file__)),
        protocol='Frozen epoch16 alignment-on checkpoint. Actual weighted loss derivatives on a predetermined FIT128 minibatch with training augmentation and withholding; full1703 reconstruction. Positive pressure indicates ordinary descent increases gain. One virtual maps-only AdamW update uses saved optimizer moments and full-gradient clipping; original matrices restored. No checkpoint retraining or changes persisted.',
        before=map_geometry(maps),baseline=score(predictions(model,ctx,keys,shift,fit),truth),indices=idx.cpu().tolist())
    result['evaluated_pressure']=evaluated_pressure(model,ctx,fit,ep,keys,shift,truth,idx)
    model.train();torch.cuda.manual_seed(818181)
    hidden=j.r.hide_for(ep,idx,torch.Generator(device='cuda').manual_seed(132331),cfg)
    total,parts,query,weights=j.r.objective(model,ctx,fit,keys,idx,ep,hidden,cfg)
    result['training_terms']={}
    for name,term in parts.items():
        grads=torch.autograd.grad(term,maps,retain_graph=True,allow_unused=True)
        result['training_terms'][name]=dict(loss=float(term.detach()),**signed_gain_pressure(maps,grads))
    opt.zero_grad(set_to_none=True);total.backward()
    result['total_pressure']=signed_gain_pressure(maps,[w.grad for w in maps])
    result['full_gradient_norm']=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True))
    selected={id(w) for w in maps}
    for parameter in model.parameters():
        if id(parameter) not in selected:parameter.grad=None
    opt.step();model.eval()
    result['after_virtual_adam']=map_geometry(maps)
    result['virtual_update_norms']=[float((w-old).norm()) for w,old in zip(maps,original)]
    del total,parts,query,weights,grads
    result['virtual_scores']=score(predictions(model,ctx,keys,shift,fit),truth)
    with torch.no_grad():
        for w,old in zip(maps,original):w.copy_(old)
    assert before_hash==j.state_hash(model.state_dict().items())
    result['parameters_restored_exactly']=True;result['seconds']=time.perf_counter()-start
    j.c.write(args.out/'quick_gain_pressure.json',result)
    print('COMPLETE',json.dumps(result),flush=True)


if __name__=='__main__':main()
