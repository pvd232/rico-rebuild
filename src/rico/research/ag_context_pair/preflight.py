"""Real GPU/graph test, not a benchmark arm; never opens HOLD truth."""
import argparse,json,os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .inputs import load,level,MODALITIES
from .model import Model,Config
from .runner import configure_reproducible_torch
from rico.research.matched_identity.inputs import restore,DATA_SHA
from rico.research.matched_identity.runner import target_distribution
from rico.research.architecture_sweep.io import read,write,sha


def run(root,replay=False):
    if not replay:
        restore(root)
        raw=torch.load(root/'data/prepared.pt',map_location='cpu',weights_only=False)
        features={m.lower():raw['ag_blocks'][m].numpy() for m in MODALITIES}
        coverage=np.any(np.stack([np.any(x!=0,axis=1) for x in features.values()]),axis=0)
        dest=root/'alphagenome';dest.mkdir(exist_ok=True)
        np.savez_compressed(dest/'blocks.npz',hgnc_ids=raw['ids'].astype(str),coverage=coverage,**features)
        write(dest/'feature_lock.json',{'test_fixture':True,'origin':'existing 2057-gene cache; not recovered context features',
              'hashes':{'blocks.npz':sha(dest/'blocks.npz')}})
        del raw,features
    p=load(root,allow_fixture=True)
    configure_reproducible_torch(123457,torch.device('cuda'))
    saved=torch.load(root/'incumbent/checkpoints/response_x0.25/123457.pt',map_location='cpu',weights_only=True)
    cfg=Config('preflight_graph',depth=4,shortcuts=True,alphagenome='multimodal',context_scope='full',updates=3)
    d=level(p,cfg);model=Model(cfg,d,saved).cuda()
    if replay:
        cp=torch.load(root/'test_checkpoint.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(cp);model.eval()
        errors={}
        with torch.no_grad(),np.load(root/'test_predictions.npz') as z:
            for split in ('tune','hold'):
                actual=model.predict(d,split,saved['policy']).cpu().numpy()
                np.testing.assert_array_equal(actual,z[split])
                errors[split]=float(np.max(np.abs(actual-z[split])))
        write(root/'fresh_process_verified.json',{'real_cuda_graph':True,'errors':errors,
              'HOLD_truth_read':False,'numerical_tolerance_relaxed':False,'fixture_not_benchmark':True})
        print('AG_PAIR_PREFLIGHT_REPLAY',json.dumps(errors),flush=True)
        return
    model.eval()
    comparator=Model(Config('numeric_control',updates=0),d,saved).cuda().eval()
    legacy_errors={}
    with torch.no_grad(),np.load(root/'incumbent/predictions_123457.npz') as z:
        for split in ('tune','hold'):
            actual=model.predict(d,split,saved['policy']).cpu().numpy()
            np.testing.assert_array_equal(actual,comparator.predict(d,split,saved['policy']).cpu().numpy())
            legacy_errors[split]=float(np.max(np.abs(actual-z[split])))
    del comparator
    target=target_distribution(d)
    optim=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=.0002,weight_decay=.001,fused=True)
    losses=[]
    for step in range(3):
        model.train();optim.zero_grad(set_to_none=True)
        sim,delta=model.similarity(d,'fit');scores=sim/.041;scores.fill_diagonal_(-1e9)
        loss=F.kl_div(scores.log_softmax(-1),target,reduction='batchmean')+.1*delta[d['rows']['fit']].square().mean()/1.4**2
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
        if not torch.isfinite(norm):raise ValueError('Nonfinite graph gradient')
        optim.step();losses.append(float(loss.detach()))
    gradients={name:float(v.grad.norm()) for name,v in model.named_parameters() if v.grad is not None}
    if not any(v>0 for k,v in gradients.items() if k.startswith('layers.')):
        raise ValueError('No training signal reached graph')
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},root/'test_checkpoint.pt')
    model.eval()
    with torch.no_grad():pred={s:model.predict(d,s,saved['policy']).cpu().numpy() for s in ('tune','hold')}
    np.savez_compressed(root/'test_predictions.npz',**pred)
    write(root/'preflight.json',{'real_cuda_graph':True,'step_zero_same_precision_exact':True,'legacy_fast_cuda_prediction_errors':legacy_errors,'fit_steps':3,'losses':losses,
          'gradients':gradients,'source_data_sha256':DATA_SHA,'HOLD_truth_read':False,'fixture_not_benchmark':True})
    print('AG_PAIR_PREFLIGHT_CREATED',json.dumps({'losses':losses,'graph_gradients_nonzero':True}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--replay',action='store_true')
    args=parser.parse_args()
    if os.environ.get('RUNNER_NAME')!='mantra-rico-l4':raise RuntimeError('Original runner only')
    run(args.root,args.replay)
