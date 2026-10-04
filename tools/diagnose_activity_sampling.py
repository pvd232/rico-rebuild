"""FIT-only pressure audit after the bounded AG-context joint probe."""
import argparse
import json
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from diagnose_decoder_pressure import load_environment,load_model,coefficient_query
from check_shared_mechanism_decoder import j
from probe_joint_process_activity import sha


def main():
    p=argparse.ArgumentParser()
    for k in ('run','warm-run','graph-run','regulatory-assets','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    env=load_environment(a,'training.json');training,graph,ctx,fit,ep,keys,shift,truth,offsets=env
    model,cfg,saved=load_model(a,env,'real','');model.eval();model.requires_grad_(False)
    gain=model.shared_decoder.activity_gain;gain.requires_grad_(True)
    receipt=json.loads((a.warm_run/'warmstart.json').read_text())
    parent=a.warm_run/'baseline_learned_mechanism_fresh_AG.pt';assert sha(parent)==receipt['checkpoint_sha256']
    parent_gain=torch.load(parent,map_location='cuda',weights_only=True)['state_dict']['shared_decoder.activity_gain']
    delta=gain.detach()-parent_gain
    order=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(223489))
    # First 96 identities are exactly those in the preceding three updates.
    groups={'recent_training_96':order[:96]}
    groups.update({f'other_FIT_quarter_{i+1}':q for i,q in enumerate(order[96:].tensor_split(4))})
    result=dict(status='in_progress',execution={k:os.environ.get(k) for k in ('GITHUB_SHA','GITHUB_RUN_ID')},
        checkpoint_sha256=training['arms']['real']['checkpoint_sha256'],graph_sha256=training['graph_sha256'],
        protocol='Unchanged checkpoint; no optimization. Full FIT query-excluded deployed readout; no hidden donors or input noise. Differentiate only 13 signed gains with cached detached forward features. Compare the actual preceding gain displacement with independent FIT groups. No TUNE/HOLD outcomes used for gradients or fitting. FIT identities were used in earlier backbone training.',
        channels=list(model.activity.outputs),gain=gain.detach().cpu().tolist(),actual_gain_displacement=delta.cpu().tolist(),groups={})
    total_gradient=torch.zeros_like(gain);total_n=0
    for name,rows in groups.items():
        gradient=torch.zeros_like(gain);pd_sum={k:0. for k in ('real','disabled','target_shuffled')}
        for batch in rows.split(64):
            with torch.no_grad():
                coeff,_=coefficient_query(model,ctx,ep,keys,batch)
                activity=model.activity(batch)
            prediction=model.shared_decoder(coeff,activity)+shift['fit'][batch]
            pd=j.r.row_pd(prediction,truth['fit'][batch]);loss=cfg['gene_corr']*(1-pd).mean()
            g=torch.autograd.grad(loss,gain)[0];gradient+=len(batch)*g.detach();pd_sum['real']+=float(pd.detach().sum())
            with torch.no_grad():
                for label,value in (('disabled',torch.zeros_like(activity)),('target_shuffled',activity[:,model.activity.null_output_permutation])):
                    pred=model.shared_decoder(coeff,value)+shift['fit'][batch]
                    pd_sum[label]+=float(j.r.row_pd(pred,truth['fit'][batch]).sum())
            del prediction,pd,loss,activity,coeff
        total_gradient+=gradient;total_n+=len(rows);gradient/=len(rows)
        result['groups'][name]=dict(n=len(rows),mean_PD={k:v/len(rows) for k,v in pd_sum.items()},
            gain_gradient=gradient.cpu().tolist(),gradient_dot_actual_displacement=float(gradient@delta),
            cosine_descent_actual_update=float(F.cosine_similarity(-gradient,delta,dim=0)),
            gradient_dot_current_gain=float(gradient@gain.detach()))
        print('SAMPLING_GROUP',name,json.dumps(result['groups'][name]),flush=True)
        (a.out/'sampling.json').write_text(json.dumps(result,indent=2)+'\n')
    total_gradient/=total_n
    recent=torch.tensor(result['groups']['recent_training_96']['gain_gradient'],device='cuda')
    others=(total_gradient*total_n-recent*96)/(total_n-96)
    result['all_FIT']=dict(n=total_n,gain_gradient=total_gradient.cpu().tolist(),
        gradient_dot_actual_displacement=float(total_gradient@delta),
        cosine_recent_other_FIT=float(F.cosine_similarity(recent,others,dim=0)),
        cosine_descent_actual_update=float(F.cosine_similarity(-total_gradient,delta,dim=0)),
        gradient_dot_current_gain=float(total_gradient@gain.detach()))
    result.update(status='complete',seconds=time.perf_counter()-start)
    (a.out/'sampling.json').write_text(json.dumps(result,indent=2)+'\n')
    print('ACTIVITY_SAMPLING_RESULT '+json.dumps(result),flush=True)


if __name__=='__main__':main()
