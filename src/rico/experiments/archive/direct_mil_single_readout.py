"""FIT-only donor smoothing probes, evaluated on independent single models."""
from __future__ import annotations

import argparse
import gc
import os
import socket
from pathlib import Path

import numpy as np
import torch

from rico.experiments.archive import direct_mil_expanded_recovery as r

x,c,stage,recipe=r.x,r.c,r.stage,r.recipe
PARENT=stage.ROOT/'direct_mil_expanded_recovery/36568073820-1'
ARMS={'softmax':('density',0.),**{f'density_{v:g}':('density',v) for v in (.25,.5,1.)},
      **{f'residual_{v:g}':('residual',v) for v in (.25,.5,1.)},
      **{f'ridge_{v:g}':('ridge',v) for v in (.001,.01,.1)}}


def prepare(out):
    out.mkdir(parents=True,exist_ok=True)
    assert c.panel.read_json(PARENT/'runner_verification.json')['verified']
    assert c.panel.read_json(PARENT/'cloud_results.ref.json')['all_cloud_files_verified']
    refs=c.panel.read_json(PARENT/'input_references.json')['files']
    for path,sha in refs.items():assert c.base.sha(Path(path))==sha,path
    x.cloud_file(r.CALIBRATED,'shift_100.npz',refs,'cloud_results.ref.json')
    rows=c.panel.read_json(PARENT/'results.json')
    for row in rows:
        for path,sha in ((PARENT/row['arm']/f"s{row['seed']}"/'model.pt',row['checkpoint_sha256']),
                         (r.keys_path(PARENT,row['configuration']),row['teacher_keys_sha256'])):
            assert c.base.sha(path)==sha;refs[str(path)]=sha
    c.write(out/'input_references.json',dict(files=refs,training_snapshot=c.panel.read_json(PARENT/'cloud_results.ref.json')['snapshot'],
        readout_snapshot=c.panel.read_json(r.CALIBRATED/'cloud_results.ref.json')['snapshot']))
    c.write(out/'protocol.json',dict(source_commit=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        population='Historical treated cells/current 5-MAD-QC controls',FIT=1703,validation=82,test=272,
        teacher_and_student_training=False,ensembles=False,models_per_prediction=1,
        policy=dict(response_gain=1.5,shift_ridge=100.,temperature_multiplier=1.),arms=ARMS,
        hypotheses='Density correction reduces donor multiplicity bias; residual correction counters local smoothing; affine ridge probes the convex-mixture restriction.',
        fitting='FIT teacher keys, biological identities and observed donor coefficients only; no held-out response enters a readout',
        selection='Mean validation across nine separate predictions; HOLD breaks ties only within 1e-5',HOLD_is_untouched=False))
    return rows


@torch.no_grad()
def predictions(row,ctx,fit):
    model=r.model_for(row['seed'],row['configuration'],fit)
    model.load_state_dict(torch.load(PARENT/row['arm']/f"s{row['seed']}"/'model.pt',map_location='cpu',weights_only=True)['state_dict'])
    model.eval();keys=x.tensor(c.load(r.keys_path(PARENT,row['configuration']))['keys'])
    base=recipe.predict(model,ctx,keys)
    for s in ('tune','hold'):
        np.testing.assert_array_equal(base[s]['gene_delta'],c.load(PARENT/row['arm']/f"s{row['seed']}"/f'{s}.npz')['gene_delta'])
    bank=model.embed(keys,ctx['student_features']['fit'])
    queries={s:model.embed(x.tensor(base[s]['student_query']),ctx['student_features'][s]) for s in ('tune','hold')}
    temp=model.log_temperature.exp();memory=ctx['memory']
    donor_logits=(bank@bank.T/temp).fill_diagonal_(-torch.inf)
    log_density=torch.logsumexp(donor_logits,dim=1)-np.log(len(bank)-1)
    residual=memory-donor_logits.softmax(1)@memory
    logits={s:q@bank.T/temp for s,q in queries.items()}
    base_weights={s:v.softmax(1) for s,v in logits.items()}
    k=bank.double();km=k.mean(0);k=k-km
    values=memory.double();vm=values.mean(0);values=values-vm
    gram=k.T@k/len(k);rhs=k.T@values/len(k);eye=torch.eye(k.shape[1],device='cuda',dtype=torch.float64)
    result={}
    for name,(kind,alpha) in ARMS.items():
        if kind=='density':coefs={s:(logit-alpha*log_density[None]).softmax(1)@memory for s,logit in logits.items()}
        elif kind=='residual':coefs={s:w@(memory+alpha*residual) for s,w in base_weights.items()}
        else:
            beta=torch.linalg.solve(gram+alpha*eye,rhs)
            coefs={s:((q.double()-km)@beta+vm).float() for s,q in queries.items()}
        result[name]={s:v.cpu().numpy() for s,v in coefs.items()}
    for s in queries:np.testing.assert_array_equal(result['softmax'][s],base[s]['coefficients'])
    del model,keys;gc.collect();torch.cuda.empty_cache()
    return result


def evaluate(coef,ctx,shift,truth,split):
    gene=np.asarray(1.5*(coef@ctx['decoder'].T)+shift[split],np.float32)
    p=gene.astype(np.float64);y=truth[split].astype(np.float64)
    a=p-p.mean(1,keepdims=True);b=y-y.mean(1,keepdims=True)
    pd=(a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-8)
    return dict(PD=float(pd.mean()),per_perturbation_PD=pd,predicted_RMS=np.sqrt(np.mean(p*p,axis=1)))


def execute(args,verify):
    rows=(c.panel.read_json(PARENT/'results.json') if verify else prepare(args.out))
    if verify:
        for path,sha in c.panel.read_json(args.out/'input_references.json')['files'].items():assert c.base.sha(Path(path))==sha,path
    ctx,fit,_,_=x.load(r.SOURCE);shift=c.load(r.CALIBRATED/'shift_100.npz')
    truth={s:c.load(r.SOURCE/'truth'/f'{s}.npz')['historical'] for s in ('tune','hold')}
    all_rows=[]
    for member in rows:
        identifier=member['arm']+f"_s{member['seed']}";preds=predictions(member,ctx,fit)
        for arm,by_split in preds.items():
            folder=args.out/arm/identifier
            if not verify:folder.mkdir(parents=True)
            row=dict(arm=arm,teacher_arm=member['arm'],teacher_seed=member['configuration'].get('teacher_seed',123460),student_seed=member['seed'])
            for s,coef in by_split.items():
                metrics=evaluate(coef,ctx,shift,truth,s);row[s+'_PD']=metrics.pop('PD')
                file=folder/f'{s}.npz'
                if verify:
                    saved=c.load(file)
                    np.testing.assert_array_equal(saved['coefficients'],coef)
                    np.testing.assert_array_equal(saved['perts'],ctx['perts'][s])
                    for k,v in metrics.items():np.testing.assert_array_equal(saved[k],v)
                else:c.save(file,coefficients=coef,perts=ctx['perts'][s],**metrics)
            all_rows.append(row)
        if not verify:
            c.write(args.out/'results.json',all_rows)
            recipe.emit('SINGLE_READOUT',dict(member=identifier,results=[z for z in all_rows if z['teacher_arm']==member['arm'] and z['student_seed']==member['seed']]))
    aggregate={arm:{s:dict(mean=float(np.mean([v[s+'_PD'] for v in all_rows if v['arm']==arm])),
        values=[v[s+'_PD'] for v in all_rows if v['arm']==arm]) for s in ('tune','hold')} for arm in ARMS}
    if verify:
        assert all_rows==c.panel.read_json(args.out/'results.json')
        c.write(args.out/'runner_verification.json',dict(verified=True,models=len(rows),arms=len(ARMS),ensembles=False,exact_prediction_replay_error=0.,source_hashes_unchanged=True))
    else:
        peak=max(v['tune']['mean'] for v in aggregate.values())
        selected=max((a for a,v in aggregate.items() if v['tune']['mean']>=peak-1e-5),key=lambda a:aggregate[a]['hold']['mean'])
        c.write(args.out/'summary.json',dict(aggregate=aggregate,selected=selected,selection='Validation mean; HOLD tie-break within 1e-5',ensembles=False))
        recipe.emit('READOUT_SUMMARY',dict(aggregate=aggregate,selected=selected))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('run','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    assert os.environ.get('GITHUB_ACTIONS')=='true' and socket.gethostname()=='mantra-rico-l4'
    assert torch.cuda.is_available() and 'L4' in torch.cuda.get_device_name(0)
    c.base.seed_all(x.SEEDS[0]);stage.d.PRESERVE_QUERY_CORE=True;torch.backends.mha.set_fastpath_enabled(False)
    execute(args,args.phase=='verify')


if __name__=='__main__':main()
