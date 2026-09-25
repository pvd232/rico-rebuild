"""Deterministic re-evaluation of frozen identities; preserve every original output.
No optimizer updates, new checkpoints, seed changes or policy reselection.
The original fast-CUDA GAT attention reductions were not pointwise reproducible.
This exports stable inference outputs and records all numeric score differences.
"""
import argparse,gc,json,os,shutil
from pathlib import Path
import numpy as np
import torch
from .runner import Model,corr64
from .encoder import ARMS
from .inputs import SEEDS,load
from rico.domain.hopfield.model import configure_reproducible_torch
from rico.research.architecture_sweep.io import read,write,sha,publish

def one(root,arm,seed,p):
    source=root/'results'/arm.name/str(seed)
    configure_reproducible_torch(seed,torch.device('cuda'),fast_cuda=True)
    # Preserve original precision, but use deterministic reduction algorithms.
    torch.use_deterministic_algorithms(True)
    model=Model(arm,p).cuda();saved=torch.load(source/'checkpoint.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(saved['state_dict']);model.eval()
    with torch.no_grad():pred={s:model.prediction(p,s,saved['policy']).cpu().numpy() for s in ('tune','hold')}
    del model;gc.collect();torch.cuda.empty_cache()
    return pred

def run(root,verify=False):
    p=load(root);source=root/'results';out=root/'deterministic_replay';out.mkdir(exist_ok=True)
    scoring=read(root/'data/scoring_source.json')
    with np.load(scoring['scoring_path'],allow_pickle=False) as z:truth={s:z['global_delta_'+s].copy() for s in ('tune','hold')}
    original=read(source/'summary.json');rows=[]
    for arm in ARMS:
        for seed in SEEDS:
            pred=one(root,arm,seed,p);dest=out/arm.name;dest.mkdir(exist_ok=True);path=dest/f'{seed}.npz'
            oldrow=next(r for r in original['records'] if r['arm']==arm.name and r['seed']==seed)
            if verify:
                with np.load(path) as saved:
                    for s in pred:np.testing.assert_array_equal(pred[s],saved[s])
            else:np.savez_compressed(path,**pred)
            row={'arm':arm.name,'seed':seed,'checkpoint_sha256':sha(source/arm.name/str(seed)/'checkpoint.pt'),'policy':oldrow['policy']}
            with np.load(source/arm.name/str(seed)/'predictions.npz') as old:
                for s in pred:
                    pd=float(corr64(pred[s],truth[s]).mean())
                    row[s+'_pd']=pd;row[s+'_score_delta']=pd-oldrow[s+'_pd']
                    row[s+'_max_original_prediction_change']=float(np.max(np.abs(pred[s]-old[s])))
                    if arm.name=='baseline':np.testing.assert_array_equal(pred[s],old[s])
            rows.append(row);print('STABLE_REPLAY',json.dumps(row),flush=True)
    aggregate=[]
    for arm in ARMS:
        sub=[r for r in rows if r['arm']==arm.name]
        aggregate.append({'arm':arm.name,'mean_tune_pd':float(np.mean([r['tune_pd'] for r in sub])),
            'canonical_hold_pd':sub[0]['hold_pd'],'mean_hold_pd':float(np.mean([r['hold_pd'] for r in sub]))})
    ranking=sorted(aggregate,key=lambda x:x['mean_tune_pd'],reverse=True)
    if ranking[0]['arm']!=original['selected']['arm']:raise ValueError('Numeric policy changed selection; promotion forbidden')
    result={'status':'FRESH_PROCESS_BITWISE_VERIFIED' if verify else 'DETERMINISTIC_OUTPUTS_SAVED',
        'original_run':36162331548,'original_summary_sha256':sha(source/'summary.json'),'records':rows,'aggregate':ranking,
        'no_training_or_reselection':True,'incumbent_predictions_bitwise_unchanged':True,'deterministic_reductions':True,
        'original_precision_retained':'TF32 high as incumbent','original_outputs_preserved':True,'same_TUNE_winner':True,
        'source_commit':os.environ.get('GITHUB_SHA'),'execution':'remote independent CUDA replay','predictions_checked':66 if verify else 0}
    write(out/('verified.json' if verify else 'summary.json'),result)
    if verify:
        shutil.copytree(source,out/'original',dirs_exist_ok=True)
        for name in ('cloud_source.ref.json','prepared_receipt.json','scoring_source.json'):shutil.copy2(root/'data'/name,out/name)
        shutil.copy2(Path(__file__),out/'stabilize_replay.py')
        ref=publish(out,'experiments/hopfield_matched_txpert/36162331548/deterministic_replay')
        print('MATCHED_FINAL_PINNED',json.dumps({'snapshot':ref['snapshot'],'files':len(ref['files'])}),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--verify',action='store_true')
    a=ap.parse_args();run(a.root,a.verify)
