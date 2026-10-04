"""FIT-derived similarity heads on the same frozen clean biological identity.

First compare three metric heads with the student frozen, then retrain one
student using the TUNE-best head. No extra source or legacy vector is read.
"""
from __future__ import annotations
import argparse,gc,os,shutil
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_identity_regularized as r

t,c,d,s=r.t,r.c,r.d,r.s
PARENT=r.PARENT.parent/'36355121351-1'
MODES=('unstandardized_response64','response_coefficient_geometry','decoded_response_geometry')


def prepare(args):
    d.b.guard();args.out.mkdir(parents=True,exist_ok=False)
    cloud=c.panel.read_json(PARENT/'cloud_results.ref.json');assert cloud['all_cloud_files_verified']
    assert c.panel.read_json(PARENT/'runner_verification.json')['maximum_absolute_error']==0.
    state=c.load(PARENT/'identities/linear_graph/ridge.npz')
    scale=state['output_std'].reshape(-1)
    whiten=np.asarray(state['target_scale']).reshape(-1)
    heads={MODES[0]:np.diag(scale),MODES[1]:np.diag(scale*whiten)}
    decoder=c.load(r.R/'models/decoder.npz')['decoder']
    w=(scale*whiten)[:,None]*state['target_basis'].T@decoder.T
    w-=w.mean(1,keepdims=True)
    eig,vec=np.linalg.eigh(w@w.T)
    assert eig.min()>-1e-8*eig.max()
    heads[MODES[2]]=vec*np.sqrt(np.maximum(eig,0))[None,:]
    c.save(args.out/'metric_heads.npz',**{k:v.astype(np.float32) for k,v in heads.items()})
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'parent_viper':cloud['snapshot'],'shared_identity':'Parent linear_graph64, unchanged for all consumers; only an explicit similarity head changes',
        'heads':{'unstandardized_response64':'Undo FIT predicted-coordinate variance equalization; retain centered whitened true-response64 frame',
                 'response_coefficient_geometry':'Additionally undo response singular-value whitening; orthonormal basis preserves coefficient-space cosine',
                 'decoded_response_geometry':'FIT-derived Gram square root exactly represents row-centered decoded-gene similarity in64 dimensions'},
        'screen':'Three frozen-student heads, fixed temperature0.2 and weight4; choose by TUNE then retrain only winner with aligned training/inference',
        'frozen':'All source arrays, shared identity, teacher keys, response basis/donors/decoder, control state and gene shift',
        'no_legacy_identity':True,'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,
        'HOLD_response_truth_access_before_prediction_freeze':False})


def data_for(out,mode):
    data=t.make_data(PARENT,'linear_graph')
    head=t.tensor(c.load(out/'metric_heads.npz')[mode])
    data['similarity']={sp:z@head for sp,z in data['legacy'].items()}
    data['hashes']['similarity_heads']=c.base.sha(out/'metric_heads.npz')
    return data


def train(args):
    d.b.guard();rows=[];truth={sp:c.load(r.R/'labels'/(sp+'.npz'))['gene_delta'] for sp in ('fit','tune')}
    ck=torch.load(PARENT/'arms/linear_graph_s123460/model.pt',map_location='cuda',weights_only=False)
    for mode in MODES:
        data=data_for(args.out,mode);model=r.initialize_student(123460,data);model.load_state_dict(ck['state_dict']);model.eval();s.SPECS[mode]={}
        row=s.record(args,model,data,mode,123460,truth,[],reused=True)
        row.update(consistent_shared_identity=True,similarity_head=mode,legacy_biological_dependencies_retained=False,
                   changed_components=['similarity.FIT_derived_metric_head.'+mode],training_inference_scorer_aligned=False)
        rows.append(row);del model,data;gc.collect();torch.cuda.empty_cache()
    winner=max(rows,key=lambda x:x['tune_PD'])['variant']
    c.write(args.out/'head_selection.json',{'selected':winner,'TUNE':{v['variant']:v['tune_PD'] for v in rows},'HOLD_truth_opened':False})
    data=data_for(args.out,winner);variant='aligned_'+winner;s.SPECS[variant]={}
    model,history=r.train_student(data,123460)
    row=s.record(args,model,data,variant,123460,truth,history)
    row.update(consistent_shared_identity=True,similarity_head=winner,legacy_biological_dependencies_retained=False,
               changed_components=['similarity.FIT_derived_metric_head.'+winner,'student.retrain_with_aligned_metric'],training_inference_scorer_aligned=True)
    rows.append(row);c.write(args.out/'tune_records.json',rows)
    c.write(args.out/'tune_freeze.json',{'selected':variant,'selection_scope':'Only aligned retraining is deployment eligible',
        'TUNE':{v['variant']:v['tune_PD'] for v in rows},'HOLD_truth_opened_for_new_arms':False,
        'prediction_hashes':{v['arm']:v['hold_prediction_sha256'] for v in rows}})


def verify(args):
    d.b.guard()
    for row in c.panel.read_json(args.out/'results.json'):
        data=data_for(args.out,row['similarity_head']);model=r.initialize_student(row['seed'],data);arm=args.out/'arms'/row['arm']
        model.load_state_dict(torch.load(arm/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval()
        actual,_=c.pop.predict(model,data)
        for sp in d.SPLITS:
            for k,v in c.load(arm/(sp+'.npz')).items():np.testing.assert_array_equal(actual[sp][k],v)
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','train','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if args.phase=='evaluate':t.norm.evaluate(args)
    else:globals()[args.phase](args)
if __name__=='__main__':main()
