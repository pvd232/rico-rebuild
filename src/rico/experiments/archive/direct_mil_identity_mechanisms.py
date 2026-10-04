"""Restore legacy consumers one at a time to locate the identity regression.

These diagnostic arms are not eligible for the clean identity deployment.
"""
from __future__ import annotations
import argparse, gc, os
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_identity_regularized as r

t,c,d,s=r.t,r.c,r.d,r.s
PARENT=t.a.EXP/'direct_mil_identity/36355121351-1'
ROOT=t.a.EXP/'direct_mil_dedup/36347941028-1'
SPECS={'student_only':(True,False,False),'student_similarity':(True,False,True),
       'student_teacher':(True,True,False),'teacher_only':(False,True,False)}


def data_for(mode):
    student,teacher,similarity=SPECS[mode]
    old=d.arm_data(ROOT/'descriptors/source_ppi_only')
    new=t.make_data(PARENT,'linear_graph')
    data={**old,'hashes':{**old['hashes'],'diagnostic_new_identity':new['hashes']['biological_identity']}}
    if student:data['student_features']=new['student_features']
    if similarity:data['similarity']=new['similarity']
    if teacher:
        data['keys']=new['keys'];data['hashes'].update(active_teacher=new['hashes']['teacher'],active_teacher_keys=new['hashes']['teacher_keys'])
    return data


def initialize(mode,data,seed):
    return r.initialize_student(seed,data) if SPECS[mode][0] else c.a.learning.initialize({'seed':seed},data)


def prepare(args):
    d.b.guard();args.out.mkdir(parents=True)
    (args.out/'code').mkdir()
    assert c.panel.read_json(PARENT/'runner_verification.json')['maximum_absolute_error']==0.
    cloud=c.panel.read_json(PARENT/'cloud_results.ref.json');assert cloud['all_cloud_files_verified']
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'parent_viper':cloud['snapshot'],'components':['student_input64','teacher_conditioning_and_keys','similarity64'],
        'specs':SPECS,'fully_clean_parent':'linear_graph','scope':'Diagnostic only; restored legacy consumers prohibit clean production promotion.',
        'fixed':'Student16, raw210 teacher10, source arrays, coefficient basis/donors, control path and all losses/scoring',
        'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_prediction_freeze':False})


def train(args):
    d.b.guard();rows=[];truth={sp:c.load(r.R/'labels'/(sp+'.npz'))['gene_delta'] for sp in ('fit','tune')}
    for mode in SPECS:
        data=data_for(mode);s.SPECS[mode]={}
        model,history=r.train_student(data,123460) if SPECS[mode][0] else s.train(data,mode,123460)
        row=s.record(args,model,data,mode,123460,truth,history)
        row.update(diagnostic_only=True,consistent_identity_consumers=False,
            changed_components=[n for n,b in zip(('student_input64','teacher_conditioning_and_keys','similarity64'),SPECS[mode]) if b],
            teacher_checkpoint_sha256=data['hashes']['active_teacher'],legacy_biological_dependencies_retained=True)
        rows.append(row);c.write(args.out/'tune_records.json',rows)
        del model,data;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'tune_freeze.json',{'selected':None,'production_eligible':False,
        'TUNE':{v['variant']:v['tune_PD'] for v in rows},'HOLD_truth_opened_for_new_arms':False,
        'prediction_hashes':{v['arm']:v['hold_prediction_sha256'] for v in rows}})


def verify(args):
    d.b.guard()
    for row in c.panel.read_json(args.out/'results.json'):
        mode=row['variant'];data=data_for(mode);model=initialize(mode,data,row['seed']);folder=args.out/'arms'/row['arm']
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval()
        pred,_=c.pop.predict(model,data)
        for sp in d.SPLITS:
            for k,v in c.load(folder/(sp+'.npz')).items():np.testing.assert_array_equal(pred[sp][k],v)
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','train','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if args.phase=='evaluate':t.norm.evaluate(args)
    else:globals()[args.phase](args)
if __name__=='__main__':main()
