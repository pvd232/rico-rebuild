"""Confirm the requested disjoint graph/non-graph architecture on three seeds.

Architecture preference is explicit; it is not the global maximum-TUNE arm.
Epoch and scorer are the within-architecture TUNE winners already frozen.
"""
from __future__ import annotations
import argparse
import os
import shutil
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_coherent_branches as b

p,c,t,d,s,R=b.p,b.c,b.t,b.d,b.s,b.R
PARENT=p.a.EXP/'direct_mil_coherent/36360601436-1'
SCORER=p.a.EXP/'direct_mil_coherent/36360797584-1'
MODE='graph_separate'


def prepare(args):
    d.b.guard();args.out.mkdir(parents=True,exist_ok=False)
    for root in (PARENT,SCORER):
        assert c.panel.read_json(root/'runner_verification.json')['maximum_absolute_error']==0.
        assert c.panel.read_json(root/'cloud_results.ref.json')['all_cloud_files_verified']
    candidates=[r for r in c.panel.read_json(SCORER/'tune_records.json') if r['identity_mode']==MODE and r['arm'].startswith('frozen_')]
    best=max(candidates,key=lambda r:r['tune_PD'])
    assert best['temperature']==.2 and best['family_weight']==4. and best['student_epoch']==8
    for name in ('fixed','inputs'):shutil.copytree(PARENT/name,args.out/name,copy_function=os.link)
    for name in ('teachers','identities'):shutil.copytree(PARENT/name/MODE,args.out/name/MODE,copy_function=os.link)
    shutil.copyfile(PARENT/'source_registry.json',args.out/'source_registry.json');(args.out/'code').mkdir()
    row=max([r for r in c.panel.read_json(PARENT/'tune_records.json') if r['identity_mode']==MODE],key=lambda r:r['tune_PD'])
    assert row['student_epoch']==8
    p.link(PARENT/'arms'/row['arm']/'model.pt',args.out/'reference/model.pt')
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'parent':str(PARENT),'source_viper':c.panel.read_json(PARENT/'cloud_results.ref.json')['snapshot'],
        'architecture':'Disjoint nongraph response64 + complete graph-profile PCA112; same176 for student, rebuilt teacher and cosine.',
        'architecture_selection':'Requested graph/non-graph structure. Not the global maximum-TUNE model; canonical HOLD was already known when choosing what to package.',
        'prior_canonical_HOLD_known':True,'epoch_and_scorer_selection':'Within-architecture TUNE winners, frozen before new seed predictions.',
        'student_epoch':8,'teacher_epoch':10,'temperature':.2,'family_weight':4.,'seeds':[123460,123461,123462],
        'reference_checkpoint_sha256':row['checkpoint_sha256'],'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,
        'FIT_plus_TUNE_refit':False,'new_seed_HOLD_response_truth_access_before_prediction_freeze':False,
        'fixed':'Identity sources/transforms, teacher, response basis/values/decoder and all control components.'})


def train(args):
    d.b.guard();data=b.data_for(args.out,MODE);truth={sp:c.load(R/'labels'/(sp+'.npz'))['gene_delta'] for sp in ('fit','tune')};rows=[];s.SPECS[MODE]={}
    for seed in (123460,123461,123462):
        if seed==123460:
            model=b.initialize(seed,data);model.load_state_dict(torch.load(args.out/'reference/model.pt',map_location='cuda',weights_only=False)['state_dict']);history=[]
        else:model,history=s.train(data,MODE,seed,epochs=8)
        row=s.record(args,model,data,MODE,seed,truth,history,epoch=8,name=f'{MODE}_e8_s{seed}',reused=seed==123460)
        row.update(identity_mode=MODE,consistent_identity_consumers=True,teacher_epochs=10,temperature=.2,family_weight=4.,
            legacy_biological_embedding_consumed=False,duplicate_PPI_path=False,fixed_control_branch=True,
            teacher_checkpoint_sha256=data['hashes']['teacher'],teacher_keys_sha256=data['hashes']['teacher_keys'],
            changed_components=[] if seed==123460 else ['student.seed'],training_scoring_matches_inference=True)
        rows.append(row)
    c.write(args.out/'tune_records.json',rows)
    c.write(args.out/'tune_freeze.json',{'selected':MODE+'_e8','selected_arms':[r['arm'] for r in rows],'selected_epoch':8,
        'mean_TUNE':float(np.mean([r['tune_PD'] for r in rows])),'all_predictions_frozen':True,'HOLD_truth_opened_for_new_arms':False,
        'architecture_scope':'Requested graph/non-graph model; not global maximum TUNE selection.',
        'prediction_hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows}})


def evaluate(args):p.evaluate(args)
def verify(args):b.verify(args)

def main():
    x=argparse.ArgumentParser(description=__doc__);x.add_argument('phase',choices=('prepare','train','evaluate','verify'));x.add_argument('--out',type=Path,required=True)
    args=x.parse_args();globals()[args.phase](args)

if __name__=='__main__':main()
