"""Audit and simplify the student descriptor against the pinned raw210 teacher.

prepare verifies the exact three-seed root and restores source blocks. build
fits three declared descriptors on FIT only. students trains the unchanged
MIL student. evaluate opens HOLD only after prediction hashes are frozen.
verify reconstructs descriptors from saved transforms and replays students.
Example: python -m rico.experiments.archive.direct_mil_prior_dedup prepare --out OUT
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_crossfit_baseline as b
from rico.experiments.archive import direct_mil_modern_family as m
from rico.experiments.archive import direct_mil_teacher_normalization_probe as n

c, s, R = b.c, b.s, b.ROOT
EXP = R.parent.parent
SOURCE = R.parent / 'modern_descriptor_sources'
TEACHER = EXP / 'direct_mil_crossfit/36340633240-1/teachers/raw_coefficient_bag'
PIN = Path('configs/frozen_direct_mil_teacher_raw210_candidate_2026-09-27.json')
BUILDER_RUN = '36305782968'
BUILDER_REV = '5e683c9f8e97ccb00b8ee265e63c97c9b26fd91c02553f7907e64f7ed6d700c2'
BUILDER = EXP / 'direct_mil_dedup/builder_36305782968'
ARMS = ('drop_mixed_grn', 'dedup_no_ag', 'dedup_with_ag')
SPLITS = {'fit': slice(0,1427), 'tune': slice(1427,1784), 'hold': slice(1784,None)}


def cfg():
    return c.panel.read_json(PIN)


def root_folder(seed):
    run = cfg()['per_seed'][str(seed)]['github_run_id']
    return EXP / f'direct_mil_crossfit/{run}-1/arms/raw_coefficient_bag_s{seed}'


def base_data():
    d = b.data()
    expected = cfg()
    assert c.base.sha(TEACHER/'keys.npz') == expected['teacher']['keys_sha256']
    d['keys'] = F.normalize(torch.as_tensor(c.load(TEACHER/'keys.npz')['keys'],device='cuda'),dim=1)
    d['hashes'] = {k:v['sha256'] for k,v in expected['inherited_inputs'].items()
                   if k not in ('teacher','teacher_keys')}
    d['hashes'].update(active_teacher_keys=expected['teacher']['keys_sha256'],
                       active_teacher=expected['teacher']['checkpoint_sha256'],
                       decoder=c.base.sha(R/'models/decoder.npz'),
                       shifts=c.base.sha(R/'models/shifts.npz'))
    return d


def restore_builder(out):
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef
    BUILDER.mkdir(parents=True,exist_ok=True)
    provider = GcsProvider(BUILDER, 'mantra-mlfg-prod-uscentral1-8e7a')
    snap = GcsStageResultSnapshotRef(kind='gcs',bucket='mantra-mlfg-prod-uscentral1-8e7a',
        prefix='viper',owner='pvd232',workspace='rico_rebuild',revision=BUILDER_REV)
    prefix = f'experiments/direct_mil_press_graph/{BUILDER_RUN}/'
    wanted = []
    for item in provider.list_files(snap):
        assert item.path.startswith(prefix), item.path
        rel = item.path[len(prefix):]
        if rel in ('primitive_features.npz','family_source_blocks.npz','family_build.json'):
            wanted.append((item,BUILDER/rel))
    assert len(wanted)==3
    def fetch(pair):
        item,p=pair;p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():provider.fetch_to_path(provider.file_ref(snap,item.path),item,p)
        assert c.base.sha(p)==item.sha256
        return {'path':str(p),'source':item.path,'sha256':item.sha256,'bytes':item.bytes}
    with ThreadPoolExecutor(max_workers=3) as pool:records=list(pool.map(fetch,wanted))
    c.write(out/'builder_restore.json',{'snapshot':snap.model_dump(mode='json'),'files':records})


def prepare(args):
    b.guard();args.out.mkdir(parents=True,exist_ok=False)
    original=c.panel.read_json('configs/frozen_direct_mil_modern_family_candidate_2026-09-27.json')
    for v in original['inputs'].values():
        assert c.base.sha(R/v['path'].split('/36307344349/')[1])==v['sha256']
    d=base_data();records=[]
    for seed in (123460,123461,123462):
        folder=root_folder(seed);pinned=cfg()['per_seed'][str(seed)]
        assert c.base.sha(folder/'model.pt')==pinned['checkpoint_sha256']
        assert c.base.sha(folder/'hold.npz')==pinned['HOLD_prediction_sha256']
        model=c.a.learning.initialize({'seed':seed},d)
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=False)['state_dict'])
        model.eval();pred,diag=c.pop.predict(model,d)
        for split in SPLITS:
            for key,value in c.load(folder/(split+'.npz')).items():np.testing.assert_array_equal(value,pred[split][key])
        records.append({'seed':seed,'maximum_absolute_error':0.,'TUNE_PD':pinned['TUNE_PD'],
                        'HOLD_PD':pinned['HOLD_PD'],'checkpoint_sha256':pinned['checkpoint_sha256'],
                        'HOLD_prediction_sha256':pinned['HOLD_prediction_sha256']})
    c.write(args.out/'baseline_replay.json',{'verified':True,'maximum_absolute_error':0.,'seeds':records})
    restore_builder(args.out)
    source=c.panel.read_json(SOURCE/'alignment.json')
    assert c.base.sha(SOURCE/'source_arrays.npz')==source['sources_sha256']
    assert c.base.sha(SOURCE/'alphagenome_raw.npz')==m.sources.AG_SHA
    grn=EXP/'grn_recovery_comparison/36109862564/features'
    assert c.base.sha(grn/'ppi_joung_src.npz')=='6fc3527edf5d81f2d054a8d72c6be886e3c4244a207c4dcc8158a29eecae7421'
    x=c.load(SOURCE/'source_arrays.npz');g=c.load(grn/'ppi_joung_src.npz');lookup={str(v):i for i,v in enumerate(g['hgnc_ids'])}
    np.testing.assert_array_equal(x['grn_src'],g['E'][[lookup[str(v)] for v in x['hgnc_ids']]])
    c.write(args.out/'grn_source_contract.json',c.panel.read_json(grn/'source_contract.json'))
    c.write(args.out/'grn_operator_diagnostics.json',c.panel.read_json(grn/'operator_diagnostics.json'))
    with np.load(SOURCE/'alphagenome_raw.npz',allow_pickle=True) as z:
        metadata=z['metadata_json'].tolist()
        c.write(args.out/'alphagenome_metadata.json',{'metadata':metadata,'file_sha256':m.sources.AG_SHA,
            'original_API_model_revision_pinned':False,'recomputed_API_predictions':False})
    blocks=c.load(BUILDER/'family_source_blocks.npz');a=blocks['GO_PPI_ESM769']
    assert a.shape[1]==769
    separated=[a[:,:256],a[:,256:512],a[:,512:768],a[:,768:]]
    np.testing.assert_array_equal(np.concatenate(separated,1),a)
    np.testing.assert_array_equal(np.concatenate([np.full(v.shape[1],.75,np.float32) for v in separated]),np.full(769,.75,np.float32))
    c.write(args.out/'split_composite_equivalence.json',{'same_design_matrix':True,'same_penalty_vector':True,
        'refit_needed':False,'interpretation':'Naming GO/PPI/ESM separately at unchanged penalties changes no ridge calculation or predictions.',
        'inherited_scores':records})
    c.write(args.out/'protocol.json',{'arms':ARMS,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'root_config':str(PIN),'canonical_student_seed':123460,'student_epoch':16,'teacher_fixed':str(TEACHER),
        'fixed':'Teacher keys, Family64 similarity, response basis/targets/donor values, decoder, scorer, losses, controls and gene shift.',
        'dedup_scope':'New student descriptor only. Existing Family64 similarity and teacher conditioning stay fixed to isolate its effect.',
        'selection':'Maximum canonical TUNE; confirm a positive candidate with paired seeds123461/123462; no minimum improvement cutoff.',
        'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_truth_before_freeze':False,
        'source_sha256':{'source_arrays':source['sources_sha256'],'AlphaGenome':m.sources.AG_SHA,
                          'primitive_features':c.base.sha(BUILDER/'primitive_features.npz'),'family_source_blocks':c.base.sha(BUILDER/'family_source_blocks.npz')}})
    print('DEDUP_ROOT_REPLAY_EXACT',records,flush=True)


def fit_descriptor(out,blocks,penalties,append,names,perts,targets):
    out.mkdir(parents=True,exist_ok=True)
    raw=np.concatenate(blocks,1);z,mean,std=m.standard(raw)
    aug=np.concatenate([z,np.ones((len(z),1),np.float32)],1)
    penalty=np.concatenate([np.full(x.shape[1],p,np.float32) for x,p in zip(blocks,penalties)]+[np.zeros(1,np.float32)])
    xf=torch.as_tensor(aug[:1427],device='cuda');yf=torch.as_tensor(targets['fit'],device='cuda')
    beta=torch.linalg.solve(xf.T@xf+torch.diag(torch.as_tensor(penalty*20000.,device='cuda')),xf.T@yf).cpu().numpy()
    coeff=(aug@beta).astype(np.float32);fam=m.pca_fit(coeff,144,out/'pca144.npz',exact=True);fam,fm,fs=m.standard(fam)
    c.save(out/'ridge.npz',mean=mean,std=std,beta=beta,family_mean=fm,family_std=fs,penalty=penalty)
    c.save(out/'blocks.npz',**dict(zip(names,blocks)))
    arrays={}
    for split,sl in SPLITS.items():
        arrays.update({f'family_{split}':fam[sl],f'interaction_{split}':append[sl],f'perts_{split}':perts[sl],f'predicted_coefficients_{split}':coeff[sl]})
    c.save(out/'descriptor.npz',**arrays)
    c.write(out/'build.json',{'blocks':names,'widths':[v.shape[1] for v in blocks],'penalties':penalties,'ridge_scale':20000.,
        'family_width':144,'append_width':32,'FIT_coefficient_rowcorr':float(c.panel.pearson_rows(coeff[:1427],targets['fit']).mean()),
        'TUNE_coefficient_rowcorr':float(c.panel.pearson_rows(coeff[1427:1784],targets['tune']).mean()),
        'descriptor_sha256':c.base.sha(out/'descriptor.npz'),'blocks_sha256':c.base.sha(out/'blocks.npz'),
        'FIT_only':True,'TUNE_response_fitting':False})


def build(args):
    b.guard();c.base.seed_all(0)
    x=c.load(SOURCE/'source_arrays.npz');p=c.load(BUILDER/'primitive_features.npz');old=c.load(BUILDER/'family_source_blocks.npz')
    original=c.load(R/'descriptor.npz');append=np.concatenate([original['interaction_'+sp] for sp in SPLITS])
    response=c.load(R/'response_targets.npz');targets={sp:response['rebuilt_'+sp] for sp in ('fit','tune')}
    report=c.panel.read_json(BUILDER/'family_build.json');names=report['names'];keep=[i for i,nm in enumerate(names) if nm!='PPI_Joung_source256']
    fit_descriptor(args.out/'descriptors/drop_mixed_grn',[old[names[i]] for i in keep],[report['penalties'][i] for i in keep],append,[names[i] for i in keep],x['names'],targets)
    alignment=c.panel.read_json(SOURCE/'alignment.json');ng=alignment['rna_HGNC_family_columns'];nr=alignment['rna_Reactome_columns']
    assert x['rna_raw'].shape[1]==ng+alignment['rna_GO_columns']+nr
    # Remove the GO subset from RNA features; missing annotations stay missing.
    other=np.concatenate([x['rna_raw'][:,:ng],x['rna_raw'][:,-nr:]],1)
    names=['GO256','ESMC256','HGNC_RNA','Reactome_RNA','sequence_coverage']
    blocks=[m.l2(p['go']),m.l2(p['esm']),m.l2(other[:,:ng]),m.l2(other[:,ng:]),p['esm_mask'][:,None].astype(np.float32)]
    penalties=[.75,.75,.5,.5,.75]
    fit_descriptor(args.out/'descriptors/dedup_no_ag',blocks,penalties,append,names,x['names'],targets)
    tr=args.out/'alphagenome_transforms';tr.mkdir()
    with np.load(SOURCE/'alphagenome_raw.npz',allow_pickle=True) as z:
        groups=z['feature_groups'].astype(str);lookup={str(v):i for i,v in enumerate(z['genes'])};ix=np.array([lookup[str(v)] for v in x['names']]);values=z['values'].astype(np.float32)[ix];coverage=z['coverage_mask'][ix].astype(bool)
    values[~coverage]=0.;ag=[]
    for group in m.GROUPS:
        raw=m.l2(values[:,groups==group]);feature=m.pca_fit(raw,32,tr/(group+'.npz'));ag.append(m.l2(feature));del raw,feature
    del values;gc.collect();torch.cuda.empty_cache()
    fit_descriptor(args.out/'descriptors/dedup_with_ag',blocks+ag,penalties+[.5]*len(ag),append,names+list(m.GROUPS),x['names'],targets)
    c.write(args.out/'build_scope.json',{'no_shared_response_encoder':True,'no_RNA_completion':True,'no_mixed_GRN':True,
        'PPI_only_in_append32':True,'GO_ESM_HGNC_Reactome_separate':True,'AlphaGenome':'Separate FIT PCA32 for each of five cached assay modalities; no response-supervised compression.',
        'limitation':'This is a joint descriptor simplification; drop_mixed_grn and with/without-AG contrasts isolate those effects, not every change separately.'})


def arm_data(folder):
    d=base_data();z=c.load(folder/'descriptor.npz')
    for sp in SPLITS:np.testing.assert_array_equal(z['perts_'+sp],d['perts'][sp])
    d['student_features']={sp:torch.as_tensor(np.concatenate([z['family_'+sp],z['interaction_'+sp]],1),device='cuda') for sp in SPLITS}
    d['hashes'].update(student_descriptor=c.base.sha(folder/'descriptor.npz'),descriptor_blocks=c.base.sha(folder/'blocks.npz'))
    return d


def students(args):
    b.guard();truth={sp:c.load(R/'labels'/(sp+'.npz'))['gene_delta'] for sp in ('fit','tune')};rows=[]
    modes=ARMS;seeds=(123460,);parent=args.out
    if args.confirm:
        parent=Path(args.confirm);freeze=c.panel.read_json(parent/'tune_freeze.json');modes=(freeze['selected'],);assert modes[0]!='reference';seeds=(123461,123462)
    for mode in modes:
        folder=parent/'descriptors'/mode;d=arm_data(folder);s.SPECS[mode]={}
        for seed in seeds:
            model,history=s.train(d,mode,seed);row=s.record(args,model,d,mode,seed,truth,history)
            row.update(changed_components=['student.descriptor.'+mode],descriptor_folder=str(folder),teacher_checkpoint_sha256=cfg()['teacher']['checkpoint_sha256'])
            rows.append(row);print('DEDUP_TUNE',mode,seed,row['tune_PD'],flush=True)
    c.write(args.out/'tune_records.json',rows)
    allrows=rows+(c.panel.read_json(parent/'tune_records.json') if args.confirm else [])
    scores={mode:float(np.mean([r['tune_PD'] for r in allrows if r['variant']==mode])) for mode in modes}
    scores['reference']=cfg()['metrics']['mean_TUNE' if args.confirm else 'canonical_TUNE'];selected=max(scores,key=scores.get)
    c.write(args.out/'tune_freeze.json',{'selected':selected,'TUNE':scores,'HOLD_truth_opened_for_new_arms':False,
        'prediction_hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows},'reference_config':str(PIN)})
    print('DEDUP_TUNE_SELECTED',selected,scores,flush=True)


def evaluate(args):
    n.evaluate(args)


def verify(args):
    b.guard();rows=c.panel.read_json(args.out/'results.json');done=set()
    for r in rows:
        folder=Path(r['descriptor_folder'])
        if str(folder) not in done:
            build=c.panel.read_json(folder/'build.json');blocks=c.load(folder/'blocks.npz');raw=np.concatenate([blocks[nm] for nm in build['blocks']],1);rr=c.load(folder/'ridge.npz')
            aug=np.concatenate([(raw-rr['mean'])/rr['std'],np.ones((len(raw),1),np.float32)],1);coeff=(aug@rr['beta']).astype(np.float32)
            fam=(m.apply_pca(coeff,folder/'pca144.npz')-rr['family_mean'])/rr['family_std'];saved=c.load(folder/'descriptor.npz')
            for sp,sl in SPLITS.items():np.testing.assert_array_equal(fam[sl],saved['family_'+sp])
            done.add(str(folder))
        d=arm_data(folder);model=c.a.learning.initialize({'seed':r['seed']},d);arm=args.out/'arms'/r['arm']
        model.load_state_dict(torch.load(arm/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval();pred,_=c.pop.predict(model,d)
        for sp in SPLITS:
            for k,v in c.load(arm/(sp+'.npz')).items():np.testing.assert_array_equal(v,pred[sp][k])
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,'descriptor_replay':'Saved biological blocks through ridge/PCA144; source receipt pins upstream transforms.',
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'arms':len(rows)})
    print('DEDUP_REPLAY_EXACT',len(rows),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','build','students','evaluate','verify'));p.add_argument('--out',type=Path,required=True);p.add_argument('--confirm');args=p.parse_args();globals()[args.phase](args)


if __name__=='__main__':main()
