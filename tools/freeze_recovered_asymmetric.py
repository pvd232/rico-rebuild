"""Export only the TUNE-selected clean recovery model; no training or reselection."""
from __future__ import annotations
import argparse, hashlib, inspect, json, os, shutil
from pathlib import Path
import numpy as np
from rico.domain.asymmetric_hopfield import file_sha
from rico.domain.asymmetric_calibrated import CalibratedAsymmetricHopfield, REQUIRED

PARENT=Path('/home/machina/rico-controlstate-stopping-experiment/asymmetric_clean_recovery/36150356110')
PARENT_FREEZE='4a4d3abb15569809574d066f9dfdd2d14a84a56fa3764d07f74aa4a97cc42402'

def read(p):return json.loads(Path(p).read_text())
def write(p,obj):Path(p).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
def hashes(root):return {str(p.relative_to(root)):file_sha(p) for p in sorted(root.rglob('*')) if p.is_file()}
def score(a,b):
    a=a.astype(np.float64);b=b.astype(np.float64);a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True)
    return (a*b).sum(1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-12)


def run(out):
    if file_sha(PARENT/'frozen.json')!=PARENT_FREEZE:raise ValueError('Source selection drift')
    summary=read(PARENT/'summary.json');verified=read(PARENT/'verified.json');original=read(PARENT/'frozen.json')
    cloud=read(PARENT/'cloud_snapshot.ref.json')
    if verified['summary_sha256']!=file_sha(PARENT/'summary.json') or verified['all_prediction_matrices_exact']!=150:
        raise ValueError('Parent not independently verified')
    ranking=read(PARENT/'tune_ranking.json')
    selected=ranking['selected']
    if selected!=summary['selected_arm'] or selected!=original['selected_arm']:raise ValueError('Selection mismatch')
    if ranking['ranking'][0]['arm']!=selected or ranking['HOLD_response_arrays_read']!=0:raise ValueError('Not TUNE selected')
    if summary['selected']['mean_tune_pd']<=summary['baseline']['mean_tune_pd']:raise ValueError('No TUNE improvement')
    out.mkdir(parents=True,exist_ok=False)
    for name in ('inference.npz','queries.npz','alignment.json','shift_contract.json'):
        shutil.copy2(PARENT/name,out/name)
    shutil.copytree(PARENT/'shared_mil',out/'shared_mil')
    shutil.copytree(PARENT/'code',out/'code')
    shutil.copy2(Path(__file__),out/'code'/Path(__file__).name)
    shutil.copytree(PARENT/'checkpoints'/selected,out/'checkpoints'/selected)
    provenance=out/'campaign';provenance.mkdir()
    for name in ('frozen.json','experiment_spec.json','experiment_spec.yaml','tune_ranking.json','summary.json','verified.json','cloud_snapshot.ref.json','REPORT.md'):
        shutil.copy2(PARENT/name,provenance/name)
    for seed in original['seeds']:
        shutil.copy2(PARENT/'predictions'/selected/f'{seed}.npz',out/f'predictions_{seed}.npz')
        shutil.copy2(PARENT/'scores'/selected/f'{seed}.npz',out/f'scores_{seed}.npz')
        shutil.copy2(PARENT/'histories'/selected/f'{seed}.json',out/f'history_{seed}.json')
    selected_rows=[r for r in summary['results'] if r['arm']==selected]
    selection={'status':'FROZEN_CLEAN_RECOVERED','parent_run':36150356110,'export_run':os.environ.get('GITHUB_RUN_ID'),
        'parent_commit':summary['commit'],'export_commit':os.environ.get('GITHUB_SHA'),'parent_freeze_sha256':PARENT_FREEZE,
        'canonical_seed':123457,'selected_arm':selected,'models':selected_rows,'selected':summary['selected'],'baseline':summary['baseline'],
        'selection':'original mean-TUNE ranking; canonical seed unchanged; no new selection during export',
        'adapter':original['arms'][selected],'absolute_response_block_scale':0.2,'absolute_family_block_scale':1.4,
        'upstream_artifacts_unchanged':True,'MIL_unchanged':True,'new_optimizer_updates':0,'parent_cloud':cloud,
        'qualification':'Developmental HOLD previously inspected; no untouched-test claim'}
    write(out/'selection.json',selection)
    frozen={'schema':'rico.clean-asymmetric-calibration.v1','status':'FROZEN_CLEAN_RECOVERED','selected_arm':selected,
        'canonical_seed':123457,'seeds':original['seeds'],'arms':{selected:original['arms'][selected]},'alignment':original['alignment'],
        'parent_freeze_sha256':PARENT_FREEZE,'run_id':os.environ.get('GITHUB_RUN_ID'),'training_run':36150356110,
        'selection':'same TUNE-selected checkpoint and policies; export only','artifact_sha256':hashes(out)}
    write(out/'frozen.json',frozen)
    shift=read(out/'shift_contract.json')
    with np.load(shift['scoring_path']) as z:truth={s:z['global_delta_'+s].copy() for s in ('tune','hold')}
    with np.load(out/'queries.npz') as z:queries={s:(z['family_'+s].copy(),z['control_'+s].copy()) for s in truth}
    for seed in frozen['seeds']:
        model=CalibratedAsymmetricHopfield(out,seed=seed,device='cuda')
        with np.load(out/f'predictions_{seed}.npz') as pred,np.load(out/f'scores_{seed}.npz') as scores:
            for split in truth:
                actual=model.predict(*queries[split]);np.testing.assert_array_equal(actual,pred[split])
                np.testing.assert_allclose(score(actual,truth[split]),scores[split],atol=1e-12,rtol=0)
    for name,digest in REQUIRED.items():
        if file_sha(Path(original['alignment']['sources'][name]['path']))!=digest:raise ValueError('Clean prior drift')
    receipt={'status':'VERIFIED_FROZEN_CLEAN_RECOVERED','all_six_selected_predictions_exact':True,'source_priors_unchanged':True,
        'frozen_sha256':file_sha(out/'frozen.json'),'selection_sha256':file_sha(out/'selection.json'),'selected':summary['selected'],
        'no_retraining_or_reselection':True,'canonical_seed_unchanged':True,'MIL_unchanged':True}
    write(out/'verified.json',receipt)
    from viper._cloud import ViperCloudDestination,manifest_revision
    from viper.gcs import GcsProvider
    from viper.references import SnapshotFileRef
    prefix='models/asymmetric_clean_recovered/'+str(os.environ['GITHUB_RUN_ID'])+'/'
    provider=GcsProvider(out,'mantra-mlfg-prod-uscentral1-8e7a');items=[];sources={}
    for rel,digest in hashes(out).items():
        p=out/rel;item=SnapshotFileRef(path=prefix+rel,sha256=digest,bytes=p.stat().st_size)
        items.append(item);sources[item.path]=p
    snapshot=provider.publish_revision(destination=ViperCloudDestination(owner='pvd232',workspace='rico_rebuild'),
        revision=manifest_revision(tuple(items)),sources=sources,files=tuple(items))
    for item in items:provider.verify_file(provider.file_ref(snapshot,item.path),item)
    ref={'status':'FROZEN_PINNED','snapshot':snapshot.model_dump(mode='json'),'model_prefix':prefix,'file_count':len(items),
         'all_cloud_files_verified':True,'frozen_sha256':file_sha(out/'frozen.json'),'native_viper_stage_execution':False}
    write(out/'cloud_snapshot.ref.json',ref)
    print('RECOVERED_MODEL_FROZEN',json.dumps({'verified':receipt,'cloud':ref},sort_keys=True),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
