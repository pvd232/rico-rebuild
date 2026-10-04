"""Authenticate and install the frozen MIL catalog release; audit benchmark axes."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, platform, shutil
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/home/machina/rico-controlstate-stopping-experiment')
CONTRACT=Path('configs/direct_mil_external_split_contract_2026-09-29.json')
BASE_PIN=Path('configs/frozen_direct_mil_balanced304_baseline_2026-09-29.json')
BUNDLE_PIN=Path('configs/direct_mil_balanced304_inference_bundle_2026-09-29.json')

def read(p):return json.loads(Path(p).read_text())
def write(p,v):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def arrays(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def corr(a,b):
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64)
    a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
    return np.sum(a*b,1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-30)
def guard():
    # This release is explicitly authorized on the user's current mantra-rico-l4.
    if os.environ.get('GITHUB_ACTIONS')!='true' or platform.node()!='mantra-rico-l4':
        raise RuntimeError('Requires Actions on authorized mantra-rico-l4')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')

class Fetch:
    def __init__(self,out):
        from viper.gcs import GcsProvider
        self.provider=GcsProvider(out,'mantra-mlfg-prod-uscentral1-8e7a');self.manifests={};self.rows=[]
    def get(self,snapshot,path,dest,expected=None,cache=None):
        from viper.references import GcsStageResultSnapshotRef
        snap=GcsStageResultSnapshotRef(**snapshot)
        if snap.revision not in self.manifests:self.manifests[snap.revision]={e.path:e for e in self.provider.list_files(snap)}
        entry=self.manifests[snap.revision][path]
        if expected is not None:assert entry.sha256==expected,(path,entry.sha256,expected)
        dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():assert sha(dest)==entry.sha256
        elif cache is not None and Path(cache).exists() and sha(cache)==entry.sha256:shutil.copy2(cache,dest)
        else:self.provider.fetch_to_path(self.provider.file_ref(snap,path),entry,dest)
        assert sha(dest)==entry.sha256
        self.rows.append(dict(path=path,local=str(dest),sha256=entry.sha256,bytes=entry.bytes,snapshot=snapshot))
        return dest

def run(out):
    guard();out.mkdir(parents=True,exist_ok=False)
    from rico.experiments.archive import direct_mil_balance_probes as b
    b.c.base.seed_all(123460)
    pin=read(BASE_PIN);bp=read(BUNDLE_PIN);contract=read(CONTRACT);fetch=Fetch(out)
    assert sha(BASE_PIN)=='0531d3e38bd9997887b02070475fdf567dabceb1210f5a58480b9da688583b87'
    bundle=bp['bundles']['frozen_baseline'];stage=out/'bundle'
    cache=ROOT/'direct_mil_balanced_finish/36555871364-1/frozen_baseline_bundle'
    for name,row in bundle['files'].items():fetch.get(bp['snapshot'],row['path'],stage/name,row['sha256'],cache/name)
    fetch.get(bp['snapshot'],bundle['manifest_path'],stage/'manifest.json',bundle['manifest_sha256'],cache/'manifest.json')
    spec=importlib.util.spec_from_file_location('released_mil',stage/'predict.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    predictor=module.CatalogPredictor(stage);predictions={};mil_truth={};reference={};axis={}
    for split in ('fit','tune','hold'):
        row=pin['artifacts'][split+'_prediction'];p=fetch.get(pin['snapshots'][row['snapshot']],row['path'],out/'replay'/f'{split}.npz',row['sha256'],ROOT/'direct_mil_balance_probes/36550500694-1/joint/C_balance_pre/epoch16'/f'{split}.npz')
        predictions[split]=predictor.predict(split)
        for k,v in arrays(p).items():np.testing.assert_array_equal(predictions[split][k],v)
        row=pin['upstream_files'][f'active/parent/labels/{split}.npz']
        p=fetch.get(pin['snapshots'][row['snapshot']],row['path'],out/'mil_truth'/f'{split}.npz',row['sha256'],ROOT/'direct_mil_full_transfer/36539353635-1'/f'active/parent/labels/{split}.npz')
        mil_truth[split]=arrays(p);axis[split]=predictions[split]['perts'].astype(str).tolist()
    frozen_scores={s:float(b.c.panel.pearson_delta(predictions[s]['gene_delta'],mil_truth[s]['gene_delta'])) for s in ('tune','hold')}
    print('CANONICAL_REPLAY_SCORES',frozen_scores,flush=True)
    assert abs(frozen_scores['hold']-pin['canonical_HOLD'])<1e-12
    for preset,row in contract['hopfield_data'].items():
        prefix=row['path'].rsplit('/',1)[0]+'/'
        folder=out/'reference'/preset
        for name in ('data.pt','spec.json','test_truth.npz'):
            expected=row['sha256'] if name=='data.pt' else None
            fetch.get(contract['hopfield_snapshot'],prefix+name,folder/name,expected,ROOT/'response_objective/36343324983'/preset/'data'/name)
        ds=torch.load(folder/'data.pt',map_location='cpu',weights_only=True);spec=read(folder/'spec.json');truth=arrays(folder/'test_truth.npz')
        assert sha(folder/'data.pt')==spec['dataset_sha256'];assert sha(folder/'test_truth.npz')==spec['test_truth_sha256']
        reference[preset]=ds
        np.testing.assert_array_equal(ds['ids_hold'],truth['ids'])
        np.testing.assert_array_equal(ds['gene_ids'],mil_truth['hold']['response_gene_ids'])
        print('RESTORED_SPLIT',preset,{s:len(ds['ids_'+s]) for s in ('fit','tune','hold')},flush=True)
    original=reference['original'];expanded=reference['expanded']
    for s in axis:assert original['ids_'+s]==axis[s],s
    strict=contract['strict_axes'];universe=sum([axis[s] for s in ('fit','tune','hold')],[])
    used=set(sum([strict[s] for s in ('fit','tune','hold')],[]));added=[p for p in universe if p not in used]
    ex={'fit':strict['fit']+added,'tune':strict['tune'],'hold':strict['hold']}
    assert [len(ex[s]) for s in axis]==[1703,82,272]
    for s in axis:assert ex[s]==expanded['ids_'+s],s
    assert len(set(universe))==2057 and len(added)==970
    for axes in (strict,ex):
        assert not set(axes['fit'])&set(axes['tune']+axes['hold'])
        assert not set(axes['tune'])&set(axes['hold'])
    write(out/'split_axes.json',{'original':axis,'strict':strict,'expanded':ex,'unused_in_strict':added})
    truth_original=arrays(out/'reference/original/test_truth.npz')['truth']
    truth_delta=float(abs(truth_original-mil_truth['hold']['gene_delta']).max())
    audit={'verified':True,'source_commit':os.environ['GITHUB_SHA'],'run_id':os.environ['GITHUB_RUN_ID'],'host':platform.node(),
        'canonical_bundle_replay_max_error':0.,'MIL_population_scores':frozen_scores,
        'reference_population_scores':{'tune':float(b.c.panel.pearson_delta(predictions['tune']['gene_delta'],original['truth_tune'].numpy())),'hold':float(b.c.panel.pearson_delta(predictions['hold']['gene_delta'],truth_original))},
        'truth_population_max_abs_difference':truth_delta,'population_identical':truth_delta==0,
        'counts':{k:{s:len(v[s]) for s in axis} for k,v in [('original',axis),('strict',strict),('expanded',ex)]},
        'strict_train_subset_original_train':set(strict['fit'])<=set(axis['fit']),
        'newly_training_original_HOLD':sorted(set(ex['fit'])&set(axis['hold'])),
        'strict_expanded_validation_test_identical':True,'added_train_count':len(added),'extra_student_training':False}
    write(out/'audit.json',audit);write(out/'source_receipts.json',fetch.rows)
    # Install a verified immutable catalog release and atomically advance its pointer.
    serving=ROOT/'direct_mil_balanced_serving';release=serving/'20260929-full240'
    serving.mkdir(exist_ok=True)
    if release.exists():
        assert sha(release/'manifest.json')==bundle['manifest_sha256']
        for name,row in bundle['files'].items():assert sha(release/name)==row['sha256']
    else:shutil.copytree(stage,release)
    current=serving/'current';tmp=serving/f'.current-{os.environ["GITHUB_RUN_ID"]}'
    if current.exists() and not current.is_symlink():raise RuntimeError('Active release path is not a managed symlink')
    tmp.symlink_to(release.name,target_is_directory=True);os.replace(tmp,current)
    write(serving/'active.json',{'schema':'rico.mil.catalog_release.v1','release':str(release),'manifest_sha256':bundle['manifest_sha256'],'baseline_receipt_sha256':sha(BASE_PIN),'canonical_HOLD':pin['canonical_HOLD'],'student_seed_mean_HOLD':0.5910804841005716,'interface':'python current/predict.py --split hold --out predictions.npz','scope':'Pinned catalog CLI inference; no HTTP service','run_id':os.environ['GITHUB_RUN_ID'],'verification':str(out/'audit.json')})
    write(out/'deployment.json',read(serving/'active.json'))
    write(out/'runner_verification.json',dict(verified=True,canonical_bundle_replay_max_error=0.,all_source_artifact_hashes_verified=True,split_axes_verified=True,reference_population_separated=True,installed_manifest_sha256=bundle['manifest_sha256']))
    print('RELEASE_AND_SPLIT_AUDIT',json.dumps(audit),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.out)
