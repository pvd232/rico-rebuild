"""Archive large completed-run GitHub artifact ZIPs into verified Viper Cloud.
No GitHub deletion occurs in this program."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib, json, subprocess, shutil, sys, zipfile, time
from viper._cloud import ViperCloudDestination, manifest_revision
from viper.gcs import GcsProvider
from viper.references import SnapshotFileRef
ROOT=Path('/home/machina/rico-controlstate-stopping-experiment/maintenance/actions_archive_20260927')
ROOT.mkdir(parents=True,exist_ok=True)
REPO='pvd232/rico-rebuild'
def load(p): return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p); t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(v,indent=2,sort_keys=True)+chr(10)); t.replace(p)
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def api(path): return json.loads(subprocess.check_output(['gh','api',path],text=True))
shutil.copy2(sys.argv[1],ROOT/'inventory_before.json')
shutil.copy2(__file__,ROOT/'archive_actions.py')
all_items=[a for page in load(sys.argv[1]) for a in page['artifacts']]
items=[a for a in all_items if a['size_in_bytes']>10*2**20 and a['created_at']<'2026-09-27T12:00:00Z' and not a['expired']]
assert items and len({a['id'] for a in items})==len(items)
write(ROOT/'planned_artifacts.json',items)
print('ARCHIVE_PLAN',len(items),sum(a['size_in_bytes'] for a in items),flush=True)
def download(a):
    current=api(f'repos/{REPO}/actions/artifacts/{a["id"]}')
    for k in ('id','name','size_in_bytes','digest'):
        if current[k]!=a[k]: raise ValueError('Artifact changed: '+str(a['id']))
    run=api(f'repos/{REPO}/actions/runs/{a["workflow_run"]["id"]}')
    if run['status']!='completed': raise ValueError('Run is active')
    expected=a.get('digest','')
    if not expected.startswith('sha256:'): raise ValueError('Missing source digest')
    target=ROOT/(str(a['id'])+'.zip')
    if not target.exists() or sha(target)!=expected.split(':',1)[1]:
        partial=target.with_suffix('.part')
        with partial.open('wb') as f:
            subprocess.run(['gh','api',f'repos/{REPO}/actions/artifacts/{a["id"]}/zip'],stdout=f,check=True)
        if sha(partial)!=expected.split(':',1)[1]: raise ValueError('Source SHA256 mismatch')
        if partial.stat().st_size!=a['size_in_bytes']: raise ValueError('Source size mismatch')
        if not zipfile.is_zipfile(partial): raise ValueError('Not a ZIP')
        partial.replace(target)
    return {**a,'archive_filename':target.name,'archive_sha256':sha(target),'run_status_verified':run['status']}
records=[]
with ThreadPoolExecutor(max_workers=6) as ex:
    jobs={ex.submit(download,a):a for a in items}
    for f in as_completed(jobs):
        records.append(f.result()); write(ROOT/'downloaded.json',records)
        print('ARCHIVED_LOCAL',len(records),'of',len(items),records[-1]['id'],flush=True)
records.sort(key=lambda x:x['id']); write(ROOT/'downloaded.json',records)
prefix='maintenance/github_artifact_archive/20260927/'
files=[]; sources={}
for p in sorted(ROOT.iterdir()):
    if not p.is_file() or p.name.endswith(('.tmp','.part','.log')) or p.name=='cloud_snapshot.ref.json': continue
    item=SnapshotFileRef(path=prefix+p.name,sha256=sha(p),bytes=p.stat().st_size)
    files.append(item); sources[item.path]=p
provider=GcsProvider(ROOT,'mantra-mlfg-prod-uscentral1-8e7a')
print('VIPER_PUBLISH',len(files),flush=True)
snapshot=provider.publish_revision(destination=ViperCloudDestination(owner='pvd232',workspace='rico_rebuild'),revision=manifest_revision(tuple(files)),sources=sources,files=tuple(files))
def check(item): provider.verify_file(provider.file_ref(snapshot,item.path),item)
with ThreadPoolExecutor(max_workers=8) as ex: list(ex.map(check,files))
receipt={'snapshot':snapshot.model_dump(mode='json'),'model_prefix':prefix,'files':[x.model_dump(mode='json') for x in files],'all_cloud_files_verified':True,'artifact_count':len(records),'artifact_bytes':sum(a['size_in_bytes'] for a in records),'raw_github_zip_digests_verified':True,'github_deletions_performed':False}
write(ROOT/'cloud_snapshot.ref.json',receipt)
print('ARCHIVE_VERIFIED',json.dumps({k:receipt[k] for k in ('snapshot','artifact_count','artifact_bytes','all_cloud_files_verified')}),flush=True)
