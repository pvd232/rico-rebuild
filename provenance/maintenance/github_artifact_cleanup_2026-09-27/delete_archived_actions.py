"""Delete only exact GitHub artifact copies authenticated in a verified Viper archive."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib, json, subprocess, datetime
ROOT=Path('/Users/machina/Developer/ChatGPT/rico-ag-context-pair-20260925/provenance/maintenance/github_artifact_cleanup_2026-09-27')
REPO='pvd232/rico-rebuild'
def read(p): return json.loads(Path(p).read_text())
def write(p,v): Path(p).write_text(json.dumps(v,indent=2,sort_keys=True)+chr(10))
def api(path): return json.loads(subprocess.check_output(['gh','api',path],text=True))
receipt=read(ROOT/'archive_cloud.ref.json')
items=read(ROOT/'archived_artifacts.json')
assert receipt['all_cloud_files_verified'] and receipt['raw_github_zip_digests_verified']
assert receipt['snapshot']['revision']=='ced5be32f8ec99cfb18b36a1f56237446ea485b9cd485c0e08e4bcb0398ee695'
assert len(items)==59 and len({a['id'] for a in items})==59
manifest={x['path']:x for x in receipt['files']}
meta=manifest[receipt['model_prefix']+'downloaded.json']
assert hashlib.sha256((ROOT/'archived_artifacts.json').read_bytes()).hexdigest()==meta['sha256']
for a in items:
    m=manifest[receipt['model_prefix']+a['archive_filename']]
    assert m['sha256']==a['archive_sha256']==a['digest'].split(':')[1]
    assert m['bytes']==a['size_in_bytes']
    assert a['run_status_verified']=='completed' and a['created_at']<'2026-09-27T12:00:00Z'
plan={'repository':REPO,'archive_snapshot':receipt['snapshot'],'artifact_ids':[a['id'] for a in items], 'bytes':sum(a['size_in_bytes'] for a in items),'operation':'DELETE artifact only; preserve run histories, logs, workflows, caches, and cloud archives','utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
write(ROOT/'deletion_plan.json',plan)
def delete(a):
    current=api(f'repos/{REPO}/actions/artifacts/{a["id"]}')
    for k in ('id','name','size_in_bytes','digest'):
        if current[k]!=a[k]: raise ValueError('Changed artifact '+str(a['id']))
    run=api(f'repos/{REPO}/actions/runs/{a["workflow_run"]["id"]}')
    if run['status']!='completed': raise ValueError('Active run '+str(run['id']))
    p=subprocess.run(['gh','api','--include','--method','DELETE',f'repos/{REPO}/actions/artifacts/{a["id"]}'],text=True,capture_output=True,check=True)
    status=p.stdout.splitlines()[0]
    if ' 204 ' not in status+' ': raise ValueError('Unexpected delete response '+status)
    return {'id':a['id'],'name':a['name'],'bytes':a['size_in_bytes'],'http_status':204,'archive_path':receipt['model_prefix']+a['archive_filename'],'archive_sha256':a['archive_sha256'],'run_id':run['id']}
results=[]
with ThreadPoolExecutor(max_workers=4) as ex:
    futures={ex.submit(delete,a):a for a in items}
    for future in as_completed(futures):
        a=futures[future]
        try: result=future.result()
        except Exception as e: result={'id':a['id'],'error':str(e)}
        results.append(result);write(ROOT/'deletion_results.json',results)
        print('DELETED',len(results),'of',len(items),result.get('http_status',result.get('error')),flush=True)
assert all(r.get('http_status')==204 for r in results), 'Partial cleanup; inspect deletion_results'
pages=json.loads(subprocess.check_output(['gh','api','--paginate','--slurp',f'repos/{REPO}/actions/artifacts?per_page=100'],text=True))
write(ROOT/'inventory_after.json',pages)
remaining=[a for p in pages for a in p['artifacts']]
assert not set(plan['artifact_ids']) & {a['id'] for a in remaining}
summary={'deleted_artifacts':len(results),'deleted_bytes':sum(r['bytes'] for r in results),'remaining_artifacts':len(remaining),'remaining_bytes':sum(a['size_in_bytes'] for a in remaining),'all_deletions_http_204':True,'all_deleted_ids_absent':True,'archive_snapshot':receipt['snapshot'],'workflow_runs_deleted':0,'workflows_deleted':0,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
write(ROOT/'summary.json',summary)
print('CLEANUP_COMPLETE',json.dumps(summary),flush=True)
