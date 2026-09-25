"""Publish standalone experiment receipts and artifacts as immutable Viper snapshots.

This does not relabel the experiment as a native Viper stage execution. The
snapshot retains its actual GitHub execution, byte identities, source references,
and new HTTP source-response receipts.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from viper._cloud import ViperCloudDestination, manifest_revision
from viper.gcs import GcsProvider
from viper.references import SnapshotFileRef
from rico.experiments.graph_context_cloud_features import BUCKET,sha,save,log


def publish(root:Path,kind:str)->None:
    final=root/'cloud_snapshot.ref.json'
    provider=GcsProvider(root,BUCKET)
    if final.exists():
        receipt=json.loads(final.read_text())
        for item in receipt['files']:
            path=root/item['relative_path']
            if sha(path)!=item['sha256']:raise ValueError('published local file changed')
        return
    required='feature_receipt.json' if kind=='features' else 'verified_receipt.json'
    if not (root/required).exists():raise ValueError('cannot publish unfinished scientific bundle')
    files=[];sources={};prefix='experiments/graph_context_universe_cloud/'+kind+'/'
    for path in sorted(root.rglob('*')):
        if not path.is_file():continue
        rel=path.relative_to(root)
        if rel.parts[0] in ('sources','__pycache__') or '__pycache__' in rel.parts:continue
        if path.suffix in ('.log','.tmp','.pyc') or path.name.startswith('cloud_snapshot'):continue
        # Large scientific inputs already have their own verified cloud references.
        if path.stat().st_size>1_000_000_000:raise ValueError('unexpected large output in publication scope')
        identity=SnapshotFileRef(path=prefix+rel.as_posix(),sha256=sha(path),bytes=path.stat().st_size)
        files.append(identity);sources[identity.path]=path
    manifest={'schema':'rico.standalone-graph-context-snapshot.v1','kind':kind,'native_viper_stage_execution':False,'verification_receipt':required,'files':[f.model_dump(mode='json') for f in files]}
    raw=(json.dumps(manifest,sort_keys=True,separators=(',',':'))+'\n').encode();manifest_path=prefix+'publication_manifest.json'
    manifest_identity=SnapshotFileRef(path=manifest_path,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw));files.append(manifest_identity);sources[manifest_path]=raw
    # A revision hashes sorted path, byte count and content digest for every
    # member. It is not the byte digest of an arbitrary JSON manifest.
    revision=manifest_revision(tuple(files))
    snapshot=provider.publish_revision(destination=ViperCloudDestination(owner='pvd232',workspace='rico_rebuild'),revision=revision,sources=sources,files=tuple(files))
    verification=provider.file_ref(snapshot,manifest_path);provider.verify_file(verification,manifest_identity)
    if provider.fetch(verification)!=raw:raise ValueError('cloud publication manifest replay mismatch')
    published=[]
    for f in files:
        if f.path==manifest_path:continue
        reference=provider.file_ref(snapshot,f.path);provider.verify_file(reference,f)
        published.append({'relative_path':f.path.removeprefix(prefix),'sha256':f.sha256,'bytes':f.bytes,'stored_at':reference.model_dump(mode='json')})
    receipt={'snapshot':snapshot.model_dump(mode='json'),'manifest':{'sha256':manifest_identity.sha256,'bytes':manifest_identity.bytes,'stored_at':verification.model_dump(mode='json')},'file_count':len(files),'all_cloud_files_verified':True,'files':published,'native_viper_stage_execution':False}
    save(final,receipt);log('VIPER_CLOUD_SNAPSHOT_PUBLISHED',{k:v for k,v in receipt.items() if k!='files'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--kind',required=True,choices=('features','comparison'));a=p.parse_args();publish(a.root,a.kind)
