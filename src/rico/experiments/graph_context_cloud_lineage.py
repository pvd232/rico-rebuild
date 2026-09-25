"""Discover sealed prior artifacts in the authorized Viper workspace, read-only.

Local materializations are hints only; cloud manifests are the discovery source.
No response targets, model checkpoints, or cloud mutations are involved.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from google.cloud import storage
from viper._cloud import RevisionManifest

BUCKET = 'mantra-mlfg-prod-uscentral1-8e7a'
PREFIX = 'viper/machina/rico/'
TERMS = ('apid', 'gene_family', 'ppi_spectral', 'grn_ppr', 'multiplex', 'uniprot', 'corum', 'hgnc', 'interaction_family')

def run(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    client = storage.Client()
    bucket = client.bucket(BUCKET)
    manifests = []
    iterator = client.list_blobs(BUCKET, prefix=PREFIX, delimiter='/', page_size=1000)
    for page in iterator.pages:
        for blob in page:
            if blob.name.endswith('.manifest.json'):
                manifests.append({'key': blob.name, 'generation': str(blob.generation), 'bytes': int(blob.size), 'updated': blob.updated.isoformat()})
    (out/'manifest_catalog.json').write_text(json.dumps(manifests, indent=2))
    print('CLOUD_MANIFEST_COUNT', len(manifests), flush=True)
    def inspect(row):
        raw = bucket.blob(row['key'], generation=int(row['generation'])).download_as_bytes(timeout=120)
        manifest = RevisionManifest.model_validate_json(raw)
        assert manifest.owner == 'machina' and manifest.workspace == 'rico'
        assert row['key'] == PREFIX + manifest.revision + '.manifest.json'
        hits = []
        for file in manifest.files:
            path = str(file.path)
            if any(term in path.lower() for term in TERMS):
                hits.append({'path':path, 'sha256':file.sha256, 'bytes':file.bytes, 'revision':manifest.revision, 'key':PREFIX + manifest.revision + '/' + path, 'manifest':row, 'manifest_sha256':hashlib.sha256(raw).hexdigest()})
        return hits
    hits = []
    with ThreadPoolExecutor(max_workers=24) as pool:
        jobs = [pool.submit(inspect, row) for row in manifests]
        for i, job in enumerate(as_completed(jobs), 1):
            hits.extend(job.result())
            if i % 250 == 0:
                print('CLOUD_MANIFEST_PROGRESS', i, len(manifests), 'matched_files', len(hits), flush=True)
    hits.sort(key=lambda row:(row['path'],row['manifest']['updated']))
    (out/'cloud_prior_inventory.json').write_text(json.dumps(hits, indent=2))
    unique = {}
    for row in hits:
        key = (row['path'],row['sha256'])
        if key not in unique or row['manifest']['updated'] > unique[key]['manifest']['updated']:
            unique[key] = row
    rows = list(unique.values())
    # Small scientific metadata and source code only. Never decode responses here.
    candidates = [row for row in rows if row['bytes'] <= 2000000 and row['path'].endswith(('.json','.yaml','.yml','.py','.md')) and not any(term in row['path'] for term in ('coefficient_targets','prediction','checkpoints','truth'))]
    target = out/'cloud_metadata'; target.mkdir(exist_ok=True)
    def retrieve(row):
        raw = bucket.blob(row['key']).download_as_bytes(timeout=120)
        assert len(raw) == row['bytes'] and hashlib.sha256(raw).hexdigest() == row['sha256'], row['path']
        dest = target / (row['sha256'] + Path(row['path']).suffix)
        if not dest.exists(): dest.write_bytes(raw)
        return {**row, 'local_file':str(dest.relative_to(out))}
    retrieved = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for result in pool.map(retrieve, candidates): retrieved.append(result)
    (out/'metadata_index.json').write_text(json.dumps(retrieved,indent=2))
    local_hints = []
    for root in (Path('/home/machina/rico-apid-baseline'),Path('/home/machina/rico/experiments')):
        if not root.exists(): continue
        for dirpath, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in ('.git','.venv','__pycache__','checkpoints')]
            for name in files:
                p = Path(dirpath)/name
                if name.endswith(('.yaml','.json','.md')) and p.stat().st_size < 300000 and ('apid' in str(p).lower() or name == 'resolved.ref.yaml'):
                    text=p.read_text(errors='replace')
                    if 'apid' in text.lower() or 'apid' in str(p).lower(): local_hints.append({'path':str(p),'text':text})
    (out/'local_pointer_hints.json').write_text(json.dumps(local_hints,indent=2))
    apid = [r for r in rows if 'apid' in r['path'].lower()]
    report={'run_id':os.environ.get('GITHUB_RUN_ID'),'cloud_bucket':BUCKET,'workspace_prefix':PREFIX,'sealed_manifests':len(manifests),'matched_files':len(hits),'unique_files':len(rows),'metadata_files_verified':len(retrieved),'apid_files':len(apid),'apid_candidates':sorted(apid,key=lambda r:r['manifest']['updated'],reverse=True)[:35],'disk_free':shutil.disk_usage(out).free,'cloud_modified':False,'models_trained':0}
    (out/'lineage_summary.json').write_text(json.dumps(report,indent=2))
    print('CLOUD_LINEAGE_SUMMARY',json.dumps(report),flush=True)

if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(args.output)
