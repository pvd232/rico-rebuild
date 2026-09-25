"""Restore immutable targeted inputs, verify a second L4, and pin its results."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')

def restore(receipt_path):
    from viper.gcs import GcsProvider
    from viper.references import GcsFileRef, SnapshotFileRef
    root=Path('/home/machina')
    receipt=json.loads(receipt_path.read_text())
    snapshot=receipt['snapshot']
    provider=GcsProvider(root,snapshot['bucket'],prefix=snapshot['prefix'])
    def one(pair):
        row,ref=pair
        target=root/row['path']
        if not target.resolve().is_relative_to(root):
            raise ValueError('Restore destination escapes root')
        identity=SnapshotFileRef(path=ref['path'],sha256=row['sha256'],bytes=row['bytes'])
        if target.exists():
            if target.stat().st_size!=identity.bytes or digest(target)!=identity.sha256:
                raise ValueError('Existing input differs: '+row['path'])
        else:
            provider.fetch_to_path(GcsFileRef.model_validate(ref),identity,target)
        return row['path']
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths=list(pool.map(one,zip(receipt['files'],receipt['file_refs'],strict=True)))
    print('INPUTS_VERIFIED',json.dumps({'files':len(paths),'bytes':sum(r['bytes'] for r in receipt['files']),'revision':snapshot['revision']}),flush=True)

def verify(out,reference_path):
    import torch
    reference=json.loads(reference_path.read_text())
    errors={}
    for panel in ('press','graph'):
        observed=json.loads((out/panel/'summary.json').read_text())
        expected=reference[panel]
        if observed['selected_before_hold']!=expected['selected_before_hold']:
            raise ValueError('Selection changed on new runner: '+panel)
        for arm,values in expected['results'].items():
            for metric in ('tune_PearsonDelta','hold_PearsonDelta'):
                delta=abs(observed['results'][arm][metric]-values[metric])
                errors[f'{panel}/{arm}/{metric}']=delta
                if delta>1e-7:
                    raise ValueError('Runner score parity failed: '+str(errors))
    result={'host':platform.node(),'python':platform.python_version(),'torch':torch.__version__,
            'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),
            'github_sha':os.environ.get('GITHUB_SHA'),'run_id':os.environ.get('GITHUB_RUN_ID'),
            'reference_sha256':digest(reference_path),'metric_tolerance':1e-7,
            'absolute_metric_errors':errors,'max_metric_error':max(errors.values()),'verified':True}
    write(out/'runner_verification.json',result)
    print('NEW_L4_VERIFIED',json.dumps(result),flush=True)

def publish(out):
    from viper._cloud import ViperCloudDestination,manifest_revision
    from viper.gcs import GcsProvider
    from viper.references import SnapshotFileRef
    if not json.loads((out/'runner_verification.json').read_text())['verified']:
        raise ValueError('Runner verification missing')
    provider=GcsProvider(out,'mantra-mlfg-prod-uscentral1-8e7a')
    prefix='experiments/direct_mil_press_graph/'+os.environ['GITHUB_RUN_ID']+'/'
    files=sorted(p for p in out.rglob('*') if p.is_file() and p.name!='cloud_results.ref.json')
    items=tuple(SnapshotFileRef(path=prefix+p.relative_to(out).as_posix(),sha256=digest(p),bytes=p.stat().st_size) for p in files)
    snapshot=provider.publish_revision(destination=ViperCloudDestination(owner='pvd232',workspace='rico_rebuild'),
        revision=manifest_revision(items),sources={i.path:p for i,p in zip(items,files,strict=True)},files=items)
    for item in items:provider.verify_file(provider.file_ref(snapshot,item.path),item)
    result={'snapshot':snapshot.model_dump(mode='json'),'files':len(items),'bytes':sum(i.bytes for i in items),'all_cloud_files_verified':True}
    write(out/'cloud_results.ref.json',result)
    print('VIPER_RESULTS_PINNED',json.dumps(result),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['restore','verify','publish'])
    parser.add_argument('--out',type=Path)
    parser.add_argument('--receipt',type=Path)
    parser.add_argument('--reference',type=Path)
    args=parser.parse_args()
    if args.phase=='restore':restore(args.receipt)
    elif args.phase=='verify':verify(args.out,args.reference)
    else:publish(args.out)

if __name__=='__main__':main()
