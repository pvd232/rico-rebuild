"""Resume source preparation with bounded-disk streaming; never delete old runs."""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import os
import shutil
from pathlib import Path
from google.cloud import storage
from viper.gcs import GcsProvider
from viper.references import GcsFileRef,SnapshotFileRef
from rico.experiments import graph_context_universe_preparation as prep
from rico.experiments import asymmetric_family64_oof as base
from rico.experiments.graph_context_source_resolution import BUCKET,digest

STREAMS={}
STREAM_RECEIPTS=[]
ORIGINAL_PARSE=prep.inter._parse_tabular


def restore_sources(out):
    rows=json.loads(prep.RESOLVED.read_text());prep.CACHE.mkdir(parents=True,exist_ok=True)
    provider=GcsProvider(prep.CACHE,BUCKET);paths={};receipt=[]
    before=shutil.disk_usage(prep.CACHE)
    print('DISK_BEFORE',json.dumps({'free':before.free,'total':before.total}),flush=True)
    for row in rows:
        a=row['stage']['artifacts'][row['artifact']['artifact_name']]
        if a['kind']!='file':raise ValueError('nonfile source')
        ident=a['file'];loc=dict(row['stage_snapshot'])
        if loc['kind']=='viper_cloud':loc.update(kind='gcs',bucket=BUCKET,prefix='viper')
        loc['path']=ident['path'];key=row['group']+'/'+row['name']
        target=prep.CACHE/ident['sha256']/Path(ident['path']).name
        mode='verified_local'
        if ident['bytes']>1_000_000_000:
            if key!='ppi/intact':raise ValueError('unexpected large source')
            target=prep.CACHE/'streamed'/row['name'];STREAMS[str(target)]={'identity':ident,'location':loc};mode='stream_raw_bytes_verified_after_parse'
        elif target.exists():
            if target.stat().st_size!=ident['bytes'] or digest(target)!=ident['sha256']:raise ValueError('source checksum mismatch')
        else:
            if shutil.disk_usage(prep.CACHE).free < ident['bytes']+200_000_000:raise RuntimeError('insufficient disk for small source without deleting user data')
            provider.fetch_to_path(GcsFileRef.model_validate(loc),SnapshotFileRef.model_validate(ident),target)
        paths[key]=str(target);receipt.append({'key':key,'path':str(target),'identity':ident,'location':loc,'mode':mode})
        print('CONTEXT_SOURCE_MODE',json.dumps({'key':key,'mode':mode,'bytes':ident['bytes']}),flush=True)
    base.save_json(out/'restored_sources.json',receipt)
    return paths


class DigestReader(io.RawIOBase):
    def __init__(self,raw):
        self.raw=raw;self.h=hashlib.sha256();self.count=0
    def readable(self):return True
    def readinto(self,b):
        value=self.raw.read(len(b))
        if not value:return 0
        self.h.update(value);self.count+=len(value);b[:len(value)]=value;return len(value)


def parse(path,context):
    if str(path) not in STREAMS:return ORIGINAL_PARSE(path,context)
    ref=STREAMS[str(path)];loc=ref['location'];identity=ref['identity']
    key='/'.join((loc['prefix'],loc['owner'],loc['workspace'],loc['revision'],loc['path']))
    client=storage.Client();blob=client.bucket(loc['bucket']).blob(key)
    edges=[];count=0
    with blob.open('rb',chunk_size=8<<20) as raw:
        digesting=DigestReader(raw)
        with io.TextIOWrapper(io.BufferedReader(digesting,buffer_size=1<<20),encoding='utf-8',newline='') as text:
            for count,row in enumerate(csv.reader(text,delimiter='\t'),1):
                prep.inter._append_tabular_row(edges,context,count,row)
                if count%250000==0:print('CONTEXT_STREAM_PROGRESS',json.dumps({'source':context.source_id,'rows':count,'bytes':digesting.count}),flush=True)
        actual=digesting.h.hexdigest();size=digesting.count
    if actual!=identity['sha256'] or size!=identity['bytes']:raise ValueError('stream source checksum mismatch')
    receipt={'source':context.source_id,'sha256':actual,'bytes':size,'rows':count,'disk_bytes':0}
    STREAM_RECEIPTS.append(receipt);print('CONTEXT_STREAM_VERIFIED',json.dumps(receipt),flush=True)
    return edges,count


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    prep.restore_sources=restore_sources;prep.inter._parse_tabular=parse
    prep.build(a.output)
    report={'run_id':os.environ.get('GITHUB_RUN_ID'),'streams':STREAM_RECEIPTS,'code_sha256':base.sha(Path(__file__)),
            'original_preparation_code_sha256':base.sha(Path(prep.__file__)),'free_disk_after':shutil.disk_usage(prep.CACHE).free,
            'deleted_existing_runs':False,'optimizer_updates':0}
    base.save_json(a.output/'streaming_receipt.json',report)
    print('CONTEXT_STREAMING_COMPLETE',json.dumps(report),flush=True)

if __name__=='__main__':main()
