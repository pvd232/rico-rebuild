"""Resolve pinned scientific source artifacts; no model or response-label reads."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import yaml
from google.cloud import storage

PROD=Path('/home/machina/rico')
BUCKET='mantra-mlfg-prod-uscentral1-8e7a'
PPI=PROD/'experiments/interaction_family/runs/canonical/01M2VYJ0XRZX3AST61RT9VY7ZX'
GF=PROD/'experiments/family64_noninteraction/runs/canonical/01M2VZG5R28P83VHNQQMQ763E0/stages/build_gene_family/spec.yaml'


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for a in iter(lambda:f.read(1<<22),b''):h.update(a)
    return h.hexdigest()


def resolve(out:Path):
    out.mkdir(parents=True,exist_ok=True)
    client=storage.Client(); metadata=out/'metadata';metadata.mkdir(exist_ok=True)
    def location(loc):
        loc=dict(loc)
        if loc['kind']=='viper_cloud':loc.update(kind='gcs',bucket=BUCKET,prefix='viper')
        if loc['kind']!='gcs' or loc['bucket']!=BUCKET or loc['owner']!='machina' or loc['workspace']!='rico':
            raise ValueError('unsupported scientific snapshot location: '+str(loc))
        return loc
    def read(ref):
        loc=location(ref['stored_at']);key='/'.join((loc['prefix'],loc['owner'],loc['workspace'],loc['revision'],loc['path']))
        p=metadata/(ref['sha256']+'.yaml')
        if not p.exists():p.write_bytes(client.bucket(loc['bucket']).blob(key).download_as_bytes())
        if p.stat().st_size!=ref['bytes'] or digest(p)!=ref['sha256']:raise ValueError('metadata checksum mismatch')
        return yaml.safe_load(p.read_text())
    specs={'ppi':yaml.safe_load((PPI/'stages/build_ppi_union/spec.yaml').read_text()),
           'corum':yaml.safe_load((PPI/'stages/compress_corum/spec.yaml').read_text()),
           'gene_family':yaml.safe_load(GF.read_text())}
    resolved=[]
    for group,spec in specs.items():
        for name,input in spec['inputs'].items():
            if input['kind']!='stored' or name in ('gene_catalog',):continue
            ptr=read(input['pointer']);run=read(ptr['run'])
            if run['status']!='succeeded':raise ValueError('source run not succeeded')
            attempt=next((read(r) for r in run['attempts'] if read(r).get('attempt_id')==run['successful_attempt_id']),None)
            st=next(s for s in attempt['resolved_stages'] if s['stage_id']==ptr['artifact']['stage_id'])
            stage=read({**st['resolved_spec'],'stored_at':{**st['snapshot'],'path':st['resolved_spec']['path']}})
            row={'group':group,'name':name,'requested_path':input['path'],'pointer':input['pointer'],'artifact':ptr['artifact'],'stage_snapshot':st['snapshot'],'stage':stage}
            resolved.append(row)
            print('RESOLVED_SOURCE',json.dumps({'group':group,'name':name,'stage_keys':list(stage),'artifact':ptr['artifact']}),flush=True)
    (out/'resolved_sources.json').write_text(json.dumps(resolved,indent=2))
    print('SOURCE_POINTERS_VERIFIED',len(resolved),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();resolve(a.output)
