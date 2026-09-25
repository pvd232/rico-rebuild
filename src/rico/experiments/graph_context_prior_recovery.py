"""Recover scientific priors by verified Viper DAG traversal, never response labels."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
import yaml
from google.cloud import storage
from viper.gcs import GcsProvider
from viper.references import GcsFileRef, SnapshotFileRef

BUCKET = 'mantra-mlfg-prod-uscentral1-8e7a'
ROOT = Path('/home/machina/rico-apid-baseline')
ROOTS = {
    'corrected_interactions': ('experiments/interaction_family/runs/canonical/01M38N4WY7C9VRB6AQ1A1TVB1J/resolved.ref.yaml', ('build_ppi_union','compress_ppi_spectral','compress_corum')),
    'corrected_annotations': ('experiments/family64_noninteraction/runs/canonical/01M38P15QSE4Z1TPWEG1KEGH1H/resolved.ref.yaml', ('build_gene_family','build_joung_tfatlas')),
    'corrected_diffusion': ('experiments/k562_multiplex_graph_diffusion_and_family64_stored_source_derived_joung/runs/multiplex_closed_form/01M38PBZAZKWN4AFJKSTCRA9BX/resolved.ref.yaml', ('build_multiplex_graph_diffusion',)),
}
ALLOWED = {('machina','rico'), ('pvd232','rico_rebuild')}

def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()

class Recovery:
    def __init__(self,out:Path):
        self.out=out; out.mkdir(parents=True,exist_ok=True)
        self.client=storage.Client(); self.provider=GcsProvider(out,BUCKET)
        self.runs={}; self.stages={}; self.records=[]; self.metadata=[]
    def location(self,raw:dict) -> dict:
        loc=dict(raw)
        if loc['kind']=='viper_cloud': loc.update(kind='gcs',bucket=BUCKET,prefix='viper')
        if loc['kind']!='gcs' or loc['bucket']!=BUCKET or (loc['owner'],loc['workspace']) not in ALLOWED:
            raise ValueError('unapproved scientific storage location')
        return loc
    def materialize(self,identity:dict,location:dict,*,metadata:bool=False) -> Path:
        loc=self.location(location)
        p=self.out/('metadata' if metadata else 'payloads')/identity['sha256']/Path(loc['path']).name
        if p.exists():
            if p.stat().st_size!=identity['bytes'] or sha(p)!=identity['sha256']: raise ValueError('cache identity mismatch')
        else:
            if shutil.disk_usage(self.out).free < identity['bytes']+500_000_000: raise RuntimeError('insufficient bounded source scratch space')
            p.parent.mkdir(parents=True,exist_ok=True)
            self.provider.fetch_to_path(GcsFileRef.model_validate(loc),SnapshotFileRef.model_validate({k:identity[k] for k in ('sha256','bytes','path')}),p)
        return p
    def read(self,ref:dict) -> dict:
        loc=self.location(ref['stored_at'])
        identity={k:ref[k] for k in ('sha256','bytes')};identity['path']=loc['path']
        p=self.materialize(identity,loc,metadata=True)
        self.metadata.append({'identity':identity,'location':loc,'local':str(p)})
        return yaml.safe_load(p.read_text())
    def run(self,ref:dict) -> dict:
        key=ref['sha256']
        if key not in self.runs:
            run=self.read(ref)
            if run['status']!='succeeded': raise ValueError('producer run did not succeed')
            spec=self.read(run['spec'])
            attempt=None
            for item in run['attempts']:
                candidate=self.read(item)
                if candidate['attempt_id']==run['successful_attempt_id']:attempt=candidate;break
            if attempt is None or attempt['status']!='succeeded':raise ValueError('successful attempt missing')
            self.runs[key]={'reference':ref,'run':run,'spec':spec,'attempt':attempt}
        return self.runs[key]
    def stage(self,run_ref:dict,stage_id:str) -> dict:
        key=(run_ref['sha256'],stage_id)
        if key in self.stages:return self.stages[key]
        run=self.run(run_ref)
        receipt=next(x for x in run['attempt']['resolved_stages'] if x['stage_id']==stage_id)
        ref={**receipt['resolved_spec'],'stored_at':{**receipt['snapshot'],'path':receipt['resolved_spec']['path']}}
        resolved=self.read(ref)
        entry={'run_ref':run_ref,'stage_id':stage_id,'snapshot':receipt['snapshot'],'resolved_ref':ref,'resolved':resolved,'source':run['spec']['source']}
        self.stages[key]=entry
        for name,artifact in resolved['artifacts'].items():
            if artifact['kind']!='file':continue
            identity=artifact['file'];loc={**receipt['snapshot'],'path':identity['path']}
            rec={'run_id':run['spec']['run_id'],'stage_id':stage_id,'name':name,'identity':identity,'location':self.location(loc),'local':None}
            # The catalog producer may point at observed data: retain its output only.
            safe=not any(t in identity['path'].lower() for t in ('coefficient_targets','scoring_truth','response_target_bundle','replogle','gwps'))
            if safe and identity['bytes']<=400_000_000:
                rec['local']=str(self.materialize(identity,loc))
            self.records.append(rec)
        if stage_id=='build_k562_gene_catalog':return entry
        for name,value in resolved['spec'].get('inputs',{}).items():
            if name in ('coefficient_targets','split_identity','response_targets','training_cells','treated_cells'):continue
            kind=value['kind']
            if kind=='stored':
                pointer=self.read(value['pointer'])
                self.stage(pointer['run'],pointer['artifact']['stage_id'])
            elif kind=='future':
                self.stage(run_ref,value['producer_stage_id'])
        return entry
    def save(self):
        (self.out/'artifact_manifest.json').write_text(json.dumps(self.records,indent=2))
        (self.out/'metadata_manifest.json').write_text(json.dumps(self.metadata,indent=2))
        (self.out/'resolved_stages.json').write_text(json.dumps(list(self.stages.values()),indent=2,default=str))
        (self.out/'resolved_runs.json').write_text(json.dumps(list(self.runs.values()),indent=2,default=str))

def main(out:Path):
    recovery=Recovery(out)
    try:
        for label,(path,stage_ids) in ROOTS.items():
            ref=yaml.safe_load((ROOT/path).read_text())
            for stage_id in stage_ids:
                recovery.stage(ref,stage_id)
                recovery.save()
            print('PRIOR_ROOT_RECOVERED',label,ref['sha256'],flush=True)
        # Discover using the namespace from the corrected producer, not the old import namespace.
        prefix='viper/pvd232/rico_rebuild/';count=0;matches=[]
        tokens=('apid','uniprot','hgnc','joung','gene_family','corum','ppi_spectral','grn_ppr','multiplex')
        with gzip.open(out/'authoritative_cloud_index.jsonl.gz','wt') as f:
            for blob in recovery.client.list_blobs(BUCKET,prefix=prefix,page_size=1000):
                row={'name':blob.name,'bytes':blob.size,'generation':str(blob.generation),'updated':str(blob.updated)}
                f.write(json.dumps(row)+'\n');count+=1
                if any(t in blob.name.lower() for t in tokens):matches.append(row)
        (out/'authoritative_matching_objects.json').write_text(json.dumps(matches,indent=2))
        source=recovery.run(yaml.safe_load((ROOT/ROOTS['corrected_interactions'][0]).read_text()))['spec']['source']
        with (out/'pinned_prior_implementation.tar.gz').open('wb') as f:
            subprocess.run(['git','-C',str(ROOT),'archive','--format=tar.gz',source['commit'],'src'],stdout=f,check=True)
        apid=[]
        for r in recovery.records:
            if r['stage_id']=='build_ppi_union' and r['name']=='metadata' and r['run_id']=='01M38N4WY7C9VRB6AQ1A1TVB1J':
                apid=[x for x in json.loads(Path(r['local']).read_text())['sources'] if x['source_id']=='apid']
        if len(apid)!=1 or apid[0]['accepted_edges']<=0:raise ValueError('corrected APID artifact was not recovered')
        summary={'corrected_apid':apid[0],'cloud_prefix':prefix,'cloud_objects_scanned':count,'cloud_listing_complete':True,'runs_verified':len(recovery.runs),'stages_verified':len(recovery.stages),'artifacts_referenced':len(recovery.records),'artifacts_materialized':sum(r['local'] is not None for r in recovery.records),'all_materialized_hashes_verified':True,'treated_arrays_loaded':0,'disk_free_bytes':shutil.disk_usage(out).free,'pinned_implementation_commit':source['commit']}
        (out/'summary.json').write_text(json.dumps(summary,indent=2));print('PRIOR_RECOVERY_COMPLETE',json.dumps(summary),flush=True)
    finally:recovery.save()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.output)
