"""Seal PPI replay provenance without relabeling a diagnostic as model training."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import yaml
from google.cloud import storage
from viper._cloud import ViperCloudDestination, manifest_revision
from viper.gcs import GcsProvider
from viper.references import GcsFileRef, SnapshotFileRef

ROOT=Path('/home/machina/rico-controlstate-stopping-experiment')
RECOVERY=ROOT/'graph_context_prior_recovery/36095850817'
BUCKET='mantra-mlfg-prod-uscentral1-8e7a'
AUDITS={
 'prior_root_cause_audit/36104466830': {
  'grn_root_cause.json':'4f965ef3b9fc1447fd1740c9ee7658a5d63d2404a204506fd23dd156813cf9d0',
  'ppi_replay.json':'87392ebc843f656ea80193e20afb9f00d990bc5550b501c0f5a2ce9a8f8b170b'},
 'prior_edge_lineage_audit/36104625194': {
  'edge_root_cause.json':'2098e5182ffbc75270358d9c3b3bdd5088a1f18fa47e95aaf5b32798180da69c',
  'edge_change_evidence.json':'f4c464342e37105590e9be172750d2ca85960684afc394b7cae87e9362c2b613'},
 'prior_svd_numerical_parity/36104716268': {
  'numerical_parity.json':'20872fa71f0832414a7505bebd25d37cd5573a55ca4013da05cf980742a32d16'}
}

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()

def save(path,obj):
 Path(path).write_text(json.dumps(obj,indent=2,default=str)+'\n')

def main(out):
 out.mkdir(parents=True,exist_ok=False)
 note=Path('provenance/ppi_reproduction_and_identifier_repair.v1.yaml')
 shutil.copy2(note,out/note.name)
 shutil.copy2(Path(__file__),out/'publication_implementation.py')
 audited=[]
 for folder,files in AUDITS.items():
  for name,digest in files.items():
   p=ROOT/folder/name
   if sha(p)!=digest:raise ValueError('audit evidence changed: '+str(p))
   dest=out/'audit_evidence'/folder/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
   audited.append({'source':str(p),'sha256':digest,'bytes':p.stat().st_size})
 records=json.loads((RECOVERY/'artifact_manifest.json').read_text())
 provider=GcsProvider(out,BUCKET)
 retained=[]
 for r in records:
  if r['run_id']=='01M38N4WY7C9VRB6AQ1A1TVB1J' or r['stage_id'] in ('build_k562_gene_catalog','download_hgnc_complete_set') or r['stage_id'].startswith('download_uniprot_chunk_'):
   ident=SnapshotFileRef.model_validate(r['identity']);ref=GcsFileRef.model_validate(r['location']);provider.verify_file(ref,ident)
   local=r.get('local')
   if local and Path(local).exists() and sha(local)!=ident.sha256:raise ValueError('source content changed')
   retained.append({k:r[k] for k in ('run_id','stage_id','name','identity','location')})
 # Include all native source manifests, including transitive references to large inputs.
 for name in ('resolved_runs.json','resolved_stages.json','artifact_manifest.json'):
  shutil.copy2(RECOVERY/name,out/name)
 resolved={'schema':'rico.ppi-reproduction.resolved.v1','record_sha256':sha(note),
  'github_run_id':os.environ.get('GITHUB_RUN_ID'),'github_commit':os.environ.get('GITHUB_SHA'),
  'audit_evidence':audited,'verified_native_artifact_references':retained,
  'source_manifest_sha256':sha(RECOVERY/'artifact_manifest.json'),
  'status':'verified_reproduction_and_mapping_diagnosis_pinned',
  'new_global_identifier_graph_created':False,'accepted_model_modified':False,
  'native_viper_stage_execution':False,'hold_truth_read':False}
 (out/'ppi_reproduction.resolved.yaml').write_text(yaml.safe_dump(resolved,sort_keys=False))
 # Read only native source/build metadata for the separately named K562 GRN.
 client=storage.Client();bucket=client.bucket(BUCKET);inventory=[]
 with gzip.open(RECOVERY/'authoritative_cloud_index.jsonl.gz','rt') as f:
  for line in f:
   r=json.loads(line);name=r['name']
   allowed=any('/experiments/'+s+'/' in name for s in ('k562_fusion_donor_faithful_mixed_grn','prior_source_collectri','prior_source_dorothea'))
   if allowed and name.endswith(('resolved.yaml','summary.json')) and int(r.get('bytes',0))<50000:
    inventory.append(r)
 summaries=[];meta=out/'grn_source_metadata';meta.mkdir()
 for r in inventory:
  gen=int(r['generation']);raw=bucket.blob(r['name'],generation=gen).download_as_bytes(if_generation_match=gen)
  if len(raw)!=int(r['bytes']):raise ValueError('metadata size changed')
  digest=hashlib.sha256(raw).hexdigest();dest=meta/(digest+Path(r['name']).suffix);dest.write_bytes(raw)
  obj=yaml.safe_load(raw);spec=obj.get('spec',{}) if isinstance(obj,dict) else {}
  summaries.append({'cloud_object':r['name'],'generation':gen,'sha256':digest,'bytes':len(raw),'saved':str(dest.relative_to(out)),
   'kind':obj.get('kind'),'status':obj.get('status'),'config':spec.get('config'),
   'input_names':list(spec.get('inputs',{})),
   'http_sources':{k:v for k,v in spec.get('inputs',{}).items() if isinstance(v,dict) and v.get('kind')=='http'},
   'edge_counts':{k:v for k,v in obj.items() if k.endswith('_edge_count')}})
 save(out/'grn_source_inventory.json',summaries)
 print('GRN_SOURCE_SEMANTICS',json.dumps(summaries),flush=True)
 # Publish immutable YAML, original native source references and byte-checked evidence.
 prefix='provenance/ppi_reproduction_and_identifier_repair/v1/'
 files=[];sources={}
 for p in sorted(out.rglob('*')):
  if not p.is_file():continue
  identity=SnapshotFileRef(path=prefix+p.relative_to(out).as_posix(),sha256=sha(p),bytes=p.stat().st_size)
  files.append(identity);sources[identity.path]=p
 manifest={'schema':'rico.provenance.snapshot.v1','native_viper_stage_execution':False,'files':[f.model_dump(mode='json') for f in files]}
 raw=(json.dumps(manifest,sort_keys=True,separators=(',',':'))+'\n').encode()
 identity=SnapshotFileRef(path=prefix+'publication_manifest.json',sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw));files.append(identity);sources[identity.path]=raw
 snapshot=provider.publish_revision(destination=ViperCloudDestination(owner='pvd232',workspace='rico_rebuild'),revision=manifest_revision(tuple(files)),sources=sources,files=tuple(files))
 for identity in files:provider.verify_file(provider.file_ref(snapshot,identity.path),identity)
 if provider.fetch(provider.file_ref(snapshot,prefix+'publication_manifest.json'))!=raw:raise ValueError('manifest replay failed')
 receipt={'snapshot':snapshot.model_dump(mode='json'),'file_count':len(files),'all_files_verified':True,
  'yaml_sha256':sha(out/note.name),'resolved_yaml_sha256':sha(out/'ppi_reproduction.resolved.yaml'),
  'grn_metadata_records':len(summaries),'native_viper_stage_execution':False,'accepted_model_modified':False}
 save(out/'cloud_snapshot.ref.json',receipt)
 print('PPI_PROVENANCE_PINNED',json.dumps(receipt),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);main(p.parse_args().output)
