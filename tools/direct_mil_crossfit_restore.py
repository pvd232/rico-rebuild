"""Restore exact cross-fitting inputs on the authorized Actions L4."""
from __future__ import annotations
import argparse, hashlib, json, os, platform
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from viper.gcs import GcsProvider
from viper.references import GcsStageResultSnapshotRef
ROOT=Path('/home/machina/rico-controlstate-stopping-experiment/direct_mil_gap')
BUCKET='mantra-mlfg-prod-uscentral1-8e7a'
SOURCES=[('36307344349','e7676f01836e4f1777d86a03ecfff50f723dea34beb5be55a8556ea5f5c8a862','36307344349-1'),
 ('36305325761','d140e59060ccf48b21023bd3315cf7e3d987b0ed9e131de4e2233782319c0018','modern_descriptor_sources')]
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert os.environ.get('GITHUB_ACTIONS')=='true' and platform.node()=='mantra-rico-l4'
 a.out.mkdir(parents=True,exist_ok=True);ROOT.mkdir(parents=True,exist_ok=True);provider=GcsProvider(ROOT,BUCKET);records=[]
 for run,rev,folder in SOURCES:
  snap=GcsStageResultSnapshotRef(kind='gcs',bucket=BUCKET,prefix='viper',owner='pvd232',workspace='rico_rebuild',revision=rev)
  prefix='experiments/direct_mil_press_graph/'+run+'/'
  selected=[]
  for item in provider.list_files(snap):
   assert item.path.startswith(prefix);rel=item.path[len(prefix):]
   if run=='36307344349':
    keep=(rel in ('descriptor.npz','family.npz','response_targets.npz','response64_bags.npz','protocol.json','upstream_records.json','tune_records.json','runner_verification.json','summary.json') or rel.startswith(('labels/','controls/','models/','teacher10/','upstream/descriptor_student_teacher10_')) or (rel.startswith('arms/descriptor_student_teacher10_') and '_none/' in rel))
   else:keep=rel in ('source_arrays.npz','esmc_embeddings.npz','source_receipts.json','alignment.json','esmc_receipt.json','alphagenome_raw.npz','runner_verification.json')
   if keep:selected.append((item,ROOT/folder/rel))
  def one(pair):
   item,target=pair;target.parent.mkdir(parents=True,exist_ok=True)
   if target.exists():assert target.stat().st_size==item.bytes and digest(target)==item.sha256,str(target)
   else:provider.fetch_to_path(provider.file_ref(snap,item.path),item,target)
   assert digest(target)==item.sha256
   return {'local_path':str(target),'source_path':item.path,'sha256':item.sha256,'bytes':item.bytes}
  with ThreadPoolExecutor(max_workers=4) as pool:done=list(pool.map(one,selected))
  records.append({'snapshot':snap.model_dump(mode='json'),'files':done});print('RESTORED',folder,len(done),sum(x['bytes'] for x in done),flush=True)
 # Original raw AlphaGenome is independently pinned; it may not be a member of
 # the source-build snapshot. No numerical regeneration is substituted.
 ag=ROOT/'modern_descriptor_sources/alphagenome_raw.npz';sha='e264975ae3d6ba58f276788a4b85d08019ef3894d16334ad9a7501c42cb297e3'
 if not ag.exists():provider.bucket.blob(f'rico/source-recovery/alphagenome/{sha}/ALPHAGENOME_CIS_LOCAL_CACHE_V408_PERTS_FULL2057.npz').download_to_filename(str(ag),timeout=300)
 assert digest(ag)==sha
 (a.out/'restore.json').write_text(json.dumps({'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'snapshots':records,'AG_sha256':sha},indent=2)+'\n')
 print('RESTORE_COMPLETE',flush=True)
if __name__=='__main__':main()
