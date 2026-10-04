"""Self-contained replay of the pinned selected student; no fitting."""
from __future__ import annotations
import argparse,os,platform
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_modern_family_screen as s
c=s.c
ROOT=c.gap.ROOT/'36307344349-1'

def guard():
 if os.environ.get('GITHUB_ACTIONS')!='true' or platform.node()!='mantra-rico-l4' or not torch.cuda.is_available():raise RuntimeError('Requires Actions on authorized mantra-rico-l4 CUDA runner')

def data():
 z=c.load(ROOT/'descriptor.npz');f=c.load(ROOT/'family.npz');a=c.load(ROOT/'response_targets.npz');t=lambda x:torch.as_tensor(x,device='cuda')
 features={k:t(np.concatenate([z['family_'+k],z['interaction_'+k]],1)) for k in c.a.SPLITS}
 return {'device':torch.device('cuda'),'legacy':features,'student_features':features,
  'similarity':{k:t(f['family_'+k]) for k in c.a.SPLITS},'perts':{k:z['perts_'+k] for k in c.a.SPLITS},
  'keys':F.normalize(t(c.load(ROOT/'teacher10/keys.npz')['keys']),dim=1),'memory':t(a['rebuilt_fit']),
  'targets':{k:t(a['rebuilt_'+k]) for k in ('fit','tune')},'teacher_tune':None,
  'decoder':c.load(ROOT/'models/decoder.npz')['decoder'],'shifts':c.load(ROOT/'models/shifts.npz'),'hashes':{}}

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args();guard();args.out.mkdir(parents=True,exist_ok=True)
 cfg=c.panel.read_json('configs/frozen_direct_mil_modern_family_candidate_2026-09-27.json')
 for v in cfg['inputs'].values():assert c.base.sha(ROOT/v['path'].split('/36307344349/')[1])==v['sha256']
 d=data();records=[]
 for seed in (123460,123461,123462):
  arm=f'descriptor_student_teacher10_s{seed}';folder=ROOT/'upstream'/arm;v=cfg['per_seed'][str(seed)]
  assert c.base.sha(folder/'model.pt')==v['checkpoint_sha256'];model=c.a.learning.initialize({'seed':seed},d)
  model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval();pred,diag=c.pop.predict(model,d);errors={}
  for split in c.a.SPLITS:
   saved=c.load(folder/(split+'.npz'))
   for k,value in saved.items():
    np.testing.assert_array_equal(pred[split][k],value)
    if value.dtype.kind in 'fc':errors[split+'/'+k]=float(abs(pred[split][k]-value).max())
  records.append({'seed':seed,'max_absolute_error':max(errors.values()),'errors':errors,'retrieval':diag,'collapse':c.a.frozen.collapse_statistics(model,d),'checkpoint_sha256':v['checkpoint_sha256']})
 # Exact frozen predictions have already been evaluated. This process only
 # verifies them; HOLD truth for every new arm remains unopened.
 c.write(args.out/'runner_verification.json',{'verified':True,'baseline_max_absolute_error':max(r['max_absolute_error'] for r in records),'seeds':records,'no_fitting_or_response_truth_used':True,'host':platform.node(),'torch':torch.__version__,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})
 print('BASELINE_REPLAY_EXACT',[(r['seed'],r['max_absolute_error']) for r in records],flush=True)
if __name__=='__main__':main()
