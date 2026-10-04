"""FIT-only mechanisms of historical response/control teacher conditioning."""
from __future__ import annotations
import argparse,os
from pathlib import Path
import numpy as np,torch
from rico.experiments.archive import direct_mil_teacher_normalization_probe as n
b,c,R=n.b,n.c,n.R
MODES=('conditioning_route16','conditioning_control20','conditioning_route16_control20','conditioning_response64')

def prepare(args):
 b.guard();args.out.mkdir(parents=True,exist_ok=False);bags=c.load(R/'response64_bags.npz');a=c.load(R/'response_targets.npz');f=c.load(R/'family.npz')['family_fit'];ctrl=c.load(R/'controls/fit.npz')['current_control'];routes=c.load(R/'models/routes16.npz')
 occupancy=c.a.readout.route_apply(a['rebuilt_fit'],routes);response=(a['rebuilt_fit']@bags['response_basis']-bags['response_mean'])/bags['response_std']
 def standardized(v):
  mean=v.mean(0,keepdims=True);std=np.maximum(v.std(0,keepdims=True),1e-6);return ((v-mean)/std).astype(np.float32),mean,std
 route,rm,rs=standardized(occupancy);control,cm,cs=standardized(ctrl)
 values={MODES[0]:[route],MODES[1]:[control],MODES[2]:[route,control],MODES[3]:[response]}
 for mode,extra in values.items():
  folder=args.out/'teachers'/mode;folder.mkdir(parents=True);query=np.concatenate([f,*extra],1).astype(np.float32);np.testing.assert_array_equal(query[:,:64],f)
  os.link(R/'response64_bags.npz',folder/'bags.npz');c.save(folder/'query.npz',query=query,route_mean=rm,route_std=rs,control_mean=cm,control_std=cs)
 c.write(args.out/'protocol.json',{'variants':{k:[v.shape[1] for v in extra] for k,extra in values.items()},'first64':'unchanged current Family64 teacher conditioning',
  'route16':'existing FIT-only signed response-program coactivation routes applied directly to observed FIT coefficients; no privileged TUNE/HOLD queries or keys',
  'control20':'existing frozen FIT control predictions; no refitting of the control system or shift',
  'joint':'predeclared response-route and control-context interaction corresponding to the two historical conditioning mechanisms',
  'response64':'continuous FIT response-conditioning diagnostic; not mislabeled as historical response40',
  'classification':'mechanism probes using current FIT-only inputs; NOT exact archived core83+response40 reconstruction',
  'historical_gap_remaining':'old control-coefficient SVD tail and rotated soft/spectral response40 mapping are not substituted by a fake40-D PCA; remain separate unresolved contract pieces',
  'frozen':'cell response64 bags and normalization, teacher architecture/objective10epochs, student descriptor and objective16epochs, response targets/donors/scorer/readout, all controls',
  'initialization':'Every existing parameter copied unchanged; added conditioning columns start at zero; clean deterministic seed',
  'promotion':'TUNE gain>=.0002, then confirm only TUNE winner on two additional student seeds; otherwise terminate this conditioning screen',
  'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False,
  'input_hashes':{p.name:c.base.sha(p) for p in (R/'family.npz',R/'response_targets.npz',R/'response64_bags.npz',R/'controls/fit.npz',R/'models/routes16.npz')}})

def teachers(args):
 b.guard();z=c.load(R/'response64_bags.npz')
 for mode in MODES:
  folder=args.out/'teachers'/mode;query=c.load(folder/'query.npz')['query'];n.fit_teacher(z['bags'],z['masks'],folder,identity_override=query)

def students(args):
 old=n.MODES;n.MODES=MODES
 try:n.students(args)
 finally:n.MODES=old
 rows=c.panel.read_json(args.out/'tune_records.json');parent=Path(args.confirm) if args.confirm else args.out
 for r in rows:
  r['changed_components']=['teacher.conditioning.'+r['variant']];r['teacher_query_sha256']=c.base.sha(parent/'teachers'/r['variant']/'query.npz')
 c.write(args.out/'tune_records.json',rows)

def evaluate(args):n.evaluate(args)
def verify(args):
 n.verify(args)
 parent=Path(args.confirm) if args.confirm else args.out
 modes=[c.panel.read_json(parent/'tune_freeze.json')['selected']] if args.confirm else MODES
 for mode in modes:
  folder=parent/'teachers'/mode;z=c.load(folder/'bags.npz');query=c.load(folder/'query.npz')['query'];model=n.teacher_model(z['bags'].shape[2],query.shape[1]);model.load_state_dict(torch.load(folder/'teacher.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval();q=torch.as_tensor(query,device='cuda');bag=torch.as_tensor(z['bags'],device='cuda');mask=torch.as_tensor(z['masks'],device='cuda');keys=[]
  with torch.no_grad():
   for start in range(0,len(q),256):keys.append(model(q[start:start+256],bag[start:start+256],mask[start:start+256])[0])
  np.testing.assert_array_equal(torch.cat(keys).cpu().numpy(),c.load(folder/'keys.npz')['keys'])
 c.write(args.out/'teacher_verification.json',{'verified':True,'maximum_absolute_error':0.})

def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=('prepare','teachers','students','evaluate','verify'));p.add_argument('--out',type=Path,required=True);p.add_argument('--confirm');args=p.parse_args();globals()[args.phase](args)
if __name__=='__main__':main()
