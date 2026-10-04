"""Isolate FIT cell-bag normalization without changing controls or cell content."""
from __future__ import annotations
import argparse,os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_crossfit_baseline as b
from rico.experiments.archive import direct_mil_modern_family_screen as s
c=b.c;R=b.ROOT
MODES=('sampled_valid_cells','historical_padding_inclusive')

def teacher_model(cell_dim,identity_dim=64):
 c.base.seed_all(123460);model=c.a.PrivilegedTeacher(64,128).to('cuda')
 for module,width in ((model.response_encoder,cell_dim),(model.identity_query,identity_dim)):
  if width==64:continue
  old=module[0]
  with torch.random.fork_rng(devices=[]):replacement=torch.nn.Linear(width,old.out_features)
  replacement=replacement.to('cuda')
  with torch.no_grad():
   replacement.weight.zero_();replacement.weight[:,:64].copy_(old.weight);replacement.bias.copy_(old.bias)
  module[0]=replacement
 return model

def fit_teacher(bags,masks,out,identity_override=None):
 out.mkdir(parents=True,exist_ok=True);a=c.load(R/'response_targets.npz');fam=c.load(R/'family.npz')['family_fit'] if identity_override is None else identity_override;t=lambda x:torch.as_tensor(x,device='cuda')
 model=teacher_model(bags.shape[2],fam.shape[1]);opt=torch.optim.AdamW(model.parameters(),lr=c.base.LR,weight_decay=c.base.WD,fused=True)
 identity=t(fam);bag=t(bags);mask=t(masks);coeff=t(a['rebuilt_fit']);mean=t(a['rebuilt_fit'].mean(0,keepdims=True));std=t(np.maximum(a['rebuilt_fit'].std(0,keepdims=True),1e-6));z=(coeff-mean)/std;decoder=t(a['decoder_rebuilt']);matched=t(a['matched_restored_fit']);n=len(coeff);rng=torch.Generator(device='cuda').manual_seed(123551);history=[]
 def forward():
  kk=[];pp=[]
  for st in range(0,n,256):
   k,p=model(identity[st:st+256],bag[st:st+256],mask[st:st+256]);kk.append(k);pp.append(p)
  return torch.cat(kk),torch.cat(pp)
 for epoch in range(1,11):
  model.eval()
  with torch.no_grad():lagged,_=forward()
  model.train();order=torch.randperm(n,generator=rng,device='cuda');running=np.zeros(4)
  for st in range(0,n,c.base.BATCH):
   ix=order[st:st+c.base.BATCH];key,pz=model(identity[ix],bag[ix],mask[ix]);pred=pz*std+mean;logits=key@lagged.T/.1;logits[torch.arange(len(ix),device='cuda'),ix]=-1e9;retr=torch.softmax(logits,1)@coeff
   terms=[F.mse_loss(pz,z[ix]),F.mse_loss(pred@decoder.T,matched[ix]),F.mse_loss((retr-mean)/std,z[ix]),1-c.base.rowcorr_t(retr,coeff[ix]).mean()];loss=terms[0]+terms[1]+terms[2]+.2*terms[3]
   assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),c.base.GRAD_CLIP,error_if_nonfinite=True);opt.step();running+=np.array([float(v.detach()) for v in terms])*len(ix)
  row={'epoch':epoch,'FIT_terms':dict(zip(('coefficient_MSE_standardized','decoded_gene_MSE','retrieval_MSE_standardized','retrieval_corr_loss'),(running/n).tolist()))};history.append(row);print('NORMALIZATION_TEACHER',out.name,row,flush=True)
 model.eval()
 with torch.no_grad():keys,_=forward()
 state={k:v.cpu() for k,v in model.state_dict().items()};torch.save({'state_dict':state,'epoch':10},out/'teacher.pt');c.save(out/'keys.npz',keys=keys.cpu().numpy())
 c.write(out/'training.json',{'history':history,'teacher_epoch':10,'TUNE_terms':None,'reason':'No privileged TUNE teacher cells','checkpoint_sha256':c.base.sha(out/'teacher.pt'),'keys_sha256':c.base.sha(out/'keys.npz')})
 return state,keys.cpu().numpy()

def prepare(args):
 b.guard();args.out.mkdir(parents=True,exist_ok=False);z=c.load(R/'response64_bags.npz');state,keys=fit_teacher(z['bags'],z['masks'],args.out/'teachers/replay')
 original=torch.load(R/'teacher10/teacher.pt',map_location='cpu',weights_only=False)['state_dict'];error=max(float(abs(state[k]-v).max()) for k,v in original.items());keyerror=float(abs(keys-c.load(R/'teacher10/keys.npz')['keys']).max());c.write(args.out/'teacher_replay.json',{'parameter_max_error':error,'key_max_error':keyerror});assert error==keyerror==0.,(error,keyerror)
 raw=z['bags']*z['response_std']+z['response_mean'];raw[~z['masks']]=0.;reports={}
 for mode in MODES:
  flat=raw[z['masks']] if mode=='sampled_valid_cells' else raw.reshape(-1,64);mean=flat.mean(0,keepdims=True);std=np.maximum(flat.std(0,keepdims=True),1e-6);bag=((raw-mean)/std).astype(np.float32)
  if mode=='sampled_valid_cells':bag[~z['masks']]=0.
  folder=args.out/'teachers'/mode;c.save(folder/'bags.npz',bags=bag,masks=z['masks'],mean=mean,std=std,cell_ids=z['cell_ids']);fit_teacher(bag,z['masks'],folder)
  reports[mode]={'bag_sha256':c.base.sha(folder/'bags.npz'),'masked_padding_count':int((~z['masks']).sum()),'cell_rows_used_for_moments':len(flat)}
 c.write(args.out/'protocol.json',{'modes':MODES,'changed':'teacher cell-feature normalization only','same_cell_information':'64-D current projection; affine denormalization/restandardization, no inverse projection to210',
  'frozen':'response basis, family conditioning, modern student descriptor, donor coefficients, loss, teacher10/student16, controls/ctrl19 and shift; no Step03',
  'normalization':reports,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'FIT_plus_TUNE_refit':False,'HOLD_truth_before_freeze':False})

def students(args):
 b.guard();data=b.data();cfg=c.panel.read_json('configs/frozen_direct_mil_modern_family_candidate_2026-09-27.json');data['hashes']={k:v['sha256'] for k,v in cfg['inputs'].items()};truth={k:c.load(R/'labels'/(k+'.npz'))['gene_delta'] for k in ('fit','tune')};rows=[]
 if args.confirm:
  previous=Path(args.confirm);freeze=c.panel.read_json(previous/'tune_freeze.json');assert freeze['promotion_gate_passed'];modes=[freeze['selected']];seeds=(123461,123462)
 else:previous=args.out;modes=MODES;seeds=(123460,)
 for mode in modes:
  keypath=previous/'teachers'/mode/'keys.npz';d={**data,'keys':F.normalize(torch.as_tensor(c.load(keypath)['keys'],device='cuda'),dim=1),'hashes':{**data['hashes'],'probe_teacher_keys':c.base.sha(keypath),'probe_bags':c.base.sha(keypath.parent/'bags.npz')}};s.SPECS[mode]={}
  for seed in seeds:
   model,history=s.train(d,mode,seed);r=s.record(args,model,d,mode,seed,truth,history);r.update(teacher_checkpoint_sha256=c.base.sha(keypath.parent/'teacher.pt'),teacher_keys_sha256=c.base.sha(keypath),changed_components=['teacher.cell_normalization.'+mode]);rows.append(r)
 c.write(args.out/'tune_records.json',rows);means={mode:float(np.mean([r['tune_PD'] for r in rows if r['variant']==mode])) for mode in modes}
 cfg=c.panel.read_json('configs/frozen_direct_mil_modern_family_candidate_2026-09-27.json');ref={seed:c.panel.read_json(R/'upstream'/f'descriptor_student_teacher10_s{seed}'/'tune_result.json')['tune_PD'] for seed in (123460,123461,123462)}
 if args.confirm:
  old=c.panel.read_json(previous/'tune_records.json');mode=modes[0];mean=float(np.mean([r['tune_PD'] for r in old+rows if r['variant']==mode]));baseline=float(np.mean(list(ref.values())));selected=mode if mean>baseline else 'reference';gate=selected!='reference';means={mode:mean,'reference':baseline}
 else:
  selected=max(means,key=means.get);gate=means[selected]-ref[123460]>=.0002;means['reference']=ref[123460];selected=selected if gate else 'reference'
 c.write(args.out/'tune_freeze.json',{'selected':selected,'mean_TUNE':means,'promotion_gate_passed':gate,'HOLD_truth_opened_for_new_arms':False,'prediction_hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows}});print('NORMALIZATION_TUNE_FREEZE',selected,means,flush=True)

def evaluate(args):
 b.guard();freeze=c.panel.read_json(args.out/'tune_freeze.json');rows=c.panel.read_json(args.out/'tune_records.json');truth=c.load(R/'labels/hold.npz')
 for r in rows:
  p=args.out/'arms'/r['arm']/'hold.npz';assert c.base.sha(p)==freeze['prediction_hashes'][r['arm']];z=c.load(p);np.testing.assert_array_equal(z['perts'],truth['perts']);r.update(step02_hold_PD=float(c.panel.pearson_delta(z['gene_delta'],truth['gene_delta'])),step03_hold_PD=float(c.panel.pearson_delta(z['gene_delta'],truth['gene_delta'])),query_only_hold_PD=float(c.panel.pearson_delta(z['gene_delta_q_only'],truth['gene_delta'])),original_truth_hold_PD=float(c.panel.pearson_delta(z['gene_delta'],truth['current_gene_delta'])));print('NORMALIZATION_HOLD',r['arm'],r['tune_PD'],r['step03_hold_PD'],flush=True)
 c.write(args.out/'results.json',rows)

def verify(args):
 b.guard();data=b.data();previous=Path(args.confirm) if args.confirm else args.out
 for r in c.panel.read_json(args.out/'results.json'):
  d={**data,'keys':F.normalize(torch.as_tensor(c.load(previous/'teachers'/r['variant']/'keys.npz')['keys'],device='cuda'),dim=1)};model=c.a.learning.initialize({'seed':r['seed']},d);folder=args.out/'arms'/r['arm'];model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval();pred,_=c.pop.predict(model,d)
  for split in c.a.SPLITS:
   for k,v in c.load(folder/(split+'.npz')).items():np.testing.assert_array_equal(v,pred[split][k])
 c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})

def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=('prepare','students','evaluate','verify'));p.add_argument('--out',type=Path,required=True);p.add_argument('--confirm');args=p.parse_args();globals()[args.phase](args)
if __name__=='__main__':main()
