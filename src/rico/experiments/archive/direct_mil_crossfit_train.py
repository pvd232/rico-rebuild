"""Fold-excluded modern descriptor, teacher and student for OOF calibration."""
from __future__ import annotations
import argparse,os,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_crossfit_inputs as i
b,c,m,R,WORK=i.b,i.c,i.m,i.R,i.WORK

def source_inputs(out):
 x=c.load(m.sources.ROOT/'source_arrays.npz');p=c.load(out/'primitive_features.npz')
 structured=[p['go'],p['ppi'],x['interaction_raw'],np.concatenate([p['go'],p['ppi'],p['sequence_composite'][:,:768]],1)]
 raw=m.sources.ROOT/'alphagenome_raw.npz';assert c.base.sha(raw)==m.sources.AG_SHA
 with np.load(raw,allow_pickle=True) as z:names=z['genes'].astype(str);group=z['feature_groups'].astype(str);values=z['values'].astype(np.float32);coverage=z['coverage_mask'].astype(bool)
 lookup={g:j for j,g in enumerate(names)};ix=np.array([lookup[g] for g in x['names']]);values=values[ix];values[~coverage[ix]]=0
 alpha=[values[:,group==g] for g in m.GROUPS];del values
 return [torch.as_tensor(m.l2(v),device='cuda') for v in structured],[torch.as_tensor(m.l2(v),device='cuda') for v in alpha]

def descriptor(args):
 b.guard();out=WORK/f'fold{args.fold}';r=c.load(out/'response.npz');train=r['train_rows'];x=c.load(m.sources.ROOT/'source_arrays.npz');e=c.load(m.sources.ROOT/'esmc_embeddings.npz');np.testing.assert_array_equal(x['names'],e['names'])
 if (out/'descriptor_build.json').exists():
  assert c.base.sha(out/'descriptor.npz')==c.panel.read_json(out/'descriptor_build.json')['descriptor_sha256'];return
 tr=out/'transforms';tr.mkdir(exist_ok=True)
 go_mask=np.linalg.norm(x['go_raw'],axis=1)>0;ppi_mask=x['interaction_raw_mask'];esm_mask=e['mask']
 go=m.pca_fit(x['go_raw'],256,tr/'go256.npz',idx=train[go_mask[train]],zero_missing=~go_mask)
 ppi=m.pca_fit(x['interaction_raw'],256,tr/'ppi256.npz',idx=train[ppi_mask[train]],scale=False,zero_missing=~ppi_mask)
 esm=m.pca_fit(e['E'],256,tr/'esm256.npz',idx=train[esm_mask[train]],scale=False,zero_missing=~esm_mask)
 inter=m.l2(x['interaction_raw']);inter256=m.pca_fit(inter,256,tr/'interaction256.npz',idx=train);inter32=m.pca_fit(inter,32,tr/'interaction32.npz',idx=train)
 seq=np.concatenate([m.l2(go),m.l2(ppi),m.l2(esm),esm_mask[:,None].astype(np.float32)],1)
 c.save(out/'primitive_features.npz',go=go,ppi=ppi,sequence_composite=seq,interaction256=inter256,interaction32=inter32)
 st,al=source_inputs(out);c.base.seed_all(51);model=m.SharedEncoder([v.shape[1] for v in st],[v.shape[1] for v in al]).to('cuda');opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.0001)
 truth=c.load(R/'labels/fit.npz')['gene_delta'];response=F.normalize(torch.as_tensor(truth[train],device='cuda'),dim=1);sim=response@response.T;sim.fill_diagonal_(-1e9);vals,ids=sim.topk(96,1);target=torch.zeros_like(sim).scatter_(1,ids,torch.softmax(vals/.2,1));eye=torch.eye(len(train),dtype=torch.bool,device='cuda')
 idx=torch.as_tensor(train,device='cuda');fitst=[v[idx] for v in st];fital=[v[idx] for v in al];history=[];start=time.time()
 for epoch in range(1,181):
  model.train();opt.zero_grad(set_to_none=True);fit=model(fitst,fital);logits=(fit@fit.T/.1).masked_fill(eye,-1e9);ce=-(target*torch.log_softmax(logits,1)).sum(1).mean();cov=fit.T@fit/len(train);decor=((cov-torch.diag(torch.diag(cov)))**2).mean();loss=ce+.01*decor;assert torch.isfinite(loss);loss.backward();opt.step()
  if epoch==1 or epoch%30==0:
   row={'epoch':epoch,'FIT_neighbor_cross_entropy':float(ce.detach()),'FIT_covariance_penalty':float(decor.detach()),'seconds':time.time()-start};history.append(row);print('CROSSFIT_SHARED',args.fold,row,flush=True)
 model.eval()
 with torch.no_grad():embedding=model(st,al).cpu().numpy()
 torch.save({'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'structured_dims':[v.shape[1] for v in st],'alpha_dims':[v.shape[1] for v in al],'epoch':180,'seed':51,'train_rows':train},out/'shared_encoder.pt');c.save(out/'shared_embedding.npz',E=embedding)
 del model,opt,st,al,fitst,fital;torch.cuda.empty_cache()
 ag=m.pca_fit(embedding,96,tr/'shared96.npz',idx=train,exact=True);ag=np.concatenate([ag,np.ones((len(ag),1),np.float32)],1)
 rna_mask=np.linalg.norm(x['rna_raw'],axis=1)>0;rna=m.pca_fit(x['rna_raw'],128,tr/'rna128.npz',idx=train[rna_mask[train]],zero_missing=~rna_mask,exact=True)
 def complete(target,observed,name,alpha):
  rows=train[observed[train]];z,mean,std=m.standard(embedding,rows);xx=torch.as_tensor(z[rows],device='cuda',dtype=torch.float64);yy=torch.as_tensor(target[rows],device='cuda',dtype=torch.float64)
  beta=torch.linalg.solve(xx.T@xx+alpha*torch.eye(xx.shape[1],device='cuda',dtype=torch.float64),xx.T@yy).float().cpu().numpy();result=target.copy();result[~observed]=(z@beta)[~observed]
  c.save(tr/name,mean=mean,std=std,beta=beta,fit_rows=rows,alpha=np.asarray(alpha));return result
 rna=complete(rna,rna_mask,'rna_completion.npz',.001);graph=x['grn_src']
 if not x['grn_src_mask'].all():graph=complete(graph,x['grn_src_mask'],'graph_completion.npz',1.)
 blocks=[ag,seq,m.l2(rna),m.l2(graph),inter256];features=np.concatenate(blocks,1);z,mean,std=m.standard(features,train);aug=np.concatenate([z,np.ones((len(z),1),np.float32)],1);diag=np.concatenate([np.full(block.shape[1],pen,np.float32) for block,pen in zip(blocks,[.5,.75,.5,.75,.25])]+[np.zeros(1,np.float32)])
 xf=torch.as_tensor(aug[train],device='cuda');yf=torch.as_tensor(r['coeff_fit'][train],device='cuda');beta=torch.linalg.solve(xf.T@xf+torch.diag(torch.as_tensor(diag*20000.,device='cuda')),xf.T@yf).cpu().numpy()
 coeff=(aug@beta).astype(np.float32);fam=m.pca_fit(coeff,144,tr/'family144.npz',idx=train,exact=True);fam,fm,fs=m.standard(fam,train);inter,im,iss=m.standard(inter32,train)
 c.save(tr/'grouped_ridge.npz',mean=mean,std=std,beta=beta,penalty=diag,family_mean=fm,family_std=fs,interaction_mean=im,interaction_std=iss,fit_rows=train)
 c.save(out/'descriptor.npz',features=np.concatenate([fam,inter],1),names=x['names'],train_rows=train,predicted_coefficients=coeff)
 c.save(out/'family_source_blocks.npz',features=features)
 for path in tr.glob('*.npz'):
  z=c.load(path);assert np.isin(z['fit_rows'],train).all(),path
 c.write(out/'descriptor_build.json',{'descriptor_sha256':c.base.sha(out/'descriptor.npz'),'shared_checkpoint_sha256':c.base.sha(out/'shared_encoder.pt'),'source_arrays_sha256':c.base.sha(m.sources.ROOT/'source_arrays.npz'),
  'train_rows':train.tolist(),'held_response_fitting_rows':0,'TUNE_response_fitting_rows':0,'history':history,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})
 print('CROSSFIT_DESCRIPTOR_BUILT',args.fold,flush=True)

def teacher(args):
 b.guard();out=WORK/f'fold{args.fold}';r=c.load(out/'response.npz');train=r['train_rows'];f=c.load(out/'family.npz')['values'][train];bags=c.load(out/'bags.npz');np.testing.assert_array_equal(train,bags['train_rows'])
 if (out/'teacher_build.json').exists():
  meta=c.panel.read_json(out/'teacher_build.json');assert c.base.sha(out/'teacher.pt')==meta['checkpoint_sha256'];assert c.base.sha(out/'keys.npz')==meta['keys_sha256'];return
 t=lambda x:torch.as_tensor(x,device='cuda');c.base.seed_all(123460);model=c.a.PrivilegedTeacher(64,128).to('cuda');opt=torch.optim.AdamW(model.parameters(),lr=c.base.LR,weight_decay=c.base.WD,fused=True)
 identity=t(f);bag=t(bags['bags']);mask=t(bags['masks']);coeff=t(r['coeff_fit'][train]);mean=coeff.mean(0,keepdim=True);std=coeff.std(0,unbiased=False,keepdim=True).clamp_min(1e-6)
 # Match existing teacher's NumPy training-target normalization exactly.
 mean=t(r['coeff_fit'][train].mean(0,keepdims=True));std=t(np.maximum(r['coeff_fit'][train].std(0,keepdims=True),1e-6));z=(coeff-mean)/std;decoder=t(r['decoder']);matched=t(r['matched_train'])
 rng=torch.Generator(device='cuda').manual_seed(123551);n=len(train);history=[]
 def forward():
  keys=[];pred=[]
  for st in range(0,n,256):
   k,p=model(identity[st:st+256],bag[st:st+256],mask[st:st+256]);keys.append(k);pred.append(p)
  return torch.cat(keys),torch.cat(pred)
 for epoch in range(1,11):
  model.eval()
  with torch.no_grad():lagged,_=forward()
  model.train();order=torch.randperm(n,generator=rng,device='cuda');running=np.zeros(4)
  for st in range(0,n,c.base.BATCH):
   ix=order[st:st+c.base.BATCH];key,predz=model(identity[ix],bag[ix],mask[ix]);pred=predz*std+mean;logits=key@lagged.T/.1;logits[torch.arange(len(ix),device='cuda'),ix]=-1e9;retr=torch.softmax(logits,1)@coeff
   terms=[F.mse_loss(predz,z[ix]),F.mse_loss(pred@decoder.T,matched[ix]),F.mse_loss((retr-mean)/std,z[ix]),1-c.base.rowcorr_t(retr,coeff[ix]).mean()];loss=terms[0]+terms[1]+terms[2]+.2*terms[3]
   assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();running+=np.array([float(v.detach()) for v in terms])*len(ix)
  row={'epoch':epoch,'FIT_terms':dict(zip(('coefficient_MSE_standardized','decoded_gene_MSE','retrieval_MSE_standardized','retrieval_corr_loss'),(running/n).tolist()))};history.append(row);print('CROSSFIT_TEACHER',args.fold,row,flush=True)
 model.eval()
 with torch.no_grad():keys,_=forward()
 torch.save({'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'epoch':10,'train_rows':train},out/'teacher.pt');c.save(out/'keys.npz',keys=keys.cpu().numpy(),train_rows=train)
 c.write(out/'teacher_build.json',{'history':history,'epoch':10,'checkpoint_sha256':c.base.sha(out/'teacher.pt'),'keys_sha256':c.base.sha(out/'keys.npz'),'held_cells_fed_to_teacher':0,
  'TUNE_loss':None,'reason':'No privileged TUNE cells used','source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})

def fold_data(fold):
 out=WORK/f'fold{fold}';r=c.load(out/'response.npz');features=c.load(out/'descriptor.npz');fam=c.load(out/'family.npz')['values'];train=r['train_rows'];val=r['validation_rows'];t=lambda x:torch.as_tensor(x,device='cuda')
 assert len(np.intersect1d(train,val))==0 and len(train)+len(val)==1427
 ix={'fit':train,'tune':np.r_[val,np.arange(1427,1784)],'hold':np.arange(1784,2057)};shifts=c.load(R/'models/shifts.npz');shiftsall=np.concatenate([shifts[k] for k in c.a.SPLITS])
 fe={k:t(features['features'][j]) for k,j in ix.items()}
 return {'device':torch.device('cuda'),'legacy':fe,'student_features':fe,'similarity':{k:t(fam[j]) for k,j in ix.items()},'perts':{k:features['names'][j] for k,j in ix.items()},
  'keys':F.normalize(t(c.load(out/'keys.npz')['keys']),dim=1),'memory':t(r['coeff_fit'][train]),'targets':{'fit':t(r['coeff_fit'][train]),'tune':t(np.concatenate([r['coeff_fit'][val],r['coeff_tune']]))},'teacher_tune':None,
  'decoder':r['decoder'],'shifts':{k:shiftsall[j] for k,j in ix.items()},'hashes':{p.name:c.base.sha(p) for p in (out/'response.npz',out/'descriptor.npz',out/'family.npz',out/'keys.npz',out/'bags.npz')}}

def student(args):
 b.guard();out=WORK/f'fold{args.fold}';folder=out/f'student{args.seed}'
 if (folder/'result.json').exists():return
 d=fold_data(args.fold);c.a.learning.base.seed_all(args.seed);model=c.a.learning.initialize({'seed':args.seed},d);opt=torch.optim.AdamW(model.parameters(),lr=c.base.LR,weight_decay=c.base.WD,fused=True);rng=torch.Generator(device='cuda').manual_seed(args.seed+29);history=[]
 for epoch in range(1,17):
  model.train();order=torch.randperm(len(d['memory']),generator=rng,device='cuda')
  for st in range(0,len(order),c.base.BATCH):
   terms=c.a.learning.terms(model,d,'fit',{},order[st:st+c.base.BATCH]);assert torch.isfinite(terms[0]);opt.zero_grad(set_to_none=True);terms[0].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),c.base.GRAD_CLIP,error_if_nonfinite=True);opt.step()
  model.eval()
  with torch.no_grad():row={'epoch':epoch,**{s:c.pop.numeric_terms(c.a.learning.terms(model,d,s,{})) for s in ('fit','tune')}}
  history.append(row)
 model.eval();pred,diag=c.pop.predict(model,d);r=c.load(out/'response.npz');nv=len(r['validation_rows']);folder.mkdir(exist_ok=True)
 for split in c.a.SPLITS:
  if split=='tune':
   for name,sl in [('oof',slice(0,nv)),('tune',slice(nv,None))]:c.save(folder/(name+'.npz'),**{k:v[sl] for k,v in pred[split].items()})
  else:c.save(folder/(split+'.npz'),**pred[split])
 torch.save({'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'epoch':16,'seed':args.seed},folder/'model.pt')
 truthfit=c.load(R/'labels/fit.npz')['gene_delta'];truthtune=c.load(R/'labels/tune.npz')['gene_delta']
 row={'fold':args.fold,'seed':args.seed,'TUNE_PD':float(c.panel.pearson_delta(pred['tune']['gene_delta'][nv:],truthtune)),
  'OOF_PD':float(c.panel.pearson_delta(pred['tune']['gene_delta'][:nv],truthfit[r['validation_rows']])),
  'coefficient_row_correlation':{s:float(c.panel.pearson_rows(pred[s]['coefficients'],d['targets'][s].cpu().numpy()).mean()) for s in ('fit','tune')},
  'teacher_alignment_fit':float(F.cosine_similarity(torch.as_tensor(pred['fit']['student_query'],device='cuda'),d['keys'],dim=1).mean()),'teacher_alignment_tune':None,
  'collapse':c.a.frozen.collapse_statistics(model,d),'retrieval':diag,'history':history,'donor_count':len(d['memory']),
  'checkpoint_sha256':c.base.sha(folder/'model.pt'),'HOLD_prediction_sha256':c.base.sha(folder/'hold.npz'),'input_artifact_hashes':d['hashes'],
  'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'HOLD_truth_opened':False,'FIT_plus_TUNE_refit':False}
 c.write(folder/'result.json',row);print('CROSSFIT_STUDENT',args.fold,args.seed,row['TUNE_PD'],row['OOF_PD'],flush=True)

def verify(args):
 b.guard();out=WORK/f'fold{args.fold}';folder=out/f'student{args.seed}';d=fold_data(args.fold);model=c.a.learning.initialize({'seed':args.seed},d);model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval();pred,_=c.pop.predict(model,d);nv=len(c.load(out/'response.npz')['validation_rows'])
 for split in ('fit','oof','tune','hold'):
  expected=c.load(folder/(split+'.npz'));actual=pred['tune'] if split in ('oof','tune') else pred[split]
  for k,v in expected.items():
   value=actual[k][:nv] if split=='oof' else actual[k][nv:] if split=='tune' else actual[k];np.testing.assert_array_equal(value,v)
 c.write(folder/'verification.json',{'verified':True,'maximum_absolute_error':0.,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']});print('CROSSFIT_STUDENT_VERIFIED',args.fold,args.seed,flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=('descriptor','teacher','student','verify'));p.add_argument('--fold',type=int,choices=(0,1,2),required=True);p.add_argument('--seed',type=int,default=123460);args=p.parse_args();globals()[args.phase](args)
if __name__=='__main__':main()
