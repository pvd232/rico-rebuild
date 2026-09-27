import torch, json, hashlib
torch.set_num_threads(4)
p='/home/machina/rico-controlstate-stopping-experiment/retrieval_residual/36358868545-1/inference_context.pt'
c=torch.load(p,map_location='cpu',weights_only=True)
norm=lambda x:torch.nn.functional.normalize(x.double(),dim=1)
K=norm(c['keys']); K=K-K.mean(0,keepdim=True)
U,S,_=torch.linalg.svd(K,full_matrices=False)
rank=int((S>S[0]*1e-8).sum()); U=U[:,:rank]
Fd=norm(c['features']['fit'][:,:64])
out={'parent_run':'36358868545','context_sha256':hashlib.sha256(open(p,'rb').read()).hexdigest(),'donors':len(K),'key_rank_after_centering':rank,'svd_relative_cutoff':1e-8,'method':'Center each donor-score row; project Family64 cosine scores onto the centered teacher-key column space. Report squared residual Frobenius norm divided by squared centered Family64 score norm. No responses or scoring truth used.','splits':{}}
for split in ['fit','tune','hold']:
 Fq=norm(c['features'][split][:,:64]); L=Fq@Fd.T; L=L-L.mean(1,keepdim=True)
 R=L-(L@U)@U.T
 ratio=R.square().sum(1)/L.square().sum(1).clamp_min(1e-15)
 out['splits'][split]={'family_logit_variance_outside_key_span':float(R.square().sum()/L.square().sum()),'median_row_outside_fraction':float(ratio.median())}
out['limitations']='Projection allows unrestricted query vectors, so this is a lower bound on score approximation error with fixed keys, not a bound on response prediction or PearsonDelta. FIT includes its diagonal; HOLD and TUNE donors are all FIT.'
print(json.dumps(out,indent=2))
