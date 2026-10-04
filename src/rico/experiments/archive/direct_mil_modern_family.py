"""FIT-only historical five-source family recipe rebuilt from modern inputs."""
from __future__ import annotations
import argparse,os,shutil,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_teacher_closure as c
from rico.experiments.archive import direct_mil_modern_sources as sources

N_FIT=1427
PARENT=c.gap.ROOT/'36303982311-1'
GROUPS=('alphagenome.ATAC','alphagenome.CHIP_HISTONE','alphagenome.CHIP_TF','alphagenome.CAGE','alphagenome.RNA_SEQ')

def l2(x):return np.asarray(x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8),np.float32)
def standard(x,idx=None):
    fit=x[:N_FIT] if idx is None else x[idx];m=fit.mean(0,keepdims=True);s=np.maximum(fit.std(0,keepdims=True),1e-6)
    return ((x-m)/s).astype(np.float32),m,s


def pca_fit(x,rank,path,idx=None,scale=True,exact=False,zero_missing=None):
    idx=np.arange(N_FIT) if idx is None else np.asarray(idx)
    m=x[idx].mean(0,keepdims=True);s=np.maximum(x[idx].std(0,keepdims=True),1e-6) if scale else np.ones_like(m)
    z=((x-m)/s).astype(np.float32);center=z[idx].mean(0,keepdims=True)
    if exact:
        _,singular,vh=np.linalg.svd((z[idx]-center).astype(np.float64),full_matrices=False);basis=vh[:rank].T.astype(np.float32)
    else:
        c.base.seed_all(0);t=torch.as_tensor(z[idx]-center,device='cuda');_,singular,v=torch.pca_lowrank(t,q=min(rank,min(t.shape)),center=False,niter=2)
        basis=v.cpu().numpy().astype(np.float32);singular=singular.cpu().numpy()
        pivot=abs(basis).argmax(0);sign=np.sign(basis[pivot,np.arange(basis.shape[1])]);sign[sign==0]=1;basis*=sign
    result=((z-center)@basis).astype(np.float32)
    if zero_missing is not None:result[zero_missing]=0.
    c.save(path,mean=m,std=s,center=center,basis=basis,fit_rows=idx,singular_values=np.asarray(singular))
    return result


def apply_pca(x,path):
    p=c.load(path);return ((((x-p['mean'])/p['std'])-p['center'])@p['basis']).astype(np.float32)


def prepare(args):
    c.a.readout.guard();args.out.mkdir(parents=True,exist_ok=False)
    assert c.panel.read_json(sources.ROOT/'runner_verification.json')['verified']
    assert c.panel.read_json(sources.ROOT/'cloud_results.ref.json')['all_cloud_files_verified']
    m=c.panel.read_json(PARENT/'input_manifest.json');expected={**m['protocol']['inputs'],**m['files_sha256']}
    for name in ('family.npz','response_targets.npz','response64_bags.npz'):
        assert c.base.sha(PARENT/name)==expected[name];os.link(PARENT/name,args.out/name)
    shutil.copytree(PARENT/'labels',args.out/'labels',copy_function=os.link)
    (args.out/'transforms').mkdir();(args.out/'sources').mkdir()
    for name in ('source_arrays.npz','esmc_embeddings.npz','source_receipts.json','alignment.json','esmc_receipt.json'):
        os.link(sources.ROOT/name,args.out/'sources'/name)
    src=c.panel.read_json(sources.ROOT/'alignment.json');assert c.base.sha(args.out/'sources/source_arrays.npz')==src['sources_sha256']
    c.write(args.out/'protocol.json',{'recipe':'historical five-block grouped ridge family144 plus raw-interaction PCA32; strict modern-source reconstruction',
       'source_snapshot':c.panel.read_json(sources.ROOT/'cloud_results.ref.json')['snapshot'],'source_array_sha256':src['sources_sha256'],
       'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'response_target_sha256':expected['response_targets.npz'],
       'shared_encoder':{'seed':51,'epochs':180,'width':256,'neighbor_count':96,'target_temperature':.2,'train_temperature':.1,'decorrelation_weight':.01,'supervision':'restored FIT global gene-expression deltas only'},
       'ridge_scale':20000.,'penalties':[.5,.75,.5,.75,.25],'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False,
       'frozen':'modern original teacher keys; rebuilt response basis/donors/targets; cluster control predictor, ctrl19 and retuned gene shift; student objective/scorer/epoch16'})


def primitive(args):
    c.a.readout.guard();x=c.load(args.out/'sources/source_arrays.npz');e=c.load(args.out/'sources/esmc_embeddings.npz');np.testing.assert_array_equal(x['names'],e['names'])
    transforms=args.out/'transforms';gomask=np.linalg.norm(x['go_raw'],axis=1)>0;ppimask=x['interaction_raw_mask'];em=e['mask']
    go=pca_fit(x['go_raw'],256,transforms/'go256.npz',idx=np.flatnonzero(gomask[:N_FIT]),zero_missing=~gomask)
    # Recompute the modern RICO spectral producer at rank256 from its pinned
    # raw union matrix, with FIT rows only. Its stored 128-D output cannot
    # provide the historical 256-D source width.
    ppi=pca_fit(x['interaction_raw'],256,transforms/'ppi256.npz',idx=np.flatnonzero(ppimask[:N_FIT]),scale=False,zero_missing=~ppimask)
    esm=pca_fit(e['E'],256,transforms/'esm256.npz',idx=np.flatnonzero(em[:N_FIT]),scale=False,zero_missing=~em)
    interaction=l2(x['interaction_raw']);inter256=pca_fit(interaction,256,transforms/'interaction256.npz');inter32=pca_fit(interaction,32,transforms/'interaction32.npz')
    seq=np.concatenate([l2(go),l2(ppi),l2(esm),em[:,None].astype(np.float32)],1)
    c.save(args.out/'primitive_features.npz',names=x['names'],go=go,ppi=ppi,esm=esm,sequence_composite=seq,interaction256=inter256,interaction32=inter32,go_mask=gomask,ppi_mask=ppimask,esm_mask=em)
    c.write(args.out/'primitive_build.json',{'source_widths':{'GO':256,'PPI':256,'ESM':256,'sequence_composite':769,'interaction_family':256,'interaction_append':32},
       'differences_from_history':['Modern raw interaction source replaces historical STRING spectral source; use current RICO raw-matrix compression at rank256, FIT-only',
       'Current UniProt GO annotations and refreshed sequences; all PCA fitted on covered FIT rows only',
       'Retain duplicate protein sequences instead of marking a valid later gene missing',
       'Coverage is a real row-level sequence-availability indicator; remove split-local coverage and accidental GRN boundary coordinate'],
       'transforms_sha256':{p.name:c.base.sha(p) for p in transforms.glob('*.npz')},'features_sha256':c.base.sha(args.out/'primitive_features.npz')})
    print('MODERN_PRIMITIVES_BUILT',flush=True)


class SharedEncoder(torch.nn.Module):
    def __init__(self,structured_dims,alpha_dims):
        super().__init__()
        def tower(d):return torch.nn.Sequential(torch.nn.LayerNorm(d),torch.nn.Linear(d,256),torch.nn.GELU(),torch.nn.Linear(256,256))
        self.structured_projectors=torch.nn.ModuleList([tower(d) for d in structured_dims]);self.alpha_projectors=torch.nn.ModuleList([tower(d) for d in alpha_dims])
        self.token_score=torch.nn.Linear(256,1);self.fuse=torch.nn.Sequential(torch.nn.LayerNorm(256),torch.nn.Linear(256,256),torch.nn.GELU(),torch.nn.Linear(256,256))
    def forward(self,structured,alpha):
        tokens=[p(x) for p,x in zip(self.structured_projectors,structured,strict=True)]+[p(x) for p,x in zip(self.alpha_projectors,alpha,strict=True)]
        stack=torch.stack(tokens,1);weights=torch.softmax(self.token_score(F.gelu(stack)).squeeze(-1),1);mixed=(weights[:,:,None]*stack).sum(1)
        return F.normalize(mixed+self.fuse(mixed),dim=1)


def shared_inputs(args):
    x=c.load(args.out/'sources/source_arrays.npz');p=c.load(args.out/'primitive_features.npz')
    structured=[p['go'],p['ppi'],x['interaction_raw'],np.concatenate([p['go'],p['ppi'],p['sequence_composite'][:,:768]],1)]
    raw=sources.ROOT/'alphagenome_raw.npz';assert c.base.sha(raw)==sources.AG_SHA
    with np.load(raw,allow_pickle=True) as z:
        names=z['genes'].astype(str);group=z['feature_groups'].astype(str);values=z['values'].astype(np.float32);coverage=z['coverage_mask'].astype(bool)
    lookup={g:i for i,g in enumerate(names)};idx=np.array([lookup[g] for g in x['names']]);values=values[idx];values[~coverage[idx]]=0
    alpha=[values[:,group==g] for g in GROUPS];del values
    return [torch.as_tensor(l2(v),device='cuda') for v in structured],[torch.as_tensor(l2(v),device='cuda') for v in alpha]


def shared(args):
    c.a.readout.guard();_,truth,_,_=c.t.context(args);structured,alpha=shared_inputs(args);c.base.seed_all(51)
    model=SharedEncoder([v.shape[1] for v in structured],[v.shape[1] for v in alpha]).to('cuda')
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.0001)
    response=F.normalize(torch.as_tensor(truth['fit'],device='cuda'),dim=1);sim=response@response.T;sim.fill_diagonal_(-1e9);vals,ids=sim.topk(96,1)
    target=torch.zeros_like(sim).scatter_(1,ids,torch.softmax(vals/.2,1));eye=torch.eye(N_FIT,dtype=torch.bool,device='cuda');history=[];start=time.time()
    fitstructured=[v[:N_FIT] for v in structured];fitalpha=[v[:N_FIT] for v in alpha]
    for epoch in range(1,181):
        model.train();optimizer.zero_grad(set_to_none=True);fit=model(fitstructured,fitalpha);logits=(fit@fit.T/.1).masked_fill(eye,-1e9)
        supcon=-(target*torch.log_softmax(logits,1)).sum(1).mean();cov=fit.T@fit/N_FIT;off=cov-torch.diag(torch.diag(cov));decor=(off**2).mean();loss=supcon+.01*decor
        assert torch.isfinite(loss);loss.backward();optimizer.step()
        if epoch==1 or epoch%10==0:
            row={'epoch':epoch,'FIT_neighbor_cross_entropy':float(supcon.detach()),'FIT_covariance_penalty':float(decor.detach()),'seconds':time.time()-start};history.append(row);print('MODERN_SHARED_EPOCH',row,flush=True)
    model.eval()
    with torch.no_grad():embedding=model(structured,alpha).cpu().numpy()
    torch.save({'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'structured_dims':[v.shape[1] for v in structured],'alpha_dims':[v.shape[1] for v in alpha],'epoch':180,'seed':51},args.out/'shared_encoder.pt')
    c.save(args.out/'shared_embedding.npz',E=embedding)
    c.write(args.out/'shared_build.json',{'history':history,'FIT_rows':N_FIT,'TUNE_response_rows':0,'HOLD_response_rows':0,'checkpoint_sha256':c.base.sha(args.out/'shared_encoder.pt'),'embedding_sha256':c.base.sha(args.out/'shared_embedding.npz'),
       'architecture':'four structured plus five raw AlphaGenome tokens; per-token LayerNorm/Linear256/GELU/Linear256, attention pooling and residual fusion256; row L2 output',
       'historical_supervised_embeddings_loaded':False,'native_PPI_token':'modern physical-interaction source rows, rather than historical STRING perturbation adjacency'})


def ridge_complete(source,target,observed,path,alpha=.001):
    idx=np.flatnonzero(observed[:N_FIT]);z,m,s=standard(source,idx);x=torch.as_tensor(z[idx],device='cuda');y=torch.as_tensor(target[idx],device='cuda')
    # FP64 solve protects the small historical completion penalty from rounding.
    xx=x.double();yy=y.double();beta=torch.linalg.solve(xx.T@xx+alpha*torch.eye(xx.shape[1],device='cuda',dtype=torch.float64),xx.T@yy).float().cpu().numpy()
    result=target.copy();result[~observed]=(z@beta)[~observed];c.save(path,mean=m,std=s,beta=beta,fit_rows=idx,alpha=np.asarray(alpha))
    return result


def family(args):
    c.a.readout.guard();current,_,arrays,data=c.t.context(args);x=c.load(args.out/'sources/source_arrays.npz');p=c.load(args.out/'primitive_features.npz');shared=c.load(args.out/'shared_embedding.npz')['E'];tr=args.out/'transforms'
    ag96=pca_fit(shared,96,tr/'shared96.npz',exact=True);ag=np.concatenate([ag96,np.ones((len(shared),1),np.float32)],1)
    rnamask=np.linalg.norm(x['rna_raw'],axis=1)>0;rna=pca_fit(x['rna_raw'],128,tr/'rna128.npz',idx=np.flatnonzero(rnamask[:N_FIT]),zero_missing=~rnamask,exact=True)
    rna=ridge_complete(shared,rna,rnamask,tr/'rna_completion.npz')
    graph=x['grn_src']
    if not x['grn_src_mask'].all():graph=ridge_complete(shared,graph,x['grn_src_mask'],tr/'graph_completion.npz',alpha=1.)
    blocks=[ag,p['sequence_composite'],l2(rna),l2(graph),p['interaction256']];names=['shared_AG97','GO_PPI_ESM769','RNA128','PPI_Joung_source256','interaction256'];penalties=[.5,.75,.5,.75,.25]
    features=np.concatenate(blocks,1);z,m,s=standard(features);aug=np.concatenate([z,np.ones((len(z),1),np.float32)],1);diag=np.concatenate([np.full(b.shape[1],pen,np.float32) for b,pen in zip(blocks,penalties)]+[np.zeros(1,np.float32)])
    xf=torch.as_tensor(aug[:N_FIT],device='cuda');yf=torch.as_tensor(arrays['rebuilt_fit'],device='cuda');beta=torch.linalg.solve(xf.T@xf+torch.diag(torch.as_tensor(diag*20000,device='cuda')),xf.T@yf).cpu().numpy()
    coeff=(aug@beta).astype(np.float32);fam=pca_fit(coeff,144,tr/'family144.npz',exact=True);fam,fm,fs=standard(fam);inter,im,iss=standard(p['interaction32'])
    c.save(tr/'grouped_ridge.npz',mean=m,std=s,beta=beta,penalty=diag,ridge_scale=np.asarray(20000.),family_mean=fm,family_std=fs,interaction_mean=im,interaction_std=iss)
    split={'fit':slice(0,1427),'tune':slice(1427,1784),'hold':slice(1784,None)};out={}
    for name,sl in split.items():
        np.testing.assert_array_equal(x['names'][sl],current['perts'][name]);out['family_'+name]=fam[sl];out['interaction_'+name]=inter[sl];out['perts_'+name]=x['names'][sl];out['predicted_coefficients_'+name]=coeff[sl]
    c.save(args.out/'descriptor.npz',**out);c.save(args.out/'family_source_blocks.npz',**dict(zip(names,blocks)))
    report={'names':names,'widths':[v.shape[1] for v in blocks],'penalties':penalties,'ridge_scale':20000.,'family_width':144,'append_width':32,'total_student_width':176,
       'RNA_observed_rows':int(rnamask.sum()),'RNA_FIT_completion_rows':int(rnamask[:N_FIT].sum()),'GRN_observed_rows':int(x['grn_src_mask'].sum()),
       'predicted_coefficient_rowcorr':{name:float(c.panel.pearson_rows(coeff[sl],arrays['rebuilt_'+name]).mean()) for name,sl in split.items() if name!='hold'},
       'descriptor_sha256':c.base.sha(args.out/'descriptor.npz'),'source_blocks_sha256':c.base.sha(args.out/'family_source_blocks.npz'),
       'FIT_only':True,'TUNE_response_fitting':False,'HOLD_response_truth_accessed':False,
       'legality_changes':['FIT-only shared-response supervision, PCA, standardization, grouped ridge and missing-row completion',
       'New annotation versions and physical PPI replace old annotation/STRING inputs',
       'RNA rescue learns from the rebuilt FIT-only shared embedding, not the old FIT+TUNE shared checkpoint',
       'Corrected 769-column sequence composite excludes the historical accidental extra GRN coordinate']}
    c.write(args.out/'family_build.json',report);print('MODERN_FAMILY_BUILT',report,flush=True)


def verify(args):
    c.a.readout.guard();errors={};p=c.load(args.out/'primitive_features.npz');x=c.load(args.out/'sources/source_arrays.npz');state=torch.load(args.out/'shared_encoder.pt',map_location='cpu',weights_only=False)
    model=SharedEncoder(state['structured_dims'],state['alpha_dims']).to('cuda');model.load_state_dict(state['state_dict']);model.eval();st,al=shared_inputs(args)
    with torch.no_grad():e=model(st,al).cpu().numpy()
    expected=c.load(args.out/'shared_embedding.npz')['E'];np.testing.assert_array_equal(e,expected);errors['shared_embedding']=float(abs(e-expected).max());del st,al,model
    b=c.load(args.out/'family_source_blocks.npz');names=c.panel.read_json(args.out/'family_build.json')['names'];raw=np.concatenate([b[n] for n in names],1);r=c.load(args.out/'transforms/grouped_ridge.npz');z=(raw-r['mean'])/r['std'];coeff=np.concatenate([z,np.ones((len(z),1),np.float32)],1)@r['beta'];fam=(apply_pca(coeff,args.out/'transforms/family144.npz')-r['family_mean'])/r['family_std'];inter=(p['interaction32']-r['interaction_mean'])/r['interaction_std'];saved=c.load(args.out/'descriptor.npz')
    for name,sl in {'fit':slice(0,1427),'tune':slice(1427,1784),'hold':slice(1784,None)}.items():
        for k,v in [('family',fam),('interaction',inter),('predicted_coefficients',coeff)]:np.testing.assert_array_equal(v[sl],saved[k+'_'+name]);errors[k+'_'+name]=float(abs(v[sl]-saved[k+'_'+name]).max())
    c.write(args.out/'runner_verification.json',{'verified':True,'max_absolute_error':max(errors.values()),'errors':errors,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','primitive','shared','family','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args();globals()[args.phase](args)
if __name__=='__main__':main()
