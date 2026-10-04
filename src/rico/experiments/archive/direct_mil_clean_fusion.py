"""Keep FIT response-neighbor fusion while removing repeated source paths.

Two predeclared arms: unique GO/ESM/HGNC/Reactome inputs, with or without
five raw AlphaGenome modalities. No PPI, GRN or composite feature enters
the fusion. Physical PPI is retained once in the interaction32 append.
"""
from __future__ import annotations
import argparse
import gc
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_prior_dedup as d

c,m,s,R=d.c,d.m,d.s,d.R
PARENT=d.EXP/'direct_mil_dedup/36346917511-1'
MODES=('fusion_no_ag','fusion_with_ag')


class CleanFusion(m.SharedEncoder):
    def forward(self,structured,alpha):
        values=structured+alpha;projectors=list(self.structured_projectors)+list(self.alpha_projectors)
        mask=torch.stack([v.abs().sum(1)>0 for v in values],1)
        stack=torch.stack([p(v) for p,v in zip(projectors,values)],1)
        scores=self.token_score(F.gelu(stack)).squeeze(-1).masked_fill(~mask,-torch.inf)
        empty=~mask.any(1);scores=scores.masked_fill(empty[:,None],0.)
        weights=torch.softmax(scores,1)*mask
        mixed=(weights[:,:,None]*stack).sum(1)
        out=F.normalize(mixed+self.fuse(mixed),dim=1);return out.masked_fill(empty[:,None],0.)


def inputs(use_ag):
    x=c.load(d.SOURCE/'source_arrays.npz');p=c.load(d.BUILDER/'primitive_features.npz');a=c.panel.read_json(d.SOURCE/'alignment.json');ng,nr=a['rna_HGNC_family_columns'],a['rna_Reactome_columns']
    structured=[m.l2(p['go']),m.l2(p['esm']),m.l2(x['rna_raw'][:,:ng]),m.l2(x['rna_raw'][:,-nr:])]
    alpha=[]
    if use_ag:
        assert c.base.sha(d.SOURCE/'alphagenome_raw.npz')==m.sources.AG_SHA
        with np.load(d.SOURCE/'alphagenome_raw.npz',allow_pickle=True) as z:
            lookup={str(v):i for i,v in enumerate(z['genes'])};ix=np.array([lookup[str(v)] for v in x['names']]);values=z['values'].astype(np.float32)[ix];groups=z['feature_groups'].astype(str);mask=z['coverage_mask'][ix].astype(bool)
        values[~mask]=0;alpha=[m.l2(values[:,groups==g]) for g in m.GROUPS];del values;gc.collect()
    return [torch.as_tensor(v,device='cuda') for v in structured],[torch.as_tensor(v,device='cuda') for v in alpha],x['names']


def prepare(args):
    d.b.guard();args.out.mkdir(parents=True,exist_ok=False);assert c.panel.read_json(PARENT/'runner_verification.json')['maximum_absolute_error']==0.
    cloud=c.panel.read_json(PARENT/'cloud_results.ref.json');assert cloud['all_cloud_files_verified']
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'parent_viper':cloud['snapshot'],
        'variants':MODES,'fusion_seed':51,'fusion_epochs':180,'student_seed':123460,'student_epoch':16,
        'structured_tokens':['GO256','ESMC256','HGNC_RNA_annotations','Reactome_RNA_annotations'],'optional_tokens':list(m.GROUPS),
        'unique_paths':'Each source enters fusion once, with no source-bypass concatenation, GO-derived RNA subset, PPI input, mixed diffusion, or RNA imputation. Physical PPI appears only in interaction32.',
        'fusion_architecture':'Current SharedEncoder per-token LayerNorm/Linear256/GELU/Linear256, attention pooling, residual fusion256; explicit masking of unavailable modalities added',
        'supervision':'Same FIT response-neighbor objective as current shared encoder: top96 cosine neighbors, target temperature0.2, training temperature0.1, covariance penalty0.01',
        'descriptor':'Unique-source fused256 -> FIT-only ridge response210 (penalty0.5,scale20000) -> exact FIT PCA144; frozen interaction32 appended',
        'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_truth_before_freeze':False,
        'fixed':'Teacher keys and Family64 similarity/conditioning; response basis/donors/targets/decoder; cluster controls and gene shift; student scoring/loss/epoch.'})


def train(args):
    d.b.guard();truth={sp:c.load(R/'labels'/(sp+'.npz'))['gene_delta'] for sp in ('fit','tune')};response=c.load(R/'response_targets.npz');targets={sp:response['rebuilt_'+sp] for sp in ('fit','tune')}
    original=c.load(R/'descriptor.npz');append=np.concatenate([original['interaction_'+sp] for sp in d.SPLITS]);rows=[]
    observed=F.normalize(torch.as_tensor(truth['fit'],device='cuda'),dim=1);similarity=observed@observed.T;similarity.fill_diagonal_(-1e9);values,ids=similarity.topk(96,1);target=torch.zeros_like(similarity).scatter_(1,ids,torch.softmax(values/.2,1));eye=torch.eye(1427,dtype=torch.bool,device='cuda')
    for mode in MODES:
        st,al,names=inputs(mode=='fusion_with_ag');c.base.seed_all(51);model=CleanFusion([v.shape[1] for v in st],[v.shape[1] for v in al]).cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.0001);history=[];start=time.time()
        for epoch in range(1,181):
            model.train();optimizer.zero_grad(set_to_none=True);embedding=model([v[:1427] for v in st],[v[:1427] for v in al]);logits=(embedding@embedding.T/.1).masked_fill(eye,-1e9);neighbor=-(target*torch.log_softmax(logits,1)).sum(1).mean();cov=embedding.T@embedding/1427;decor=((cov-torch.diag(torch.diag(cov)))**2).mean();loss=neighbor+.01*decor;assert torch.isfinite(loss);loss.backward();optimizer.step()
            if epoch==1 or epoch%30==0:
                h={'epoch':epoch,'FIT_neighbor_cross_entropy':float(neighbor.detach()),'FIT_covariance_penalty':float(decor.detach()),'seconds':time.time()-start};history.append(h);print('CLEAN_FUSION_EPOCH',mode,h,flush=True)
        model.eval()
        with torch.no_grad():embedding=model(st,al).cpu().numpy()
        folder=args.out/'descriptors'/mode
        d.fit_descriptor(folder,[embedding],[.5],append,['unique_source_fusion256'],names,targets)
        torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'structured_dims':[v.shape[1] for v in st],'alpha_dims':[v.shape[1] for v in al],'seed':51,'epoch':180,'mode':mode},folder/'fusion.pt');c.write(folder/'fusion_history.json',history)
        data=d.arm_data(folder);data['hashes']['fusion_checkpoint']=c.base.sha(folder/'fusion.pt');s.SPECS[mode]={};student,student_history=s.train(data,mode,123460);row=s.record(args,student,data,mode,123460,truth,student_history);row.update(descriptor_folder=str(folder),changed_components=['student.descriptor.unique_source_response_fusion.'+mode],fusion_checkpoint_sha256=c.base.sha(folder/'fusion.pt'),fusion_history=history);rows.append(row)
        del model,optimizer,st,al,student,data;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'tune_records.json',rows);scores={r['variant']:r['tune_PD'] for r in rows};scores['reference']=d.cfg()['metrics']['canonical_TUNE'];selected=max(scores,key=scores.get)
    c.write(args.out/'tune_freeze.json',{'selected':selected,'TUNE':scores,'HOLD_truth_opened_for_new_arms':False,'prediction_hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows}})


def verify(args):
    d.b.guard();c.base.seed_all(51)
    for r in c.panel.read_json(args.out/'results.json'):
        folder=Path(r['descriptor_folder']);ck=torch.load(folder/'fusion.pt',map_location='cuda',weights_only=False);model=CleanFusion(ck['structured_dims'],ck['alpha_dims']).cuda();model.load_state_dict(ck['state_dict']);model.eval();st,al,_=inputs(ck['mode']=='fusion_with_ag')
        with torch.no_grad():actual=model(st,al).cpu().numpy()
        np.testing.assert_array_equal(actual,c.load(folder/'blocks.npz')['unique_source_fusion256']);del model,st,al;gc.collect();torch.cuda.empty_cache()
    d.verify(args)
    check=c.panel.read_json(args.out/'runner_verification.json');check['unique_source_fusion_replayed']=True;c.write(args.out/'runner_verification.json',check)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('prepare','train','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if args.phase=='evaluate':d.evaluate(args)
    else:globals()[args.phase](args)


if __name__=='__main__':main()
