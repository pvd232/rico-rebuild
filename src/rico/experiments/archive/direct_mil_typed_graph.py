"""Bounded typed-graph probe after the negative descriptor cleanup screen.

Uses the edge-conditioned sparse-attention equations from TxPert ExphormerLayer
(valence-labs/TxPert 08d82eea86746b044cf7531f4ec8c5f60e1cb73f), adapted for
external node features, native torch aggregation, and FIT-only normalization.
Research adaptation; upstream attribution/license: third_party/txpert/.
This is not a reproduction of TxPert's complete predictor.
"""
from __future__ import annotations
import argparse
import hashlib
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy import sparse

from rico.experiments.archive import direct_mil_prior_dedup as d

c,m,s,R=d.c,d.m,d.s,d.R
PARENT=d.EXP/'direct_mil_dedup/36346917511-1'
GRN=d.EXP/'grn_recovery_comparison/36109862564/features'
MODES=('self_only','ppi','ppi_joung')
TYPES=('physical_PPI','Joung_positive','Joung_negative','Joung_positive_reverse','Joung_negative_reverse','self')
CHECKPOINTS=(16,48)


class FitNorm(nn.Module):
    """BatchNorm with statistics restricted to FIT nodes, including at eval."""
    def __init__(self,width):
        super().__init__();self.weight=nn.Parameter(torch.ones(width));self.bias=nn.Parameter(torch.zeros(width))
        self.register_buffer('mean',torch.zeros(width));self.register_buffer('var',torch.ones(width))
    def forward(self,x):
        if self.training:
            mean=x[:1427].mean(0);var=x[:1427].var(0,unbiased=False)
            with torch.no_grad():self.mean.lerp_(mean.detach(),.1);self.var.lerp_(var.detach()*1427/1426,.1)
        else:mean,var=self.mean,self.var
        return (x-mean)*torch.rsqrt(var+1e-5)*self.weight+self.bias


class TypedAttention(nn.Module):
    def __init__(self):
        super().__init__();self.Q=nn.Linear(128,128,bias=False);self.K=nn.Linear(128,128,bias=False);self.V=nn.Linear(128,128,bias=False)
        self.E=nn.Linear(128,128,bias=False);self.E_bias=nn.Linear(128,2)
        self.norm1=FitNorm(128);self.norm2=FitNorm(128)
        self.ff=nn.Sequential(nn.Linear(128,256),nn.ReLU(),nn.Dropout(.1),nn.Linear(256,128),nn.Dropout(.1));self.drop=nn.Dropout(.1)
    def forward(self,x,edge,attr,diagnose=False):
        src,dst=edge;v=self.V(x).reshape(-1,2,64)
        score=((self.K(x).reshape(-1,2,64)[src]*self.Q(x).reshape(-1,2,64)[dst]*self.E(attr).reshape(-1,2,64))/8).sum(-1,keepdim=True)
        score=torch.exp((score+self.E_bias(attr)[:,:,None]).clamp(-5,5))
        total=score.new_zeros((len(x),2,1)).index_add(0,dst,score)
        msg=v.new_zeros(v.shape).index_add(0,dst,v[src]*score)
        h=self.norm1(x+self.drop((msg/(total+1e-6)).reshape_as(x)));h=self.norm2(h+self.ff(h))
        return h,score/(total[dst]+1e-6) if diagnose else None


class GraphEncoder(nn.Module):
    def __init__(self):
        super().__init__();self.input=nn.Linear(144,128);self.edge_map=nn.Linear(len(TYPES),128,bias=False)
        self.layers=nn.ModuleList([TypedAttention() for _ in range(4)])
        self.output=nn.Linear(128,32);self.coefficients=nn.Linear(32,210)
    def forward(self,x,edge,types,diagnose=False):
        h=self.input(x);attr=self.edge_map(types);alpha=None
        for layer in self.layers:h,alpha=layer(h,edge,attr,diagnose)
        z=F.leaky_relu(self.output(h));return z,self.coefficients(z),alpha


def state_digest(model):
    sha=hashlib.sha256()
    for k,v in model.state_dict().items():sha.update(k.encode());sha.update(v.detach().cpu().numpy().tobytes())
    return sha.hexdigest()


def arrays(folder):
    z=c.load(folder/'descriptor.npz');return z,np.concatenate([z['family_'+sp] for sp in d.SPLITS])


def prepare(args):
    d.b.guard();args.out.mkdir(parents=True,exist_ok=False)
    cloud=c.panel.read_json(PARENT/'cloud_results.ref.json');assert cloud['all_cloud_files_verified']
    assert c.panel.read_json(PARENT/'runner_verification.json')['maximum_absolute_error']==0
    freeze=c.panel.read_json(PARENT/'tune_freeze.json');mode=max(('dedup_no_ag','dedup_with_ag'),key=lambda a:freeze['TUNE'][a])
    # Clean branch selected from TUNE only, even though the reference won overall.
    shutil.copytree(PARENT/'descriptors'/mode,args.out/'node_features')
    x=c.load(d.SOURCE/'source_arrays.npz');g=c.load(GRN/'joung_evidence_and_null.npz');p=sparse.load_npz(GRN/'physical_ppi.npz').tocsr()
    axis=c.load(GRN/'ppi_joung_src.npz')['hgnc_ids'];np.testing.assert_array_equal(axis,g['hgnc_ids']);lookup={str(v):i for i,v in enumerate(axis)};order=np.array([lookup[str(v)] for v in x['hgnc_ids']])
    p=p[order][:,order];j=g['signed_response'][np.ix_(order,order)];np.fill_diagonal(j,0)
    sources=[p.tocoo(),sparse.coo_matrix(j>0),sparse.coo_matrix(j<0),sparse.coo_matrix(j.T>0),sparse.coo_matrix(j.T<0),sparse.eye(len(order),format='coo')]
    # One edge per endpoint pair, with multi-hot source provenance.
    n=len(order);pairs=np.unique(np.concatenate([v.row*n+v.col for v in sources]));types=np.zeros((len(pairs),len(TYPES)),np.float32)
    for k,v in enumerate(sources):types[np.searchsorted(pairs,v.row*n+v.col),k]=1
    edge=np.stack([pairs//n,pairs%n]);assert len(np.unique(pairs))==len(pairs);assert int(types[:,0].sum())==187216
    c.save(args.out/'graph.npz',edge=edge,types=types,hgnc_ids=x['hgnc_ids'],perts=x['names'])
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'parent':str(PARENT),'parent_viper':cloud['snapshot'],
        'node_branch':mode,'node_branch_TUNE':freeze['TUNE'][mode],'modes':MODES,'checkpoints':CHECKPOINTS,'graph_seed':51,'student_seed':123460,'student_epochs':16,
        'encoder':'144 ->128; four TxPert-style edge-conditioned attention layers, two heads, dropout0.1; output32; coefficient210 auxiliary head',
        'objective':'FIT-standardized coefficient MSE +0.2 row-correlation loss; AdamW lr0.001 weight_decay0.0001; full graph forward, FIT loss only',
        'adaptations_from_TxPert':['External biological features replace learned node-ID table','Native torch deterministic index_add replaces torch_scatter','FIT-only BatchNorm statistics','No expander edges; no auxiliary local GATv2 branch','Linear edge-feature map, no edge-state updates','Typed signed Joung responses replace GO edge channel','Two fixed encoder checkpoints, followed by unchanged MIL student'],
        'edge_types':TYPES,'source_edge_counts':types.sum(0).astype(int).tolist(),'union_edges':len(pairs),'nodes':n,
        'edge_rule':'Binary membership with signed Joung response types and separately typed reverse edges; union overlap stored multi-hot. No diffusion or homology restarts.',
        'FIT_only_fitting':True,'TUNE_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_truth_before_freeze':False,
        'external_unlabeled_HOLD_node_features_in_graph':True,'graph_scope':'2057 perturbation genes, matching reduced-perturbation TxPert mode; external PPI nodes are not represented',
        'source_hashes':{f:c.base.sha(GRN/f) for f in ('physical_ppi.npz','joung_evidence_and_null.npz','ppi_joung_src.npz','source_contract.json')},
        'fixed':'Teacher keys/conditioning, Family64 similarity, response210/decoder/donors/targets, control predictions and shift, scorer and student loss/epoch.'})
    c.write(args.out/'operator_checks.json',operator_checks())


def graph_for(args,mode):
    z=c.load(args.out/'graph.npz');types=z['types'].copy()
    if mode=='self_only':types[:,:5]=0
    if mode=='ppi':types[:,1:5]=0
    keep=types.any(1);return torch.as_tensor(z['edge'][:,keep],device='cuda'),torch.as_tensor(types[keep],device='cuda')


def operator_checks():
    # Query-dependent neighbor preferences, edge provenance, isolated self support,
    # and native aggregation checked against explicit destination sums.
    c.base.seed_all(91);layer=TypedAttention().cuda().eval();x=torch.randn(5,128,device='cuda');edge=torch.tensor([[0,1,2,3,4,0],[2,2,2,3,4,4]],device='cuda');attr=torch.randn(6,128,device='cuda')
    with torch.no_grad():
        _,a=layer(x,edge,attr,True);changed=x.clone();changed[2]*=-2;_,aa=layer(changed,edge,attr,True)
        delta=float(abs(a[:2]-aa[:2]).max());assert delta>1e-6
        types=attr.clone();types[0]*=-3;_,ab=layer(x,edge,types,True);edge_delta=float(abs(a-ab).max());assert edge_delta>1e-6
        v=layer.V(x).reshape(-1,2,64);native=v.new_zeros(v.shape).index_add(0,edge[1],v[edge[0]]*a)
        explicit=torch.stack([(v[edge[0][edge[1]==i]]*a[edge[1]==i]).sum(0) for i in range(len(x))]);torch.testing.assert_close(native,explicit,rtol=1e-6,atol=1e-6)
        assert abs(float(a[3].mean())-1)<1e-4
    norm=FitNorm(128).cuda().train();z=torch.randn(2057,128,device='cuda');out=norm(z);z[1427:]+=100;other=norm(z);torch.testing.assert_close(out[:1427],other[:1427],rtol=0,atol=0)
    return {'passed':True,'query_change':delta,'edge_type_change':edge_delta,'native_vs_explicit_sum_max_error':float(abs(native-explicit).max()),'FIT_statistics_independent_of_TUNE_HOLD_features':True}


def train(args):
    d.b.guard();original,x=arrays(args.out/'node_features');x=torch.as_tensor(x,device='cuda');target=d.base_data()['targets'];mean=target['fit'].mean(0);std=target['fit'].std(0,unbiased=False).clamp_min(1e-6);target={sp:(v-mean)/std for sp,v in target.items()}
    truth={sp:c.load(R/'labels'/(sp+'.npz'))['gene_delta'] for sp in ('fit','tune')};rows=[];initial=[]
    for mode in MODES:
        c.base.seed_all(51);model=GraphEncoder().cuda();initial.append(state_digest(model));edge,types=graph_for(args,mode);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);history=[];start=time.time()
        for epoch in range(1,49):
            model.train();latent,pred,_=model(x,edge,types);fit=pred[:1427];mse=F.mse_loss(fit,target['fit']);corr=1-F.cosine_similarity(fit-fit.mean(1,keepdim=True),target['fit']-target['fit'].mean(1,keepdim=True),dim=1).mean();loss=mse+.2*corr
            assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            if epoch in CHECKPOINTS:
                model.eval()
                with torch.no_grad():latent,pred,alpha=model(x,edge,types,True)
                h={'epoch':epoch,'FIT_MSE':float(mse.detach()),'FIT_corr_loss':float(corr.detach()),'TUNE_MSE':float(F.mse_loss(pred[1427:1784],target['tune'])),'TUNE_coeff_rowcorr':float(c.panel.pearson_rows(pred[1427:1784].cpu().numpy(),target['tune'].cpu().numpy()).mean()),'seconds':time.time()-start}
                history.append(h);variant=f'{mode}_g{epoch}';folder=args.out/'descriptors'/variant;folder.mkdir(parents=True)
                z,zm,zs=m.standard(latent.cpu().numpy());arrays_out={k:v for k,v in original.items() if not k.startswith('interaction_')};arrays_out.update({'interaction_'+sp:z[sl] for sp,sl in d.SPLITS.items()});c.save(folder/'descriptor.npz',**arrays_out);c.save(folder/'graph_transform.npz',mean=zm,std=zs,target_mean=mean.cpu().numpy(),target_std=std.cpu().numpy())
                torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'epoch':epoch,'seed':51,'mode':mode},folder/'graph.pt')
                # Record allocation by relation; divide multi-hot overlap equally.
                allocation=(alpha.mean(1).reshape(-1,1)*types/types.sum(1,keepdim=True)).sum(0)/len(x)
                c.write(folder/'graph_build.json',{'mode':mode,'epoch':epoch,'history':history,'attention_allocation':dict(zip(TYPES,allocation.cpu().tolist())),'descriptor_sha256':c.base.sha(folder/'descriptor.npz'),'graph_checkpoint_sha256':c.base.sha(folder/'graph.pt')})
                student_data=data_for(folder);s.SPECS[variant]={}
                with torch.random.fork_rng(devices=[0]):
                    student,student_history=s.train(student_data,variant,123460);row=s.record(args,student,student_data,variant,123460,truth,student_history)
                row.update(descriptor_folder=str(folder),changed_components=['student.descriptor.deduplicated_family144','student.descriptor.typed_graph32.'+mode],graph_epoch=epoch,graph_history=list(history),graph_attention_allocation=dict(zip(TYPES,allocation.cpu().tolist())));rows.append(row);print('TYPED_GRAPH_TUNE',variant,row['tune_PD'],h,flush=True)
        del model,opt;torch.cuda.empty_cache()
    assert len(set(initial))==1
    c.write(args.out/'tune_records.json',rows);scores={r['variant']:r['tune_PD'] for r in rows};scores['reference']=d.cfg()['metrics']['canonical_TUNE'];selected=max(scores,key=scores.get)
    c.write(args.out/'tune_freeze.json',{'selected':selected,'TUNE':scores,'graph_initial_state_sha256':initial[0],'HOLD_truth_opened_for_new_arms':False,'prediction_hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows}})


def data_for(folder):
    z=c.load(folder/'descriptor.npz');data=d.base_data()
    data['student_features']={sp:torch.as_tensor(np.concatenate([z['family_'+sp],z['interaction_'+sp]],1),device='cuda') for sp in d.SPLITS}
    for sp in d.SPLITS:np.testing.assert_array_equal(z['perts_'+sp],data['perts'][sp])
    data['hashes'].update(student_descriptor=c.base.sha(folder/'descriptor.npz'),graph_checkpoint=c.base.sha(folder/'graph.pt'))
    return data


def verify(args):
    d.b.guard();c.base.seed_all(51);_,x=arrays(args.out/'node_features');x=torch.as_tensor(x,device='cuda')
    for r in c.panel.read_json(args.out/'results.json'):
        folder=Path(r['descriptor_folder']);ck=torch.load(folder/'graph.pt',map_location='cuda',weights_only=False);model=GraphEncoder().cuda();model.load_state_dict(ck['state_dict']);model.eval();edge,types=graph_for(args,ck['mode'])
        with torch.no_grad():latent,_,_=model(x,edge,types)
        tr=c.load(folder/'graph_transform.npz');z=(latent.cpu().numpy()-tr['mean'])/tr['std'];saved=c.load(folder/'descriptor.npz')
        for sp,sl in d.SPLITS.items():np.testing.assert_array_equal(z[sl],saved['interaction_'+sp])
        data=data_for(folder);student=c.a.learning.initialize({'seed':r['seed']},data);arm=args.out/'arms'/r['arm'];student.load_state_dict(torch.load(arm/'model.pt',map_location='cuda',weights_only=False)['state_dict']);student.eval();pred,_=c.pop.predict(student,data)
        for sp in d.SPLITS:
            for k,v in c.load(arm/(sp+'.npz')).items():np.testing.assert_array_equal(v,pred[sp][k])
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,'graph_and_student_replayed':True,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('prepare','train','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if args.phase=='evaluate':d.evaluate(args)
    else:globals()[args.phase](args)


if __name__=='__main__':main()
