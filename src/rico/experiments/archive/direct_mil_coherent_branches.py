"""Preserve unsupervised graph information without ingesting any prior twice.

Two disjoint source allocations into response64 + graph112, used together by
student, rebuilt teacher and cosine. This is graph-profile PCA, not a GNN.
"""
from __future__ import annotations
import argparse
import gc
import os
import shutil
from pathlib import Path
import numpy as np
import torch

from rico.experiments.archive import direct_mil_coherent_identity as p

c,t,d,s,R=p.c,p.t,p.d,p.s,p.R
PARENT=p.a.EXP/'direct_mil_coherent/36360348028-1'
LAYOUTS={
    'physical_separate': (tuple(x for x in p.BLOCKS if x!='physical_neighbors'), ('physical_neighbors',)),
    'graph_separate': (p.BLOCKS[:5],p.BLOCKS[5:]),
}


def build(out,mode):
    supervised,graph=LAYOUTS[mode]
    assert not set(supervised)&set(graph) and set(supervised)|set(graph)==set(p.BLOCKS)
    folder=out/'identities'/mode;folder.mkdir(parents=True)
    # Same centered, whitened FIT response64 frame. Only source ownership moves.
    frame=c.load(out/'fixed/response64_frame.npz');response=c.load(out/'fixed/response_targets.npz')
    target=((response['rebuilt_fit']-frame['mean'])@frame['basis'])/frame['scale']
    y=t.tensor(target.astype(np.float64));ym=y.mean(0,keepdim=True)
    kernel=torch.zeros((p.NF,p.NF),device='cuda',dtype=torch.float64)
    for name,values,mean,std in p.normalized_blocks(out):
        if name in supervised:
            x=t.tensor(values[:p.NF]);kernel+=(x@x.T/x.shape[1]).double()/20.
    kernel=.5*(kernel+kernel.T);kernel.diagonal().add_(1.)
    dual=torch.cholesky_solve(y-ym,torch.linalg.cholesky(kernel))
    pred=torch.zeros((2057,64),device='cuda',dtype=torch.float64)+ym
    state={'intercept':ym.cpu().numpy()}
    for name,values,mean,std in p.normalized_blocks(out):
        if name not in supervised:continue
        x=t.tensor(values).double();beta=x[:p.NF].T@dual/(20.*x.shape[1]);pred+=x@beta
        state.update({name+'_mean':mean,name+'_std':std,name+'_beta':beta.cpu().numpy()})
    pred=pred.cpu().numpy();mean,std=pred[:p.NF].mean(0,keepdims=True),np.maximum(pred[:p.NF].std(0,keepdims=True),1e-6)
    family=((pred-mean)/std).astype(np.float32);state.update(output_mean=mean,output_std=std)
    c.save(folder/'ridge.npz',**state)
    # FIT-only PCA of complete row-normalized graph profiles. No supervised
    # graph copy also enters the ridge. Equal energy per prior before PCA.
    kernel=torch.zeros((p.NF,p.NF),device='cuda',dtype=torch.float64)
    raw=c.load(out/'inputs/source_blocks.npz');pca={}
    for name in graph:
        block=raw[name].astype(np.float64)
        block/=np.maximum(np.linalg.norm(block,axis=1,keepdims=True),1e-8)*np.sqrt(len(graph))
        center=block[:p.NF].mean(0,keepdims=True)
        values=(block-center).astype(np.float32);x=t.tensor(values[:p.NF])
        kernel+=(x@x.T).double();pca[name+'_mean']=center
    eig,vec=torch.linalg.eigh(.5*(kernel+kernel.T));eig=eig[-112:].flip(0);vec=vec[:,-112:].flip(1)
    assert float(eig.min())>1e-8
    right=vec/torch.sqrt(eig)[None,:];projection=torch.zeros((2057,112),device='cuda',dtype=torch.float64)
    for name in graph:
        block=raw[name].astype(np.float64)
        block/=np.maximum(np.linalg.norm(block,axis=1,keepdims=True),1e-8)*np.sqrt(len(graph))
        values=(block-pca[name+'_mean']).astype(np.float32);x=t.tensor(values).double();basis=x[:p.NF].T@right
        pca[name+'_basis']=basis.cpu().numpy();projection+=x@basis
    # Deterministic column orientation; the stored basis fixes deployment.
    bases=np.concatenate([pca[name+'_basis'] for name in graph]);idx=np.argmax(abs(bases),axis=0)
    signs=np.sign(bases[idx,np.arange(112)]);signs=np.where(signs==0,1.,signs)
    projection=projection.cpu().numpy()*signs
    for name in graph:pca[name+'_basis']*=signs
    gm,gs=projection[:p.NF].mean(0,keepdims=True),np.maximum(projection[:p.NF].std(0,keepdims=True),1e-6)
    graph_identity=((projection-gm)/gs).astype(np.float32);pca.update(output_mean=gm,output_std=gs,eigenvalues=eig.cpu().numpy())
    c.save(folder/'graph_pca.npz',**pca)
    identity=np.concatenate([family,graph_identity],1);axes=c.load(out/'inputs/features.npz');arrays={}
    for sp,sl in d.SPLITS.items():
        arrays.update({'identity_'+sp:identity[sl],'perts_'+sp:axes['names'][sl],'hgnc_ids_'+sp:axes['hgnc_ids'][sl]})
    c.save(folder/'identity.npz',**arrays)
    c.write(folder/'projection.json',{'mode':mode,'response64_sources':supervised,'graph112_sources':graph,
        'source_sets_disjoint':True,'ridge_alpha':20.,'width':176,'common_identity_consumers':['student','teacher biological query','biological cosine'],
        'graph_PCA':'FIT-only complete normalized neighbor/annotation profiles; no top-k pruning, no message-passing claim.',
        'identity_sha256':c.base.sha(folder/'identity.npz'),'ridge_sha256':c.base.sha(folder/'ridge.npz'),
        'graph_pca_sha256':c.base.sha(folder/'graph_pca.npz'),
        'FIT_response64_rowcorr':float(c.panel.pearson_rows(pred[:p.NF],target).mean()),
        'TUNE_response64_rowcorr':float(c.panel.pearson_rows(pred[1427:1784],((response['rebuilt_tune']-frame['mean'])@frame['basis'])/frame['scale']).mean())})
    del raw,kernel,x,right,dual;gc.collect();torch.cuda.empty_cache()


def prepare(args):
    d.b.guard();args.out.mkdir(parents=True,exist_ok=False)
    assert c.panel.read_json(PARENT/'runner_verification.json')['maximum_absolute_error']==0.
    cloud=c.panel.read_json(PARENT/'cloud_results.ref.json');assert cloud['all_cloud_files_verified']
    for name in ('fixed','inputs'):
        shutil.copytree(PARENT/name,args.out/name,copy_function=os.link)
    for name in ('source_registry.json','baseline_replay.json'):
        shutil.copyfile(PARENT/name,args.out/name)
    (args.out/'code').mkdir()
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'source_parent':str(PARENT),'source_viper':cloud['snapshot'],'layouts':LAYOUTS,
        'changed':'Preserve unsupervised graph112 alongside supervised response64; source sets are disjoint.',
        'common_identity':'All176 coordinates supplied to teacher, student and cosine, from exactly one versioned file.',
        'fixed':'Source records, response basis, donors, targets, control predictor, ctrl19/control20, gene shift, decoder.',
        'teacher_epochs':10,'student_checkpoints':[8,16],'ridge_alpha':20.,'student_seed':123460,
        'selection':'Maximum TUNE PD over two source allocations/checkpoints; all HOLD predictions frozen before evaluation.',
        'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,
        'HOLD_response_truth_access_before_prediction_freeze':False,'no_legacy_biological_embedding':True,
        'no_duplicate_PPI_entry':True,'graph_method':'FIT PCA of complete typed source profiles, not TxPert or another neural graph.'})


def initialize(seed,data):
    return c.a.learning.gap.pinned.initialize('baseline',seed,data['device'])


def data_for(out,mode):
    data=p.make_data(out,mode)
    data['hashes']['graph_pca']=c.base.sha(out/'identities'/mode/'graph_pca.npz')
    return data


def train(args):
    d.b.guard();rows=[];truth={sp:c.load(R/'labels'/(sp+'.npz'))['gene_delta'] for sp in ('fit','tune')}
    for mode in LAYOUTS:
        build(args.out,mode);folder=args.out/'teachers'/mode;folder.mkdir(parents=True)
        p.link(args.out/'fixed/bags.npz',folder/'bags.npz')
        c.save(folder/'query.npz',query=c.load(args.out/'identities'/mode/'identity.npz')['identity_fit'])
        root,factory=t.teacher.R,t.teacher.make_teacher
        try:
            t.teacher.R=args.out/'fixed';t.teacher.make_teacher=t.teacher_model
            t.teacher.fit_teacher(folder,'current',10)
        finally:t.teacher.R,t.teacher.make_teacher=root,factory
        data=data_for(args.out,mode);model=initialize(123460,data)
        optimizer=torch.optim.AdamW(model.parameters(),lr=c.base.LR,weight_decay=c.base.WD,fused=True)
        rng=torch.Generator(device='cuda').manual_seed(123489);history=[];s.SPECS[mode]={}
        for epoch in range(1,17):
            model.train();order=torch.randperm(p.NF,generator=rng,device='cuda')
            for start in range(0,p.NF,c.base.BATCH):
                v=c.a.learning.terms(model,data,'fit',{},order[start:start+c.base.BATCH]);assert torch.isfinite(v[0])
                optimizer.zero_grad(set_to_none=True);v[0].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),c.base.GRAD_CLIP,error_if_nonfinite=True);optimizer.step()
            model.eval()
            with torch.no_grad():history.append({'epoch':epoch,**{sp:c.pop.numeric_terms(c.a.learning.terms(model,data,sp,{})) for sp in ('fit','tune')}})
            if epoch in (8,16):
                name=f'{mode}_e{epoch}_s123460';row=s.record(args,model,data,mode,123460,truth,history,epoch=epoch,name=name)
                row.update(identity_mode=mode,consistent_identity_consumers=True,teacher_epochs=10,
                    legacy_biological_embedding_consumed=False,duplicate_PPI_path=False,fixed_control_branch=True,
                    changed_components=['source_disjoint_64_112_identity','rebuilt_teacher','student','shared_similarity_identity'],
                    teacher_checkpoint_sha256=data['hashes']['teacher'],teacher_keys_sha256=data['hashes']['teacher_keys'])
                rows.append(row);c.write(args.out/'tune_records.json',rows)
        del model,data,optimizer;gc.collect();torch.cuda.empty_cache()
    p.freeze(args.out,rows)


def evaluate(args):p.evaluate(args)


def verify(args):
    d.b.guard();checked=set()
    for row in c.panel.read_json(args.out/'results.json'):
        mode=row['identity_mode'];folder=args.out/'identities'/mode;supervised,graph=LAYOUTS[mode]
        if mode not in checked:
            rr=c.load(folder/'ridge.npz');pred=torch.zeros((2057,64),device='cuda',dtype=torch.float64)+t.tensor(rr['intercept'])
            for name,values,mean,std in p.normalized_blocks(args.out):
                if name not in supervised:continue
                np.testing.assert_array_equal(mean,rr[name+'_mean']);np.testing.assert_array_equal(std,rr[name+'_std'])
                pred+=t.tensor(values).double()@t.tensor(rr[name+'_beta'])
            family=((pred.cpu().numpy()-rr['output_mean'])/rr['output_std']).astype(np.float32)
            pp=c.load(folder/'graph_pca.npz');raw=c.load(args.out/'inputs/source_blocks.npz');projection=torch.zeros((2057,112),device='cuda',dtype=torch.float64)
            for name in graph:
                block=raw[name].astype(np.float64);block/=np.maximum(np.linalg.norm(block,axis=1,keepdims=True),1e-8)*np.sqrt(len(graph))
                values=(block-pp[name+'_mean']).astype(np.float32);projection+=t.tensor(values).double()@t.tensor(pp[name+'_basis'])
            gi=((projection.cpu().numpy()-pp['output_mean'])/pp['output_std']).astype(np.float32)
            identity=np.concatenate([family,gi],1);saved=c.load(folder/'identity.npz')
            for sp,sl in d.SPLITS.items():np.testing.assert_array_equal(identity[sl],saved['identity_'+sp])
            tfolder=args.out/'teachers'/mode;bags=c.load(args.out/'fixed/bags.npz');q=t.tensor(saved['identity_fit'])
            model=t.teacher_model(210,176);model.load_state_dict(torch.load(tfolder/'teacher.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval()
            with torch.no_grad():keys=torch.cat([model(q[j:j+256],t.tensor(bags['bags'][j:j+256]),t.tensor(bags['masks'][j:j+256]))[0] for j in range(0,p.NF,256)])
            np.testing.assert_array_equal(keys.cpu().numpy(),c.load(tfolder/'keys.npz')['keys'])
            checked.add(mode);del raw,bags,model
        data=data_for(args.out,mode);model=initialize(row['seed'],data);arm=args.out/'arms'/row['arm']
        model.load_state_dict(torch.load(arm/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval();actual,_=c.pop.predict(model,data)
        for sp in d.SPLITS:
            for key,value in c.load(arm/(sp+'.npz')).items():np.testing.assert_array_equal(value,actual[sp][key])
        del data,model;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,
        'scope':'Fresh-process disjoint source blocks -> response ridge and graph PCA -> common176 -> teacher -> student FIT/TUNE/HOLD predictions.',
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})
    print('COHERENT_BRANCH_REPLAY_EXACT',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=('prepare','train','evaluate','verify'));parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();globals()[args.phase](args)

if __name__=='__main__':main()
