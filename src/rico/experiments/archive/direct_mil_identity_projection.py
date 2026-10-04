"""Test response-prediction PCA heads on the same clean graph/non-graph sources.

The target response decoder and donor values never change. The new identity is
PCA of FIT-ridge-predicted coefficients, using only FIT rows for every moment.
"""
from __future__ import annotations
import argparse, gc, os, shutil
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_identity_regularized as r

t,c,d,s=r.t,r.c,r.d,r.s
PARENT=r.PARENT.parent/'36355121351-1'
MODES={'predicted_pca64':64,'predicted_pca176':176}


def initialize(mode,data,seed):
    return r.initialize_student(seed,data) if MODES[mode]==64 else c.a.learning.initialize({'seed':seed},data)


def prepare(args):
    d.b.guard();args.out.mkdir(parents=True,exist_ok=False)
    assert c.panel.read_json(PARENT/'runner_verification.json')['maximum_absolute_error']==0.
    cloud=c.panel.read_json(PARENT/'cloud_results.ref.json');assert cloud['all_cloud_files_verified']
    shutil.copytree(PARENT/'inputs',args.out/'inputs')
    shutil.copytree(PARENT/'code',args.out/'code')
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'parent_viper':cloud['snapshot'],'variants':MODES,'source_contract_unchanged':True,
        'fixed':'Same typed graph neighbor profiles and non-graph blocks, identical feature standardization and ridge penalties; controls, donor values, response basis, student16 and teacher10',
        'change':'FIT ridge predicts all210 coefficients; FIT-only standardized prediction PCA replaces true-response-whitened64 target. One common vector supplies all three consumers.',
        'no_legacy_identity':True,'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,
        'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_prediction_freeze':False})


def projected_coefficients(out,fit):
    folder=out/'projection';folder.mkdir(exist_ok=True)
    blocks,names=r.raw_blocks(out,True)
    raw=np.concatenate(blocks,1).astype(np.float64)
    if fit:
        old=c.load(PARENT/'identities/linear_graph/ridge.npz')
        mean,std,penalty=old['mean'],old['std'],old['penalty']
        x=t.tensor((raw-mean)/std);p=t.tensor(penalty)
        y=t.tensor(c.load(r.R/'response_targets.npz')['rebuilt_fit'].astype(np.float64));ym=y.mean(0,keepdim=True)
        kernel=(x[:1427]/p)@x[:1427].T;kernel=.5*(kernel+kernel.T);kernel.diagonal().add_(1.)
        beta=((x[:1427].T@torch.cholesky_solve(y-ym,torch.linalg.cholesky(kernel)))/p[:,None]).cpu().numpy()
        c.save(folder/'ridge.npz',mean=mean,std=std,penalty=penalty,beta=beta,intercept=ym.cpu().numpy())
        del x,y,p,kernel;gc.collect();torch.cuda.empty_cache()
    state=c.load(folder/'ridge.npz')
    pred=(t.tensor((raw-state['mean'])/state['std'])@t.tensor(state['beta'])+t.tensor(state['intercept'])).cpu().numpy().astype(np.float32)
    return pred


def train(args):
    d.b.guard();pred=projected_coefficients(args.out,True)
    pca_folder=args.out/'projection'
    pc=d.m.pca_fit(pred,176,pca_folder/'pca176.npz',exact=True)
    axes=c.load(args.out/'inputs/features.npz')
    truth={sp:c.load(r.R/'labels'/(sp+'.npz'))['gene_delta'] for sp in ('fit','tune')}
    rows=[]
    for mode,width in MODES.items():
        folder=args.out/'identities'/mode;folder.mkdir(parents=True)
        z,mean,std=d.m.standard(pc[:,:width])
        c.save(folder/'normalization.npz',mean=mean,std=std)
        c.save(folder/'identity.npz',**{key:value for sp,sl in d.SPLITS.items() for key,value in
               [('identity_'+sp,z[sl]),('perts_'+sp,axes['names'][sl]),('hgnc_ids_'+sp,axes['hgnc_ids'][sl])]})
        torch.save({'kind':'linear_source_ridge_prediction_PCA','width':width,
                    'ridge_sha256':c.base.sha(pca_folder/'ridge.npz'),'pca_sha256':c.base.sha(pca_folder/'pca176.npz')},folder/'encoder.pt')
        tfolder=args.out/'teachers'/mode;tfolder.mkdir(parents=True)
        os.link(d.TEACHER/'bags.npz',tfolder/'bags.npz');c.save(tfolder/'query.npz',query=z[:1427])
        old=t.teacher.make_teacher
        try:
            if width==176:t.teacher.make_teacher=t.teacher_model
            t.teacher.fit_teacher(tfolder,'current',10)
        finally:t.teacher.make_teacher=old
        data=t.make_data(args.out,mode);s.SPECS[mode]={}
        model,history=r.train_student(data,123460) if width==64 else s.train(data,mode,123460)
        row=s.record(args,model,data,mode,123460,truth,history)
        row.update(consistent_identity_consumers=True,legacy_biological_Family64_consumed=False,
            changed_components=['clean_graph_nongraph_identity','FIT_ridge_predicted_coefficients_PCA'+str(width),'all_three_MIL_identity_consumers'],
            teacher_checkpoint_sha256=data['hashes']['teacher'],teacher_keys_sha256=data['hashes']['teacher_keys'])
        rows.append(row);c.write(args.out/'tune_records.json',rows)
        del model,data;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'tune_freeze.json',{'selected':max(rows,key=lambda v:v['tune_PD'])['variant'],
        'TUNE':{v['variant']:v['tune_PD'] for v in rows},'HOLD_truth_opened_for_new_arms':False,
        'prediction_hashes':{v['arm']:v['hold_prediction_sha256'] for v in rows}})


def verify(args):
    d.b.guard();pred=projected_coefficients(args.out,False)
    pc=d.m.apply_pca(pred,args.out/'projection/pca176.npz')
    for row in c.panel.read_json(args.out/'results.json'):
        mode=row['variant'];width=MODES[mode];folder=args.out/'identities'/mode
        norm=c.load(folder/'normalization.npz');z=((pc[:,:width]-norm['mean'])/norm['std']).astype(np.float32)
        saved=c.load(folder/'identity.npz')
        for sp,sl in d.SPLITS.items():np.testing.assert_array_equal(z[sl],saved['identity_'+sp])
        tfolder=args.out/'teachers'/mode
        tm=t.norm.teacher_model(210,width) if width==64 else t.teacher_model(210,width)
        tm.load_state_dict(torch.load(tfolder/'teacher.pt',map_location='cuda',weights_only=False)['state_dict']);tm.eval()
        bag=c.load(tfolder/'bags.npz');query=t.tensor(z[:1427])
        with torch.no_grad():keys=torch.cat([tm(query[i:i+256],t.tensor(bag['bags'][i:i+256]),t.tensor(bag['masks'][i:i+256]))[0] for i in range(0,1427,256)])
        np.testing.assert_array_equal(keys.cpu().numpy(),c.load(tfolder/'keys.npz')['keys'])
        data=t.make_data(args.out,mode);model=initialize(mode,data,row['seed']);arm=args.out/'arms'/row['arm']
        model.load_state_dict(torch.load(arm/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval()
        actual,_=c.pop.predict(model,data)
        for sp in d.SPLITS:
            for k,v in c.load(arm/(sp+'.npz')).items():np.testing.assert_array_equal(actual[sp][k],v)
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,'scope':'Source inputs through full coefficient projection, PCA identity, teacher keys and all student predictions',
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','train','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if args.phase=='evaluate':t.norm.evaluate(args)
    else:globals()[args.phase](args)
if __name__=='__main__':main()
