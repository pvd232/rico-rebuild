"""Matched short end-to-end fusion fine-tuning with fresh teacher keys.

The teacher weights and observed donor values stay frozen. Every epoch and
checkpoint refreshes FIT teacher keys from the current common identity.
"""
from __future__ import annotations
import argparse,gc,os,shutil
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_fusion_closeout as z

d,c,s,R,it=z.d,z.c,z.s,z.R,z.it
PARENT=d.EXP/'direct_mil_fusion_closeout/36357540521-1'
MODES={'heads_only':0.,'joint_fusion':1.e-5}
CHECKPOINTS=(2,4,8)


class StudentProjection(nn.Module):
    def __init__(self,out):
        super().__init__()
        rr=c.load(out/'inputs/ridge.npz');pp=c.load(out/'inputs/pca144.npz')
        rd={k:v.astype(np.float64) for k,v in rr.items()}
        pc={k:v.astype(np.float64) for k,v in pp.items()}
        b=rd['beta'][:-1];bias=rd['beta'][-1:]-rd['mean']/rd['std']@b
        matrix=(b/rd['std'].T/pc['std'])@pc['basis']/rd['family_std']
        offset=(((bias-pc['mean'])/pc['std']-pc['center'])@pc['basis']-rd['family_mean'])/rd['family_std']
        self.register_buffer('matrix',z.tensor(matrix));self.register_buffer('offset',z.tensor(offset))
    def forward(self,embedding,ppi):
        family=(embedding.double()@self.matrix+self.offset).float()
        return torch.cat((family,ppi),1)


def base_context(out):
    enc=z.encoder(out);projection=StudentProjection(out)
    tf=out/'teacher';teacher=it.teacher_model(210,176)
    teacher.load_state_dict(torch.load(tf/'teacher.pt',map_location='cuda',weights_only=False)['state_dict'])
    teacher.requires_grad_(False);teacher.eval()
    inputs=z.tokens(out);base=c.load(out/'inputs/shared_identity.npz');ppi=z.tensor(base['shared'][:,256:])
    bags=c.load(tf/'bags.npz')
    return enc,projection,teacher,inputs,ppi,bags,base


def current_data(out,enc,projection,teacher,inputs,ppi,bags,head):
    enc.eval();head.eval()
    with torch.no_grad():
        e=enc(inputs,[]);common=torch.cat((e,ppi),1);features=projection(e,ppi)
        keys=z.teacher_keys(teacher,features[:1427],bags)
        data=z.make_data(out)
        data.update(legacy=z.split(common),student_features=z.split(features),
                    similarity={sp:head(v) for sp,v in z.split(common).items()},keys=F.normalize(keys,dim=1))
    return data,common,features,keys


def parent_row():
    rows=c.panel.read_json(PARENT/'results.json')
    return max((v for v in rows if not v['diagnostic_only']),key=lambda v:v['tune_PD'])


def prepare(args):
    d.b.guard();args.out.mkdir(parents=True,exist_ok=False);(args.out/'code').mkdir()
    cloud=c.panel.read_json(PARENT/'cloud_results.ref.json');assert cloud['all_cloud_files_verified']
    assert c.panel.read_json(PARENT/'runner_verification.json')['maximum_absolute_error']==0.
    for name in ('inputs','teacher'):shutil.copytree(PARENT/name,args.out/name)
    row=parent_row()
    enc,proj,teacher,inputs,ppi,bags,base=base_context(args.out)
    h=torch.load(PARENT/'heads'/row['arm']/'head.pt',map_location='cuda',weights_only=False)
    head=z.SimilarityHead(h['ppi_scale']).cuda();head.load_state_dict(h['state_dict'])
    data,common,features,keys=current_data(args.out,enc,proj,teacher,inputs,ppi,bags,head)
    feature_error=float(abs(features.cpu().numpy()-base['student176']).max())
    assert feature_error<.01,feature_error
    model=c.a.learning.initialize({'seed':123460},data)
    model.load_state_dict(torch.load(PARENT/'arms'/row['arm']/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval()
    prediction,_=c.pop.predict(model,data)
    prediction_errors={}
    for sp in ('tune','hold'):
        old=c.load(PARENT/'arms'/row['arm']/(sp+'.npz'))
        prediction_errors[sp]=float(abs(old['gene_delta']-prediction[sp]['gene_delta']).max())
    assert max(prediction_errors.values())<.001,prediction_errors
    # The closed-form affine head remains differentiable. Compare its actual
    # autograd derivative with the independently composed source coefficients.
    probe=torch.randn(3,256,device='cuda',requires_grad=True)
    out=proj(probe,ppi[:3])[:,:144]
    upstream=torch.randn_like(out)
    (out*upstream).sum().backward()
    expected=(upstream.double()@proj.matrix.T).float()
    torch.testing.assert_close(probe.grad,expected,atol=0.,rtol=0.)
    c.write(args.out/'projection_checks.json',{'student_feature_max_error_vs_original_float32_pipeline':feature_error,
        'prediction_max_error_vs_parent':prediction_errors,'analytic_gradient_parity':True,
        'qualification':'Differentiable algebraically equivalent affine head evaluated infloat64; tiny float32 staging differences measured, not called byte-identical.'})
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'parent_viper':cloud['snapshot'],'TUNE_selected_parent':row['arm'],'parent_TUNE':row['tune_PD'],'parent_HOLD':row['step03_hold_PD'],
        'modes':MODES,'checkpoints':CHECKPOINTS,'student_and_metric_lr':1.e-4,'encoder_lr':1.e-5,'AdamW_state':'reset identically in both arms',
        'objective':'Current coefficient MSE +0.2 correlation loss + teacher cosine loss; metric cosine drift0.05; fusion representation drift0.1',
        'common_identity':'Learned fusion256 + same physicalPPI32; all consumer features regenerate from this version',
        'teacher_keys':'Refresh at every epoch and every evaluated checkpoint; final saved keys derive from final identity and frozen privileged teacher',
        'no_teacher_weight_update':True,'no_value_head':True,
        'fixed':'Source content, PPI32, response basis/values/decoder, controls/ctrl19/gene shift, scorer, and teacher weights',
        'source_identifier_corrections_pending':True,'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,
        'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_prediction_freeze':False})


def train(args):
    d.b.guard();truth={sp:c.load(R/'labels'/(sp+'.npz'))['gene_delta'] for sp in ('fit','tune')}
    root=parent_row();rows=[]
    for mode,encoder_lr in MODES.items():
        enc,proj,teacher,inputs,ppi,bags,base=base_context(args.out)
        h=torch.load(PARENT/'heads'/root['arm']/'head.pt',map_location='cuda',weights_only=False)
        head=z.SimilarityHead(h['ppi_scale']).cuda();head.load_state_dict(h['state_dict'])
        data,_,_,_=current_data(args.out,enc,proj,teacher,inputs,ppi,bags,head)
        model=c.a.learning.initialize({'seed':123460},data)
        model.load_state_dict(torch.load(PARENT/'arms'/root['arm']/'model.pt',map_location='cuda',weights_only=False)['state_dict'])
        enc.requires_grad_(encoder_lr>0.)
        groups=[{'params':list(model.parameters())+list(head.parameters()),'lr':1.e-4}]
        if encoder_lr:groups.append({'params':list(enc.parameters()),'lr':encoder_lr})
        optimizer=torch.optim.AdamW(groups,weight_decay=c.base.WD,fused=True)
        parameters=[p for g in groups for p in g['params']]
        rng=torch.Generator(device='cuda').manual_seed(123489)
        initial=z.tensor(base['shared'][:1427,:256]);history=[];gradient_encoder=False;gradient_metric=False
        for epoch in range(1,9):
            data,_,_,_=current_data(args.out,enc,proj,teacher,inputs,ppi,bags,head)
            # Teacher keys are held fixed within this epoch, then regenerated.
            keys=data['keys'];model.train();head.train();enc.train()
            order=torch.randperm(1427,generator=rng,device='cuda')
            for start in range(0,1427,c.base.BATCH):
                ix=order[start:start+c.base.BATCH]
                e=enc([v[:1427] for v in inputs],[])
                common=torch.cat((e,ppi[:1427]),1);features=proj(e,ppi[:1427])
                data['student_features']['fit']=features
                data['legacy']['fit']=common
                data['similarity']['fit']=head(common);data['keys']=keys
                values=c.a.learning.terms(model,data,'fit',{},ix)
                anchor=(1-F.cosine_similarity(data['similarity']['fit'][ix],F.normalize(head.base(common[ix]),dim=1),dim=1)).mean()
                drift=(e-initial).square().sum(1).mean()
                loss=values[0]+.05*anchor+.1*drift
                assert torch.isfinite(loss)
                optimizer.zero_grad(set_to_none=True);loss.backward()
                gradient_metric|=float(head.metric.weight.grad.norm())>0.
                if encoder_lr:gradient_encoder|=any(p.grad is not None and float(p.grad.norm())>0. for p in enc.parameters())
                torch.nn.utils.clip_grad_norm_(parameters,c.base.GRAD_CLIP,error_if_nonfinite=True);optimizer.step()
            data,common,features,keys=current_data(args.out,enc,proj,teacher,inputs,ppi,bags,head)
            model.eval()
            with torch.no_grad():
                row={'epoch':epoch,'fusion_drift':float((common[:1427,:256]-initial).square().sum(1).mean()),
                     **{sp:c.pop.numeric_terms(c.a.learning.terms(model,data,sp,{})) for sp in ('fit','tune')}}
                history.append(row)
            if epoch in CHECKPOINTS:
                name=f'{mode}_e{epoch}_s123460';folder=args.out/'models'/name;folder.mkdir(parents=True)
                torch.save({'state_dict':{k:v.detach().cpu() for k,v in enc.state_dict().items()}},folder/'fusion.pt')
                torch.save({'state_dict':{k:v.detach().cpu() for k,v in head.state_dict().items()},'ppi_scale':head.ppi_scale},folder/'head.pt')
                c.save(folder/'identity.npz',shared=common.cpu().numpy(),student176=features.cpu().numpy(),names=base['names'])
                c.save(folder/'keys.npz',keys=keys.cpu().numpy())
                data['hashes'].update(shared_identity=c.base.sha(folder/'identity.npz'),fusion_checkpoint=c.base.sha(folder/'fusion.pt'),
                    similarity_head=c.base.sha(folder/'head.pt'),teacher_keys=c.base.sha(folder/'keys.npz'))
                s.SPECS[mode]={}
                rr=s.record(args,model,data,mode,123460,truth,history,epoch=16+epoch,name=name)
                rr.update(changed_components=['shared_fusion_finetuning'] if encoder_lr else ['matched_head_student_finetuning'],
                    shared_identity_all_consumers=True,diagnostic_only=False,fusion_encoder_finetuned=bool(encoder_lr),
                    source_identifier_corrections_pending=True,teacher_weights_frozen=True,teacher_keys_refreshed=True,
                    teacher_checkpoint_sha256=data['hashes']['teacher'],teacher_keys_sha256=data['hashes']['teacher_keys'],
                    similarity_head_sha256=data['hashes']['similarity_head'],metric_gradient_nonzero=gradient_metric,
                    encoder_gradient_nonzero=gradient_encoder,additional_epochs=epoch)
                rows.append(rr);c.write(args.out/'tune_records.json',rows)
        assert gradient_metric and (gradient_encoder or encoder_lr==0.)
        del enc,proj,teacher,head,model,data,inputs,bags,optimizer;gc.collect();torch.cuda.empty_cache()
    winner=max(rows,key=lambda v:v['tune_PD'])
    c.write(args.out/'tune_freeze.json',{'selected':winner['arm'],'TUNE':{v['arm']:v['tune_PD'] for v in rows},
        'HOLD_truth_opened_for_new_arms':False,'prediction_hashes':{v['arm']:v['hold_prediction_sha256'] for v in rows}})


def verify(args):
    d.b.guard()
    for row in c.panel.read_json(args.out/'results.json'):
        folder=args.out/'models'/row['arm']
        enc,proj,teacher,inputs,ppi,bags,base=base_context(args.out)
        enc.load_state_dict(torch.load(folder/'fusion.pt',map_location='cuda',weights_only=False)['state_dict'])
        h=torch.load(folder/'head.pt',map_location='cuda',weights_only=False)
        head=z.SimilarityHead(h['ppi_scale']).cuda();head.load_state_dict(h['state_dict'])
        data,common,features,keys=current_data(args.out,enc,proj,teacher,inputs,ppi,bags,head)
        saved=c.load(folder/'identity.npz')
        np.testing.assert_array_equal(common.cpu().numpy(),saved['shared'])
        np.testing.assert_array_equal(features.cpu().numpy(),saved['student176'])
        np.testing.assert_array_equal(keys.cpu().numpy(),c.load(folder/'keys.npz')['keys'])
        model=c.a.learning.initialize({'seed':123460},data);arm=args.out/'arms'/row['arm']
        model.load_state_dict(torch.load(arm/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval()
        actual,_=c.pop.predict(model,data)
        for sp in d.SPLITS:
            for k,v in c.load(arm/(sp+'.npz')).items():np.testing.assert_array_equal(actual[sp][k],v)
        del enc,proj,teacher,head,model,data,inputs,bags;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'scope':'Raw pinned tokens -> fine-tuned fusion -> all three common identity consumers -> regenerated teacher keys and MIL predictions'})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','train','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if args.phase=='evaluate':it.norm.evaluate(args)
    else:globals()[args.phase](args)
if __name__=='__main__':main()
