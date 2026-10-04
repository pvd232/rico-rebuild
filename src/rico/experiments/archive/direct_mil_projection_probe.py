"""Matched fixed/learned/no-ridge projection with direct cosine retrieval.

All prediction-path encoders are jointly trained on FIT. The privileged
teacher weights are frozen after FIT fitting; its keys refresh from the same
current176 identity at every epoch and checkpoint. No old Family64 is used.
"""
from __future__ import annotations
import argparse,gc,os,shutil,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_fusion_closeout as z
from rico.experiments.archive import direct_mil_fusion_joint as j
c,d,s,R,it=z.c,z.d,z.s,z.R,z.it
PARENT=j.PARENT
MODES=('fixed','unfrozen','nonlinear')
VIEWS=(144,176)
CHECKPOINTS=(8,16)


class Projection(nn.Module):
    def __init__(self,out,mode):
        super().__init__();self.mode=mode
        initial=z.tensor(c.load(out/'inputs/shared_identity.npz')['shared']).double()
        self.register_buffer('mean',initial[:1427].mean(0,keepdim=True))
        self.register_buffer('std',initial[:1427].std(0,unbiased=False,keepdim=True).clamp_min(1e-4))
        self.dropout=nn.Dropout(.1)
        if mode in ('fixed','unfrozen'):
            old=j.StudentProjection(out)
            matrix=torch.zeros(288,176,dtype=torch.float64,device='cuda')
            matrix[:256,:144]=old.matrix;matrix[256:,144:]=torch.eye(32,device='cuda')
            offset=torch.zeros(1,176,dtype=torch.float64,device='cuda');offset[:,:144]=old.offset
            self.map=nn.Linear(288,176,device='cuda',dtype=torch.float64)
            with torch.no_grad():
                self.map.weight.copy_((self.std.T*matrix).T)
                self.map.bias.copy_((self.mean@matrix+offset).squeeze(0))
            self.map.requires_grad_(mode=='unfrozen')
        else:
            # No ridge/PCA matrices are read or used by this projection.
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(123477)
                self.map=nn.Sequential(nn.Linear(288,128),nn.GELU(),nn.Linear(128,176)).cuda()
            with torch.no_grad():
                v=self.map(((initial[:1427]-self.mean)/self.std).float())
            self.register_buffer('output_mean',v.mean(0,keepdim=True))
            self.register_buffer('output_std',v.std(0,unbiased=False,keepdim=True).clamp_min(1e-4))
    def forward(self,common,augment=False):
        x=(common.double()-self.mean)/self.std
        if augment:x=self.dropout(x)
        if self.mode=='nonlinear':return (self.map(x.float())-self.output_mean)/self.output_std
        return self.map(x).float()


def teacher_folder(out,mode):
    return out/('teacher_nonlinear' if mode=='nonlinear' else 'teacher')


def context(out,mode):
    enc=z.encoder(out);projection=Projection(out,mode)
    teacher=it.teacher_model(210,176);tf=teacher_folder(out,mode)
    teacher.load_state_dict(torch.load(tf/'teacher.pt',map_location='cuda',weights_only=False)['state_dict'])
    teacher.requires_grad_(False);teacher.eval()
    inputs=z.tokens(out);base=c.load(out/'inputs/shared_identity.npz')
    ppi=z.tensor(base['shared'][:,256:]);bags=c.load(tf/'bags.npz')
    return enc,projection,teacher,inputs,ppi,bags


def current_data(out,mode,ctx,view):
    enc,proj,teacher,inputs,ppi,bags=ctx;enc.eval();proj.eval()
    with torch.no_grad():
        common=torch.cat((enc(inputs,[]),ppi),1);features=proj(common)
        keys=z.teacher_keys(teacher,features[:1427],bags)
        data=z.make_data(out)
        data.update(legacy=z.split(features),student_features=z.split(features),
            similarity=z.split(features[:,:view]),keys=F.normalize(keys,dim=1))
        tf=teacher_folder(out,mode)
        data['hashes'].update(teacher=c.base.sha(tf/'teacher.pt'),teacher_bags=c.base.sha(tf/'bags.npz'))
    return data,features,keys


def prepare(args):
    z.prepare(args)  # Exact0.588050 replay and source->feature parity, before any change.
    shutil.move(args.out/'protocol.json',args.out/'inherited_fusion_protocol.json')
    cloud=c.panel.read_json(PARENT/'cloud_results.ref.json')
    assert cloud['all_cloud_files_verified'] and cloud['snapshot']['revision']=='d05d22f2d6d64486b8bfcf0996d229236ac995fe29624188133120e0157f7ea8'
    shutil.copytree(PARENT/'teacher',args.out/'teacher')
    base=c.load(args.out/'inputs/shared_identity.npz');common=z.tensor(base['shared'])
    fixed=Projection(args.out,'fixed').eval();unfrozen=Projection(args.out,'unfrozen').eval()
    with torch.no_grad():a=fixed(common);b=unfrozen(common)
    torch.testing.assert_close(a,b,atol=0,rtol=0)
    error=float(abs(a.cpu().numpy()-base['student176']).max());assert error<1e-3,error
    # Gradients must reach the source through both fixed and trainable maps.
    checks={}
    for mode,p in [('fixed',fixed),('unfrozen',unfrozen)]:
        v=common[:5].clone().requires_grad_(True);p(v).square().mean().backward()
        assert float(v.grad.norm())>0
        checks[mode]={'source_gradient_nonzero':True,'projection_gradient_nonzero':any(q.grad is not None and float(q.grad.norm())>0 for q in p.parameters())}
    assert not checks['fixed']['projection_gradient_nonzero'] and checks['unfrozen']['projection_gradient_nonzero']
    c.write(args.out/'implementation_checks.json',{'fixed_vs_unfrozen_initial_max_error':0.,'projection_vs_original_float32_max_error':error,'gradient_checks':checks})
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'root_viper':cloud['snapshot'],'modes':MODES,'cosine_views':VIEWS,'selection':'TUNE selects plain cosine view before fitting; report8/16 checkpoints of every arm',
        'projection':'Shared fusion256+physicalPPI32 ->176; fixed affine, identical trainable affine, or fresh288->128->176 GELU with FIT-only initial normalization',
        'source_encoder':'Exact pretrained no-AlphaGenome fusion; jointly optimized in all three arms',
        'teacher':'FIT raw210 common-identity teacher; fixed weights, keys refreshed every epoch/checkpoint; nonlinear needs its own10epoch FIT conditioning fit',
        'no_ridge_arm':'Nonlinear biological projection and its teacher/similarity consume no response-ridge/PCA matrices; frozen source GO/ESM/PPI preprocessors and response/control contracts remain',
        'regularization':{'input_coordinate_dropout':.1,'symmetric_donor_KL_weight':.05,'weight_decay':.001,'gradient_clip':c.base.GRAD_CLIP},
        'objective':'Mean of two current MIL losses, plus0.05 symmetric donor KL; core coefficient MSE1,corr0.2,teacher cosine1',
        'learning_rates':{'encoder':.00003,'student_and_projection':.0003},'student_seed':123460,'checkpoints':CHECKPOINTS,
        'scorer':{'temperature':.2,'biological_weight':4.,'FIT_donors':1427,'FIT_self_excluded':True,'similarity':'plain cosine of selected144/176 projection view'},
        'fixed':['raw source content/coverage','response basis','FIT values/targets','decoder','cluster control predictor','ctrl19/control20','gene shift'],
        'source_identifier_corrections_pending':True,'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,
        'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_prediction_freeze':False})
    print('PROJECTION_IMPLEMENTATION_CHECKS',checks,'max_rounding',error,flush=True)


def core_terms(model,data,idx):
    q,b,bfit=c.a.learning.frozen.representations(model,data,'fit',idx)
    logits=F.normalize(q,dim=1)@data['keys'].T/.2+4*(F.normalize(b,dim=1)@F.normalize(bfit,dim=1).T)
    logits=logits.clone();logits[torch.arange(len(idx),device='cuda'),idx]=-torch.inf
    weights=torch.softmax(logits,1);pred=weights@data['memory'];target=data['targets']['fit'][idx]
    mse=F.mse_loss(pred,target);corr=1-c.base.rowcorr_t(pred,target).mean()
    identity=1-F.cosine_similarity(q,data['keys'][idx],dim=1).mean()
    return mse+.2*corr+identity,weights


def record(args,mode,ctx,student,view,truth,history,epoch,rows,reused=False):
    data,features,keys=current_data(args.out,mode,ctx,view);student.eval()
    name=f'{mode}_cos{view}_e{epoch}_s123460'+('_frozen_student' if reused else '')
    folder=args.out/'models'/name;folder.mkdir(parents=True)
    enc,proj,_,_,_,_=ctx
    for label,model in [('fusion',enc),('projection',proj)]:torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()}},folder/(label+'.pt'))
    c.save(folder/'identity.npz',identity=features.cpu().numpy())
    c.save(folder/'keys.npz',keys=keys.cpu().numpy())
    data['hashes'].update(fusion_checkpoint=c.base.sha(folder/'fusion.pt'),projection_checkpoint=c.base.sha(folder/'projection.pt'),
                         biological_identity=c.base.sha(folder/'identity.npz'),teacher_keys=c.base.sha(folder/'keys.npz'))
    s.SPECS[mode]={};r=s.record(args,student,data,mode,123460,truth,history,epoch=epoch,name=name,reused=reused)
    r.update(projection_mode=mode,cosine_view=view,changed_components=['plain_cosine_on_shared_projection'] if reused else ['joint_source_encoder_training','projection.'+mode,'plain_cosine_on_shared_projection','student_retrained','matched_dropout_consistency'],
        diagnostic_only=reused,shared_identity_all_consumers=True,legacy_Family64_consumed=False,
        fusion_encoder_finetuned=not reused,projection_trainable=mode!='fixed',teacher_weights_frozen_during_joint=True,
        teacher_keys_refreshed=True,teacher_checkpoint_sha256=data['hashes']['teacher'],teacher_keys_sha256=data['hashes']['teacher_keys'],
        projection_checkpoint_sha256=data['hashes']['projection_checkpoint'],source_identifier_corrections_pending=True,
        biological_projection_reads_ridge=mode!='nonlinear',teacher_refit_for_initial_projection=mode=='nonlinear')
    rows.append(r);c.write(args.out/'tune_records.json',rows)
    return r


def train(args):
    d.b.guard();truth={sp:c.load(R/'labels'/(sp+'.npz'))['gene_delta'] for sp in ('fit','tune')};rows=[]
    ctx=context(args.out,'fixed');data,_,_=current_data(args.out,'fixed',ctx,176)
    student=c.a.learning.initialize({'seed':123460},data)
    student.load_state_dict(torch.load(PARENT/'arms/shared_fixed_s123460/model.pt',map_location='cuda',weights_only=False)['state_dict'])
    for view in VIEWS:record(args,'fixed',ctx,student,view,truth,[],16,rows,reused=True)
    view=max(rows,key=lambda r:r['tune_PD'])['cosine_view']
    c.write(args.out/'cosine_selection.json',{'selected_view':view,'TUNE':{r['arm']:r['tune_PD'] for r in rows},'HOLD_truth_opened':False})
    del ctx,data,student;gc.collect();torch.cuda.empty_cache()
    for mode in MODES:
        if mode=='nonlinear':
            enc=z.encoder(args.out);proj=Projection(args.out,mode).eval();base=c.load(args.out/'inputs/shared_identity.npz')
            with torch.no_grad():initial=proj(z.tensor(base['shared'])).cpu().numpy()
            tf=teacher_folder(args.out,mode);tf.mkdir();os.link(args.out/'teacher/bags.npz',tf/'bags.npz');c.save(tf/'query.npz',query=initial[:1427])
            factory=it.teacher.make_teacher
            try:
                it.teacher.make_teacher=it.teacher_model;it.teacher.fit_teacher(tf,'current',10)
            finally:it.teacher.make_teacher=factory
            del enc,proj;gc.collect();torch.cuda.empty_cache()
        ctx=context(args.out,mode);enc,proj,teacher,inputs,ppi,bags=ctx
        data,_,_=current_data(args.out,mode,ctx,view);student=c.a.learning.initialize({'seed':123460},data)
        student.eval()
        with torch.no_grad():
            ix=torch.arange(13,device='cuda')
            own,weights=core_terms(student,data,ix)
            canonical=c.a.learning.terms(student,data,'fit',{},ix)[0]
            torch.testing.assert_close(own,canonical,atol=0.,rtol=0.)
            assert torch.count_nonzero(weights[torch.arange(13,device='cuda'),ix])==0
        print('PROJECTION_CORE_LOSS_PARITY',mode,float(own-canonical),flush=True)
        groups=[{'params':list(enc.parameters()),'lr':.00003},{'params':list(student.parameters())+[p for p in proj.parameters() if p.requires_grad],'lr':.0003}]
        parameters=[p for g in groups for p in g['params']]
        opt=torch.optim.AdamW(groups,weight_decay=.001,fused=True)
        rng=torch.Generator(device='cuda').manual_seed(123489);c.base.seed_all(123480)
        history=[];encoder_grad=False;projection_grad=False;start=time.time()
        for epoch in range(1,17):
            data,_,_=current_data(args.out,mode,ctx,view);enc.train();proj.train();student.train()
            order=torch.randperm(1427,generator=rng,device='cuda');running=0.
            for st in range(0,1427,c.base.BATCH):
                ix=order[st:st+c.base.BATCH];common=torch.cat((enc([v[:1427] for v in inputs],[]),ppi[:1427]),1)
                passes=[]
                for _ in range(2):
                    features=proj(common,augment=True)
                    data['student_features']['fit']=features;data['legacy']['fit']=features;data['similarity']['fit']=features[:,:view]
                    passes.append(core_terms(student,data,ix))
                p1,p2=passes[0][1],passes[1][1]
                consistency=.5*((p1-p2)*(p1.clamp_min(1e-9).log()-p2.clamp_min(1e-9).log())).sum(1).mean()
                loss=.5*(passes[0][0]+passes[1][0])+.05*consistency;assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True);loss.backward()
                encoder_grad|=any(p.grad is not None and float(p.grad.norm())>0 for p in enc.parameters())
                projection_grad|=any(p.grad is not None and float(p.grad.norm())>0 for p in proj.parameters())
                torch.nn.utils.clip_grad_norm_(parameters,c.base.GRAD_CLIP,error_if_nonfinite=True);opt.step()
                running+=float(consistency.detach())*len(ix)
            data,_,_=current_data(args.out,mode,ctx,view);student.eval()
            with torch.no_grad():
                metrics={sp:c.pop.numeric_terms(c.a.learning.terms(student,data,sp,{})) for sp in ('fit','tune')}
            row={'epoch':epoch,**metrics,'FIT_symmetric_donor_KL':running/1427,'seconds':time.time()-start};history.append(row)
            if epoch==1 or epoch%4==0:print('PROJECTION_TRAIN',mode,row,flush=True)
            if epoch in CHECKPOINTS:
                r=record(args,mode,ctx,student,view,truth,history,epoch,rows)
                r.update(encoder_gradient_nonzero=encoder_grad,projection_gradient_nonzero=projection_grad)
                c.write(args.out/'tune_records.json',rows)
        assert encoder_grad and (projection_grad or mode=='fixed')
        del ctx,enc,proj,teacher,inputs,ppi,bags,data,student,opt,parameters,groups;gc.collect();torch.cuda.empty_cache()
    eligible=[r for r in rows if not r['diagnostic_only']];best=max(eligible,key=lambda r:r['tune_PD'])
    c.write(args.out/'tune_freeze.json',{'selected':best['arm'],'TUNE':{r['arm']:r['tune_PD'] for r in rows},
        'HOLD_truth_opened_for_new_arms':False,'prediction_hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows}})


def verify(args):
    d.b.guard()
    for r in c.panel.read_json(args.out/'results.json'):
        ctx=context(args.out,r['projection_mode']);enc,proj,*_=ctx;folder=args.out/'models'/r['arm']
        enc.load_state_dict(torch.load(folder/'fusion.pt',map_location='cuda',weights_only=False)['state_dict'])
        proj.load_state_dict(torch.load(folder/'projection.pt',map_location='cuda',weights_only=False)['state_dict'])
        data,features,keys=current_data(args.out,r['projection_mode'],ctx,r['cosine_view'])
        np.testing.assert_array_equal(features.cpu().numpy(),c.load(folder/'identity.npz')['identity'])
        np.testing.assert_array_equal(keys.cpu().numpy(),c.load(folder/'keys.npz')['keys'])
        student=c.a.learning.initialize({'seed':123460},data);arm=args.out/'arms'/r['arm']
        student.load_state_dict(torch.load(arm/'model.pt',map_location='cuda',weights_only=False)['state_dict']);student.eval()
        actual,_=c.pop.predict(student,data)
        for sp in d.SPLITS:
            for k,v in c.load(arm/(sp+'.npz')).items():np.testing.assert_array_equal(actual[sp][k],v)
        del ctx,enc,proj,data,student;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'scope':'Source tokens -> trained fusion -> learned projection -> refreshed teacher keys and plain cosine -> all FIT/TUNE/HOLD predictions'})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','train','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if args.phase=='evaluate':it.norm.evaluate(args)
    else:globals()[args.phase](args)
if __name__=='__main__':main()
