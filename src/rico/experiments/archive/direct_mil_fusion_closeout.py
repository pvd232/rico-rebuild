"""Close the learned-fusion identity contract without discarding its support.

Shared identity = original learned fusion256 + original physical interaction32.
The student's existing FIT-ridge/PCA144 head preserves its176-D input. Teacher
conditioning uses that same176-D head; similarity sees the shared288 identity.
No old Family64 is used outside the explicit immutable baseline diagnostic.
"""
from __future__ import annotations
import argparse, gc, os, shutil, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_clean_fusion as f
from rico.experiments.archive import direct_mil_identity_train as it

d,c,s,R=f.d,f.c,f.s,f.R
PARENT=d.EXP/'direct_mil_dedup/36347746162-1'
DESCRIPTOR=PARENT/'descriptors/fusion_no_ag'
REV='09fb7ea6cce762c44bd0038aa3e6ec48ec4d99aa39b46ce74bdbf74f5d572185'
MODES=('shared_fixed','shared_metric','shared_neighbor_metric')
SCALES=(0.,.5,1.)


def tensor(x):return torch.as_tensor(x,device='cuda')
def split(x):return {sp:x[sl] for sp,sl in d.SPLITS.items()}


class SimilarityHead(nn.Module):
    def __init__(self,ppi_scale):
        super().__init__();self.ppi_scale=ppi_scale
        self.metric=nn.Linear(288,288,bias=False)
        with torch.no_grad():self.metric.weight.copy_(torch.eye(288))
    def base(self,b):
        return torch.cat((F.normalize(b[:,:256],dim=1),self.ppi_scale*F.normalize(b[:,256:],dim=1)),1)
    def forward(self,b):return F.normalize(self.metric(self.base(b)),dim=1)


def encoder(out):
    ck=torch.load(out/'inputs/fusion.pt',map_location='cuda',weights_only=False)
    model=f.CleanFusion(ck['structured_dims'],ck['alpha_dims']).cuda()
    model.load_state_dict(ck['state_dict']);model.eval()
    return model


def tokens(out):
    z=c.load(out/'inputs/tokens.npz')
    return [tensor(z['token'+str(i)]) for i in range(4)]


def project_numpy(embedding,out):
    rr=c.load(out/'inputs/ridge.npz');pc=c.load(out/'inputs/pca144.npz')
    standardized=(embedding-rr['mean'])/rr['std']
    aug=np.concatenate((standardized,np.ones((len(embedding),1),np.float32)),1)
    coeff=(aug@rr['beta']).astype(np.float32)
    family=((((coeff-pc['mean'])/pc['std'])-pc['center'])@pc['basis']).astype(np.float32)
    family=((family-rr['family_mean'])/rr['family_std']).astype(np.float32)
    return family


def teacher_keys(model,query,bags):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(query[i:i+256],tensor(bags['bags'][i:i+256]),tensor(bags['masks'][i:i+256]))[0]
                          for i in range(0,len(query),256)])


def make_data(out,head=None,legacy_teacher=False):
    inp=c.load(out/'inputs/shared_identity.npz');response=c.load(R/'response_targets.npz')
    b=split(tensor(inp['shared']));student=split(tensor(inp['student176']))
    kp=(d.TEACHER if legacy_teacher else out/'teacher')/'keys.npz'
    data={'device':torch.device('cuda'),'legacy':b,'student_features':student,
          'similarity':{sp:head(v) for sp,v in b.items()} if head is not None else b,
          'perts':{sp:inp['names'][sl] for sp,sl in d.SPLITS.items()},
          'keys':F.normalize(tensor(c.load(kp)['keys']),dim=1),
          'memory':tensor(response['rebuilt_fit']),'targets':{sp:tensor(response['rebuilt_'+sp]) for sp in ('fit','tune')},
          'teacher_tune':None,'decoder':c.load(R/'models/decoder.npz')['decoder'],'shifts':c.load(R/'models/shifts.npz'),
          'hashes':{'shared_identity':c.base.sha(out/'inputs/shared_identity.npz'),'fusion_checkpoint':c.base.sha(out/'inputs/fusion.pt'),
                    'source_tokens':c.base.sha(out/'inputs/tokens.npz'),'teacher_keys':c.base.sha(kp),
                    'teacher':c.base.sha(kp.parent/'teacher.pt'),'student_projection_ridge':c.base.sha(out/'inputs/ridge.npz'),
                    'student_projection_PCA':c.base.sha(out/'inputs/pca144.npz'),
                    'response_targets':c.base.sha(R/'response_targets.npz'),'decoder':c.base.sha(R/'models/decoder.npz'),
                    'shifts':c.base.sha(R/'models/shifts.npz')}}
    return data


def prepare(args):
    d.b.guard();args.out.mkdir(parents=True,exist_ok=False);(args.out/'code').mkdir()
    cloud=c.panel.read_json(PARENT/'cloud_results.ref.json');assert cloud['all_cloud_files_verified'] and cloud['snapshot']['revision']==REV
    old=next(v for v in c.panel.read_json(PARENT/'results.json') if v['variant']=='fusion_no_ag')
    assert c.base.sha(DESCRIPTOR/'fusion.pt')==old['fusion_checkpoint_sha256']
    assert c.base.sha(DESCRIPTOR/'descriptor.npz')==old['input_artifact_hashes']['student_descriptor']
    src=PARENT/'arms/fusion_no_ag_s123460';assert c.base.sha(src/'model.pt')==old['checkpoint_sha256']
    data=d.arm_data(DESCRIPTOR);model=c.a.learning.initialize({'seed':123460},data)
    model.load_state_dict(torch.load(src/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval()
    predictions,_=c.pop.predict(model,data)
    for sp in d.SPLITS:
        for k,v in c.load(src/(sp+'.npz')).items():np.testing.assert_array_equal(predictions[sp][k],v)
    c.write(args.out/'baseline_replay.json',{'verified':True,'maximum_absolute_error':0.,'TUNE_PD':old['tune_PD'],'HOLD_PD':old['step03_hold_PD'],
        'checkpoint_sha256':old['checkpoint_sha256'],'hold_prediction_sha256':old['hold_prediction_sha256'],'source_viper':cloud['snapshot']})
    inp=args.out/'inputs';inp.mkdir()
    for name in ('fusion.pt','ridge.npz','pca144.npz'):
        shutil.copyfile(DESCRIPTOR/name,inp/name)
    st,al,names=f.inputs(False);assert len(st)==4 and not al
    c.save(inp/'tokens.npz',**{'token'+str(i):v.cpu().numpy() for i,v in enumerate(st)})
    enc=encoder(args.out)
    with torch.no_grad():embedded=enc(st,al).cpu().numpy()
    np.testing.assert_array_equal(embedded,c.load(DESCRIPTOR/'blocks.npz')['unique_source_fusion256'])
    olddesc=c.load(DESCRIPTOR/'descriptor.npz')
    family=project_numpy(embedded,args.out)
    for sp,sl in d.SPLITS.items():np.testing.assert_array_equal(family[sl],olddesc['family_'+sp])
    append=np.concatenate([olddesc['interaction_'+sp] for sp in d.SPLITS])
    c.save(inp/'shared_identity.npz',shared=np.concatenate((embedded,append),1),
           student176=np.concatenate((family,append),1),names=names)
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'root_viper':cloud['snapshot'],'reference_TUNE':old['tune_PD'],'reference_HOLD':old['step03_hold_PD'],
        'common_identity':'Exact learned fusion256 + existing physical interaction32; student FIT ridge/PCA144 plus append32 is an explicit head',
        'source_ownership':['GO256 once in fusion','ESMC256 once in fusion','HGNC_RNA64 once in fusion','Reactome_RNA147 once in fusion','Physical PPI only in append32'],
        'support':'Retain original GO vocabulary and12360-column PPI source support; no target-only/top20 graph replacement',
        'teacher':'FIT raw210 bags10epochs; conditioning consumes exact student176 head from shared identity; no old Family64',
        'screen':'Three frozen-student similarity block scales0,0.5,1 with archived teacher are diagnostic only; TUNE picks scale before shared teacher training',
        'arms':MODES,'student_epochs':16,'similarity_head':'Linear288->288 initialized identity; same query/donor map; both blocks normalized before metric',
        'loss':'Coefficient MSE1 + coefficient correlation0.2 + student teacher cosine1; learned metric has cosine drift anchor0.05; neighbor arm additionally0.05 FIT response-neighbor KL',
        'neighbor_target':'FIT gene_delta cosine top96, target temperature0.2, metric temperature0.1; excludes self',
        'joint_followup':'Only after the head screen: short gradient-based fusion fine-tuning, refreshing affected teacher keys before final freeze',
        'fixed':['controls and ctrl19/control20','gene shift','response basis','FIT donor values and targets','decoder','inference and training T0.2/weight4'],
        'source_qualification':'Exact pinned0.588050 source contract in this comparison; known later global identifier corrections are isolated follow-up requirements, not silently folded into the root',
        'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_prediction_freeze':False})
    print('FUSION_CLOSEOUT_BASELINE_EXACT',old['tune_PD'],old['step03_hold_PD'],flush=True)


def neighbor_targets(truth):
    fit=F.normalize(tensor(truth['fit']),dim=1);result={}
    for sp in ('fit','tune'):
        query=F.normalize(tensor(truth[sp]),dim=1);score=query@fit.T
        if sp=='fit':score.fill_diagonal_(-1e9)
        values,idx=score.topk(96,1)
        target=torch.zeros_like(score).scatter_(1,idx,torch.softmax(values/.2,1))
        result[sp]=target
    return result


def metric_terms(head,b,targets,idx=None):
    zfit=head(b['fit']);z=zfit if idx is None else zfit[idx]
    logits=z@zfit.T/.1
    ids=torch.arange(len(z),device='cuda') if idx is None else idx
    logits=logits.clone();logits[torch.arange(len(z),device='cuda'),ids]=-1e9
    target=targets['fit'] if idx is None else targets['fit'][idx]
    kl=F.kl_div(F.log_softmax(logits,1),target,reduction='batchmean')
    source=b['fit'] if idx is None else b['fit'][idx]
    anchor_base=head.base(source)
    if hasattr(head,'anchor_metric'):
        anchor_base=F.linear(anchor_base,head.anchor_metric)
    anchor=(1-F.cosine_similarity(z,F.normalize(anchor_base,dim=1),dim=1)).mean()
    return kl,anchor


def train_student(out,mode,scale,truth,seed=123460):
    head=SimilarityHead(scale).cuda()
    head.requires_grad_(mode!='shared_fixed')
    data=make_data(out,head);b=data['legacy']
    model=c.a.learning.initialize({'seed':seed},data)
    parameters=list(model.parameters())+[p for p in head.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(parameters,lr=c.base.LR,weight_decay=c.base.WD,fused=True)
    rng=torch.Generator(device='cuda').manual_seed(seed+29)
    targets=neighbor_targets(truth);history=[];nonzero=False
    for epoch in range(1,17):
        model.train();head.train();order=torch.randperm(1427,generator=rng,device='cuda')
        for start in range(0,1427,c.base.BATCH):
            ix=order[start:start+c.base.BATCH]
            data['similarity']={sp:head(v) for sp,v in b.items()}
            values=c.a.learning.terms(model,data,'fit',{},ix)
            kl,anchor=metric_terms(head,b,targets,ix)
            loss=values[0]+(.05*anchor if mode!='shared_fixed' else 0.)+(.05*kl if mode=='shared_neighbor_metric' else 0.)
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward()
            if mode!='shared_fixed':nonzero|=float(head.metric.weight.grad.norm())>0.
            torch.nn.utils.clip_grad_norm_(parameters,c.base.GRAD_CLIP,error_if_nonfinite=True);opt.step()
        model.eval();head.eval()
        with torch.no_grad():
            data['similarity']={sp:head(v) for sp,v in b.items()}
            row={'epoch':epoch,**{sp:c.pop.numeric_terms(c.a.learning.terms(model,data,sp,{})) for sp in ('fit','tune')}}
            kl,anchor=metric_terms(head,b,targets);row['FIT_neighbor_KL']=float(kl);row['FIT_metric_anchor']=float(anchor)
            tune_logits=data['similarity']['tune']@data['similarity']['fit'].T/.1
            row['TUNE_neighbor_KL']=float(F.kl_div(F.log_softmax(tune_logits,1),targets['tune'],reduction='batchmean'))
            history.append(row)
    if mode!='shared_fixed':assert nonzero
    return model,head,data,history


def record(args,model,head,data,mode,seed,truth,history,diagnostic=False):
    s.SPECS[mode]={};folder=args.out/'heads'/f'{mode}_s{seed}';folder.mkdir(parents=True)
    torch.save({'state_dict':{k:v.detach().cpu() for k,v in head.state_dict().items()},'ppi_scale':head.ppi_scale},folder/'head.pt')
    data['hashes']['similarity_head']=c.base.sha(folder/'head.pt')
    row=s.record(args,model,data,mode,seed,truth,history,reused=diagnostic)
    row.update(changed_components=['similarity.shared_fusion_metric'] if diagnostic else ['common_fusion_identity','teacher.conditioning176','similarity.'+mode,'student.retrained'],
        shared_identity_all_consumers=not diagnostic,diagnostic_only=diagnostic,legacy_family64_in_teacher=diagnostic,
        legacy_family64_in_similarity=False,ppi_scale=head.ppi_scale,similarity_head_sha256=data['hashes']['similarity_head'],
        teacher_checkpoint_sha256=data['hashes']['teacher'],teacher_keys_sha256=data['hashes']['teacher_keys'],
        fusion_encoder_finetuned=False,source_identifier_corrections_pending=True)
    return row


def train(args):
    d.b.guard();truth={sp:c.load(R/'labels'/(sp+'.npz'))['gene_delta'] for sp in ('fit','tune')};rows=[]
    source=PARENT/'arms/fusion_no_ag_s123460/model.pt'
    for scale in SCALES:
        head=SimilarityHead(scale).cuda().eval()
        with torch.no_grad():data=make_data(args.out,head,legacy_teacher=True)
        model=c.a.learning.initialize({'seed':123460},data)
        model.load_state_dict(torch.load(source,map_location='cuda',weights_only=False)['state_dict']);model.eval()
        mode='frozen_metric_'+str(scale).replace('.','p')
        rows.append(record(args,model,head,data,mode,123460,truth,[],True))
    selected=max(rows,key=lambda v:v['tune_PD']);scale=selected['ppi_scale']
    c.write(args.out/'scale_selection.json',{'selected_scale':scale,'TUNE':{v['variant']:v['tune_PD'] for v in rows},'HOLD_truth_opened':False})
    tf=args.out/'teacher';tf.mkdir()
    os.link(d.TEACHER/'bags.npz',tf/'bags.npz')
    q=c.load(args.out/'inputs/shared_identity.npz')['student176'][:1427];c.save(tf/'query.npz',query=q)
    old=it.teacher.make_teacher
    try:
        it.teacher.make_teacher=it.teacher_model
        it.teacher.fit_teacher(tf,'current',10)
    finally:it.teacher.make_teacher=old
    for mode in MODES:
        model,head,data,history=train_student(args.out,mode,scale,truth)
        rows.append(record(args,model,head,data,mode,123460,truth,history))
        c.write(args.out/'tune_records.json',rows)
        del model,head,data;gc.collect();torch.cuda.empty_cache()
    eligible=[v for v in rows if not v['diagnostic_only']]
    selected=max(eligible,key=lambda v:v['tune_PD'])
    c.write(args.out/'tune_freeze.json',{'selected':selected['variant'],'TUNE':{v['variant']:v['tune_PD'] for v in rows},
        'HOLD_truth_opened_for_new_arms':False,'prediction_hashes':{v['arm']:v['hold_prediction_sha256'] for v in rows}})


def verify(args):
    d.b.guard();enc=encoder(args.out)
    with torch.no_grad():e=enc(tokens(args.out),[]).cpu().numpy()
    inp=c.load(args.out/'inputs/shared_identity.npz')
    np.testing.assert_array_equal(e,inp['shared'][:,:256])
    np.testing.assert_array_equal(project_numpy(e,args.out),inp['student176'][:,:144])
    tm=it.teacher_model(210,176);tf=args.out/'teacher'
    tm.load_state_dict(torch.load(tf/'teacher.pt',map_location='cuda',weights_only=False)['state_dict'])
    kk=teacher_keys(tm,tensor(inp['student176'][:1427]),c.load(tf/'bags.npz'))
    np.testing.assert_array_equal(kk.cpu().numpy(),c.load(tf/'keys.npz')['keys'])
    for row in c.panel.read_json(args.out/'results.json'):
        h=torch.load(args.out/'heads'/row['arm']/'head.pt',map_location='cuda',weights_only=False)
        head=SimilarityHead(h['ppi_scale']).cuda().eval();head.load_state_dict(h['state_dict'])
        with torch.no_grad():data=make_data(args.out,head,legacy_teacher=row['diagnostic_only'])
        model=c.a.learning.initialize({'seed':row['seed']},data);arm=args.out/'arms'/row['arm']
        model.load_state_dict(torch.load(arm/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval()
        actual,_=c.pop.predict(model,data)
        for sp in d.SPLITS:
            for k,v in c.load(arm/(sp+'.npz')).items():np.testing.assert_array_equal(actual[sp][k],v)
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,
        'scope':'Token inputs -> original learned fusion -> explicit student projection -> rebuilt teacher keys and learned similarity -> all MIL predictions',
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','train','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if args.phase=='evaluate':it.norm.evaluate(args)
    else:globals()[args.phase](args)
if __name__=='__main__':main()
