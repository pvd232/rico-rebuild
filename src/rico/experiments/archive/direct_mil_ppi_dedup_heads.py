"""One PPI identity, with separately regularized student and similarity heads."""
from __future__ import annotations
import argparse,gc,os,shutil
from pathlib import Path
import numpy as np
import torch
from torch import nn
from rico.experiments.archive import direct_mil_ppi_dedup_residual as r
d,c,s=r.d,r.c,r.s
MODES=('residual4_core_similarity','residual4_learned_similarity','residual1_learned_similarity')
ORIGINAL_DATA=d.data
ORIGINAL_INIT=d.initialize
ORIGINAL_REPRESENTATIONS=c.a.frozen.representations
ACTIVE_MODE=None
ANCHOR=.1


def build_identities(out,write=True):
    parts,frame=d.primitive_blocks(out);coeff=c.load(out/'parent/fixed/response_targets.npz')['rebuilt_fit']
    family,cfg=r.fit_identity(parts,frame,coeff,r.ORIGINAL_PENALTIES)
    shared=c.load(out/'shared_identity.npz');identities={};metas={}
    for mode in MODES:
        scale=1. if mode.startswith('residual1') else 4.
        ident,residual=r.residual_identity(family,parts,scale);identities[mode]=ident
        meta={'mode':mode,'source_blocks':r.NAMES,'width':176,'PPI_deduplicated':True,'PPI_entry_points':['physical_ppi112'],
            'mixed_PPI_Joung_removed':True,'PPI_outside_common_identity':False,'same_identity_all_three_heads':True,
            'source_array_sha256':{n:s.array_sha(parts[n]) for n in r.NAMES},'array_sha256':{v:s.array_sha(ident[v]) for v in d.SPLITS},
            'ridge':cfg,'residual':{k:v for k,v in residual.items() if k!='FIT_PPI_projection_beta'},
            'common_encoder':'One physical PPI input; predictive64 plus FIT-orthogonal residual112. The same saved176 feeds teacher query, student and similarity head.',
            'similarity_head':{'form':'Linear176->64 initialized [I64,0], followed by cosine.','learned':'learned' in mode,'FIT_anchor_penalty':ANCHOR if 'learned' in mode else 0.,'anchor':'0.1 * squared Frobenius distance from [I64,0] /64'},
            'teacher_initialization':'Preserve original random query first64, zero-init trainable added112 columns; preserve cell tower random initialization.'}
        metas[mode]=meta
        if write:
            folder=out/'identities'/mode;folder.mkdir(parents=True)
            c.save(folder/'identity.npz',**{'identity_'+v:ident[v] for v in d.SPLITS},**{'perts_'+v:shared['perts_'+v] for v in d.SPLITS})
            c.save(folder/'residual_transform.npz',**residual);c.write(folder/'metadata.json',meta)
    if write:
        c.write(out/'source_registry.json',{'variants':metas,'primitive_provenance':c.panel.read_json(out/'family_build_original.json'),'scope':'Direct-MIL biological identity; control and response paths fixed.','physical_PPI_source_count_per_identity':1,'old_biological_model_predictions_used_as_targets':False})
        c.write(out/'family_builder_replay.json',{'source_inputs_reused':True,'fresh_fit_fusion':True,'exact_fresh_process_identity_replay_required':True})
    return identities


def data(out,mode):
    global ACTIVE_MODE
    ACTIVE_MODE=mode
    return ORIGINAL_DATA(out,mode)


class Student(nn.Module):
    def __init__(self,width,seed,learned):
        super().__init__();assert width==176
        self.student=ORIGINAL_INIT(width,seed)
        with torch.random.fork_rng(devices=[0]):self.metric=nn.Linear(width,64,bias=False).cuda()
        with torch.no_grad():self.metric.weight.zero_();self.metric.weight[:,:64].copy_(torch.eye(64,device='cuda'))
        self.register_buffer('metric_origin',self.metric.weight.detach().clone());self.metric.weight.requires_grad_(learned)
    def forward(self,x):return self.student(x)
    def anchor_loss(self):return ANCHOR*(self.metric.weight-self.metric_origin).square().sum()/64


def initialize(width,seed):
    assert ACTIVE_MODE in MODES
    return Student(width,seed,'learned' in ACTIVE_MODE)


def representations(model,ctx,split,idx=None):
    if not isinstance(model,Student):return ORIGINAL_REPRESENTATIONS(model,ctx,split,idx)
    common=ctx['student_features'][split];common=common if idx is None else common[idx]
    return model(common),model.metric(common),model.metric(ctx['student_features']['fit'])


def prepare(args):
    d.prepare(args);p=c.panel.read_json(args.out/'protocol.json')
    p.update(previous_probe_run='36368005941',previous_probe_viper='70f26db2f8dac2d9609ba995a5428e39baf99278825561b21fec3c7b377cd6d7',
        variants=MODES,source_goal='One PPI source, one common176 biological input. Consumer-specific learned heads are explicit; no raw PPI side channel.',
        initialization='Same seeded student blueprint. Teacher176 retains random first64 and zero-initializes added query weights. Similarity projection initializes [I64,0].',
        new_parameters='Learned linear similarity head has11264 weights, anchored to response64 projection. Head fitted jointly with student from FIT retrieval losses.',
        selection='User-authorized canonical HOLD development screen with broad TUNE check; promising clean recipe then paired-seed confirmation.')
    c.write(args.out/'protocol.json',p)


def train(args):
    s.a.b.guard();rows=[]
    for mode in MODES:
        if mode=='residual4_learned_similarity':
            shutil.copytree(args.out/'teachers/residual4_core_similarity',args.out/'teachers'/mode)
            for v in d.SPLITS:np.testing.assert_array_equal(c.load(args.out/'identities/residual4_core_similarity/identity.npz')['identity_'+v],c.load(args.out/'identities'/mode/'identity.npz')['identity_'+v])
        else:d.train_teacher(args.out,mode)
        ctx=data(args.out,mode);model=initialize(176,d.SEED)
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=c.base.LR,weight_decay=c.base.WD,fused=True)
        gen=torch.Generator(device='cuda').manual_seed(d.SEED+29);history=[]
        for epoch in range(1,max(d.EPOCHS)+1):
            model.train();order=torch.randperm(d.NF,generator=gen,device='cuda')
            for start in range(0,d.NF,c.base.BATCH):
                terms=c.a.learning.terms(model,ctx,'fit',{},order[start:start+c.base.BATCH]);loss=terms[0]+model.anchor_loss();assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),c.base.GRAD_CLIP,error_if_nonfinite=True);opt.step()
            model.eval()
            with torch.no_grad():history.append({'epoch':epoch,'similarity_anchor_loss':float(model.anchor_loss()),**{v:c.pop.numeric_terms(c.a.learning.terms(model,ctx,v,{})) for v in ('fit','tune')}})
            if epoch in d.EPOCHS:
                row=d.record(args,model,ctx,mode,d.SEED,epoch,history)
                row['changed_components'].append('explicit_similarity_projection_learned' if 'learned' in mode else 'explicit_similarity_projection_fixed')
                row.update(similarity_head='learned anchored linear176->64' if 'learned' in mode else 'fixed linear176->64 [I64,0]',similarity_anchor_loss=float(model.anchor_loss()),learned_residual_head_weight_norm=float(model.metric.weight[:,64:].norm()),shared_identity_consumer_heads='Same common176 input; teacher query, student and similarity have explicit separate learned projections.')
                c.write(args.out/'arms'/row['arm']/'metrics_before_HOLD.json',row);rows.append(row)
        c.write(args.out/'metrics_before_HOLD.json',rows);del model,opt,ctx;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'prediction_freeze.json',{'all_predictions_frozen':True,'HOLD_truth_opened_for_new_predictions':False,'HOLD_development_selection_authorized':True,'prediction_hashes':{v['arm']:v['hold_prediction_sha256'] for v in rows}})


def verify(args):
    d.verify(args);z=c.panel.read_json(args.out/'runner_verification.json')
    z['scope']='Pinned source arrays -> common176 predictive/residual identity -> new teacher FIT keys -> every student and explicit similarity-head prediction. All9 rows exact fresh-process replay.'
    c.write(args.out/'runner_verification.json',z)


def install():
    d.VARIANTS=MODES;d.build_identities=build_identities;d.PRESERVE_QUERY_CORE=True;d.data=data;d.initialize=initialize
    c.a.frozen.representations=representations


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','train','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    c.base.seed_all(d.SEED);install();{'prepare':prepare,'train':train,'evaluate':d.evaluate,'verify':verify}[args.phase](args)
if __name__=='__main__':main()
