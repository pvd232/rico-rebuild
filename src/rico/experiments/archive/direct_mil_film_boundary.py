"""One matched Family64+Control64 FiLM boundary test with explicit HOLD tie-break."""
from __future__ import annotations

import argparse
import gc
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_balanced_validation as v

b,c,stage,previous,recipe=v.b,v.c,v.stage,v.previous,v.recipe
SEED=123460
TUNE_TOLERANCE=1e-5
ORIGINAL_LOAD=previous.load
KEY_PATH=None


class FamilyControlFilmTeacher(recipe.FilmTeacher):
    """Retain the full240 additive path; restrict multiplicative gamma to128."""
    def __init__(self, inputs):
        super().__init__(inputs)
        with torch.random.fork_rng(devices=[0]):
            self.gamma=nn.Linear(128,128,device='cuda')
            nn.init.zeros_(self.gamma.weight);nn.init.zeros_(self.gamma.bias)

    def modulation(self,identity):
        return self.gamma(torch.cat((identity[:,:64],identity[:,176:240]),dim=1))

    def forward(self,identity,bag,mask):
        e=self.encoder
        value=(1.+self.modulation(identity)[:,None])*e.response_encoder(bag)
        value=value+e.identity_query(identity)[:,None]
        context,_=e.cell_self_attn(value,value,value,key_padding_mask=~mask,need_weights=False)
        value=e.cell_attn_norm(value+context)
        logits=e.attn_w(torch.tanh(e.attn_v(value))).squeeze(-1)
        weights=torch.softmax(logits.masked_fill(~mask,-1.e9),1)
        pooled=(weights[:,:,None]*value).sum(1)
        return F.normalize(pooled,dim=1),e.coeff_head(pooled)


def teacher_group_stats(grads,named):
    groups={}
    for i,(name,_) in enumerate(named):
        group='gamma' if name.startswith('gamma.') else '.'.join(name.split('.')[:2])
        groups.setdefault(group,[]).append(i)
    return b.direct.group_stats(grads,named,groups)


def teacher_diagnostic(model,fit,coordinates,epoch):
    model.eval();bank=recipe.teacher_bank(model,fit)
    idx=torch.randperm(len(bank),device='cuda',generator=torch.Generator(device='cuda').manual_seed(SEED+991))[:64]
    _,parts=recipe.teacher_loss(model,fit,bank,idx,coordinates,max(1,min(epoch,15)))
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    params=[p for _,p in named];gradients={}
    for term,value in parts.items():
        g=torch.autograd.grad(value,params,retain_graph=True,allow_unused=True)
        gradients[term]=[torch.zeros_like(p) if x is None else x.detach() for p,x in zip(params,g)]
    gradients['total']=[sum(gradients[k][i] for k in parts) for i in range(len(params))]
    row=dict(epoch=epoch,losses={k:float(x.detach()) for k,x in parts.items()},
        gradient_groups={k:teacher_group_stats(g,named) for k,g in gradients.items()})
    blocks={}
    for name,param in (('additive',model.encoder.identity_query[0].weight),('multiplicative',model.gamma.weight)):
        index=next(i for i,(_,p) in enumerate(named) if p is param)
        ranges={'family':slice(0,64),'control':slice(176,240),'interaction':slice(64,176)} if name=='additive' else {'family':slice(0,64),'control':slice(64,128)}
        if name=='multiplicative' and param.shape[1]==240:ranges={'family':slice(0,64),'interaction':slice(64,176),'control':slice(176,240)}
        blocks[name]={}
        for term,grads in gradients.items():
            blocks[name][term]={}
            for key,sl in ranges.items():
                g=grads[index][:,sl];p=param[:,sl].detach();pn=float(p.norm())
                blocks[name][term][key]=dict(gradient_norm=float(g.norm()),gradient_rms=float(g.square().mean().sqrt()),
                    parameter_norm=pn,relative_norm=float(g.norm())/pn if pn>1e-12 else None)
    row['conditioning_blocks']=blocks
    with torch.no_grad():
        identity=fit['identity'][idx]
        gamma=model.modulation(identity) if isinstance(model,FamilyControlFilmTeacher) else model.gamma(identity)
        additive=model.encoder.identity_query(identity)
        row['conditioning_norms']=dict(gamma_RMS=float(gamma.square().mean().sqrt()),
            additive_RMS=float(additive.square().mean().sqrt()),
            response_cell_RMS=float(model.encoder.response_encoder(fit['bag'][idx])[fit['mask'][idx]].square().mean().sqrt()))
        row['anchor_cosine']=float(F.cosine_similarity(bank,coordinates,dim=1).mean())
    return row


def prepare(args):
    args.out.mkdir(parents=True,exist_ok=False)
    c.write(args.out/'input_references.json',dict(files=v.inputs(),baseline=c.panel.read_json(v.PIN)))
    for name in ('profile_definition.json','profile_groups.npz'):shutil.copyfile(v.BASE/name,args.out/name)
    c.write(args.out/'protocol.json',dict(source_commit=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        arms=['full240_film','family_control128_film'],teacher_seed=SEED,teacher_epochs=25,student_seed=SEED,student_epochs=16,
        change='gamma: Linear240->128 replaced by Linear128->128 on concat(identity[:64],identity[176:240])',
        preserved='Full240 additive identity pathway, interaction112,64D cell contract/cap192/normalization, response210, anchor frame/schedule, frozen features/controls/graph/GenePT, C304 scorer,20% withholding,VarPro, student optimizer/schedule, gain1, shift10000',
        teacher_optimizer=dict(kind='AdamW',lr=.001,weight_decay=.0001,batch=128,clip=5.,fused=True),
        anchor='Weight1 through5; fade to0.1 at15; remain0.1 through25',
        one_new_teacher=True,one_new_student=True,baseline_reused=True,
        selection=dict(TUNE_near_tie_absolute_PD=TUNE_TOLERANCE,
            rule='Eligible if TUNE >= best TUNE minus1e-5; choose highest HOLD among eligible; exact HOLD tie favors higher TUNE then existing baseline',
            user_authorized_HOLD_informed_development=True,HOLD_is_independent_test=False),
        diagnostics='Teacher per-loss relative gradients/norms at0,1,5,15,25; student fixed FIT gradients/norms each epoch; fixed response-magnitude/HGNC error profiles',
        no_readout_calibration=True,no_hyperparameter_sweep=True,baseline_overwritten=False))
    recipe.emit('PREPARED',dict(new_teachers=1,new_students=1,TUNE_tie_tolerance=TUNE_TOLERANCE))


def preflight(args):
    ctx,fit,bags=recipe.load(b.SOURCE)
    full=recipe.FilmTeacher(bags).eval();restricted=FamilyControlFilmTeacher(bags).eval()
    full_state=full.state_dict();restricted_state=restricted.state_dict()
    assert full_state.keys()==restricted_state.keys()
    for name in full_state:
        if name!='gamma.weight':assert torch.equal(full_state[name],restricted_state[name]),name
    assert full.gamma.in_features==240 and restricted.gamma.in_features==128
    assert full.encoder.identity_query[0].in_features==restricted.encoder.identity_query[0].in_features==240
    with torch.no_grad():
        for start in range(0,len(fit['memory']),128):
            inputs=(fit['identity'][start:start+128],fit['bag'][start:start+128],fit['mask'][start:start+128])
            for a,z in zip(full(*inputs),restricted(*inputs)):assert torch.equal(a,z),'Initial teacher output differs'
        # Use nonzero probe weights so exclusion is verified independently of zero init.
        restricted.gamma.weight.fill_(.001)
        x=fit['identity'][:8].clone();y=x.clone();y[:,64:176]+=100.
        assert torch.equal(restricted.modulation(x),restricted.modulation(y))
        restricted.gamma.weight.zero_()
    coordinates=torch.as_tensor(c.load(b.SOURCE/'anchor_projection.npz')['coordinates'],dtype=torch.float32,device='cuda')
    diagnostic=teacher_diagnostic(restricted,fit,coordinates,0)
    g=diagnostic['conditioning_blocks']
    assert g['additive']['total']['interaction']['gradient_norm']>0
    assert g['additive']['total']['control']['gradient_norm']>0
    assert g['multiplicative']['total']['family']['gradient_norm']>0
    assert g['multiplicative']['total']['control']['gradient_norm']>0
    c.write(args.out/'teacher_initial_diagnostic.json',diagnostic)
    # The retained comparator must still replay exactly with its saved teacher keys.
    model,opt=v.load_base();ctx,_,keys,_=ORIGINAL_LOAD()
    for split,pred in recipe.predict(model,ctx,keys).items():
        for key,value in c.load(v.BASE_MODEL.parent/f'{split}.npz').items():np.testing.assert_array_equal(pred[key],value)
    c.write(args.out/'preflight.json',dict(verified=True,non_gamma_initial_tensors_exact=True,
        initial_teacher_outputs_exact_all_FIT=True,additive240_preserved=True,
        multiplicative_interaction_mutation_invariant=True,additive_interaction_gradient_live=True,
        Family_Control_gamma_gradients_live=True,baseline_prediction_error=0.))
    recipe.emit('PREFLIGHT',dict(verified=True,initial_FIT_teacher_error=0.,additive_interaction_gradient=g['additive']['total']['interaction']['gradient_norm']))


def teacher(args):
    assert c.panel.read_json(args.out/'preflight.json')['verified']
    ctx,fit,bags=recipe.load(b.SOURCE);model=FamilyControlFilmTeacher(bags)
    coordinates=torch.as_tensor(c.load(b.SOURCE/'anchor_projection.npz')['coordinates'],dtype=torch.float32,device='cuda')
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=True)
    generator=torch.Generator(device='cuda').manual_seed(SEED+91)
    folder=args.out/'teacher25';folder.mkdir();history=[]
    diagnostics=[teacher_diagnostic(model,fit,coordinates,0)]
    for epoch in range(1,26):
        model.eval();bank=recipe.teacher_bank(model,fit);model.train()
        order=torch.randperm(len(bank),generator=generator,device='cuda');sums={};norms=[]
        for start in range(0,len(bank),128):
            idx=order[start:start+128]
            loss,parts=recipe.teacher_loss(model,fit,bank,idx,coordinates,min(epoch,15))
            opt.zero_grad(set_to_none=True);loss.backward()
            norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)))
            opt.step()
            for name,value in parts.items():sums[name]=sums.get(name,0.)+len(idx)*float(value.detach())
        row=dict(epoch=epoch,anchor_weight=1. if epoch<=5 else 1.-.9*(min(epoch,15)-5)/10,
            max_gradient_norm=max(norms),clipped_steps=sum(n>5 for n in norms),**{k:v/len(bank) for k,v in sums.items()})
        history.append(row);c.write(folder/'history.json',history)
        if epoch in (1,5,15,25):
            diagnostics.append(teacher_diagnostic(model,fit,coordinates,epoch));c.write(folder/'diagnostics.json',diagnostics)
        if epoch in (1,5,10,15,20,25):recipe.emit('TEACHER',row)
    model.eval();keys=recipe.teacher_bank(model,fit)
    torch.save(dict(state_dict=stage.cpu(model.state_dict()),optimizer=stage.cpu(opt.state_dict()),
        epoch=25,seed=SEED,gamma_input='Family64+Control64',additive_input='Family64+interaction112+Control64',
        generator=generator.get_state(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),folder/'teacher.pt')
    c.save(folder/'keys.npz',keys=keys.cpu().numpy())
    original=recipe.FilmTeacher(bags)
    original.load_state_dict(torch.load(previous.CALIBRATED/'teacher25/teacher.pt',map_location='cpu',weights_only=True)['state_dict'])
    old=teacher_diagnostic(original,fit,coordinates,25);c.write(args.out/'baseline_teacher_diagnostic.json',old)
    with torch.no_grad():
        oldkeys=torch.as_tensor(c.load(previous.CALIBRATED/'teacher25/keys.npz')['keys'],device='cuda')
        cos=F.cosine_similarity(keys,oldkeys,dim=1)
    c.write(args.out/'teacher_comparison.json',dict(mean_key_cosine=float(cos.mean()),min_key_cosine=float(cos.min()),
        baseline_losses=old['losses'],restricted_losses=diagnostics[-1]['losses'],
        teacher_sha256=c.base.sha(folder/'teacher.pt'),keys_sha256=c.base.sha(folder/'keys.npz')))
    recipe.emit('TEACHER_DONE',c.panel.read_json(args.out/'teacher_comparison.json'))


def load_restricted():
    ctx,fit,_,episode=ORIGINAL_LOAD()
    assert KEY_PATH is not None
    keys=torch.as_tensor(c.load(KEY_PATH)['keys'],device='cuda')
    return ctx,fit,keys,episode


def student(args):
    global KEY_PATH
    KEY_PATH=args.out/'teacher25/keys.npz';previous.load=load_restricted
    row=v.train(argparse.Namespace(out=args.out/'restricted'),SEED,16)
    row.update(arm='family_control128_film',model_path='restricted/'+row['model_path'])
    folder=args.out/'baseline/epoch16';shutil.copytree(v.BASE_MODEL.parent,folder)
    (folder/'result.json').unlink()
    base=c.panel.read_json(folder/'prediction_freeze.json')
    base.update(arm='full240_film',seed=SEED,student_epochs=16,model_path=str((folder/'model.pt').relative_to(args.out)))
    base.pop('phase',None)
    rows=[base,row];best_tune=max(r['TUNE_PD'] for r in rows)
    eligible=[r['arm'] for r in rows if best_tune-r['TUNE_PD']<=TUNE_TOLERANCE+1e-12]
    c.write(args.out/'prediction_freeze.json',dict(rows=rows,eligible_for_HOLD_tiebreak=eligible,
        TUNE_tolerance=TUNE_TOLERANCE,best_TUNE=best_tune,HOLD_scored_for_new_arm=False,
        selection_policy='User-authorized maximum HOLD among TUNE-near-tied candidates'))
    freeze_sha=c.base.sha(args.out/'prediction_freeze.json')
    hold=c.load(b.SOURCE/'active/parent/labels/hold.npz')
    for r in rows:
        folder=(args.out/r['model_path']).parent;p=c.load(folder/'hold.npz')
        np.testing.assert_array_equal(p['perts'],hold['perts'])
        r['HOLD_PD']=float(c.panel.pearson_delta(p['gene_delta'],hold['gene_delta']))
        c.write(folder/'result.json',r);recipe.emit('RESULT',{k:r[k] for k in ('arm','TUNE_PD','HOLD_PD')})
    winner=max([r for r in rows if r['arm'] in eligible],key=lambda r:(r['HOLD_PD'],r['TUNE_PD']))
    c.write(args.out/'results.json',rows)
    c.write(args.out/'selection.json',dict(selected=winner['arm'],selected_row=winner,
        eligible_for_HOLD_tiebreak=eligible,TUNE_tolerance=TUNE_TOLERANCE,
        HOLD_tiebreak_used=len(eligible)>1,user_authorized_HOLD_informed_selection=True,
        prediction_freeze_sha256=freeze_sha,HOLD_is_independent_test=False,baseline_overwritten=False))
    c.write(args.out/'summary.json',dict(selected=winner['arm'],selected_metrics={k:winner[k] for k in ('TUNE_PD','HOLD_PD')},
        delta_TUNE=row['TUNE_PD']-base['TUNE_PD'],delta_HOLD=row['HOLD_PD']-base['HOLD_PD'],
        TUNE_difference_within_tie=len(eligible)>1,HOLD_target=.595,target_reached=winner['HOLD_PD']>=.595,
        one_teacher_student_seed=True,baseline_overwritten=False))
    v.profiles(args,rows)
    assert c.base.sha(args.out/'prediction_freeze.json')==freeze_sha


def verify(args):
    assert v.inputs()==c.panel.read_json(args.out/'input_references.json')['files']
    selection=c.panel.read_json(args.out/'selection.json')
    assert c.base.sha(args.out/'prediction_freeze.json')==selection['prediction_freeze_sha256']
    comparison=c.panel.read_json(args.out/'teacher_comparison.json')
    assert c.base.sha(args.out/'teacher25/teacher.pt')==comparison['teacher_sha256']
    assert c.base.sha(args.out/'teacher25/keys.npz')==comparison['keys_sha256']
    ctx,fit,bags=recipe.load(b.SOURCE);teacher=FamilyControlFilmTeacher(bags)
    saved=torch.load(args.out/'teacher25/teacher.pt',map_location='cpu',weights_only=True)
    teacher.load_state_dict(saved['state_dict']);teacher.eval()
    keys=recipe.teacher_bank(teacher,fit)
    np.testing.assert_array_equal(keys.cpu().numpy(),c.load(args.out/'teacher25/keys.npz')['keys'])
    rows=c.panel.read_json(args.out/'results.json');assert len(rows)==2
    for row in rows:
        model=v.make(SEED);path=args.out/row['model_path'];assert c.base.sha(path)==row['checkpoint_sha256']
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'])
        donor_keys=keys if row['arm']=='family_control128_film' else ORIGINAL_LOAD()[2]
        for split,pred in recipe.predict(model,ctx,donor_keys).items():
            assert c.base.sha(path.parent/f'{split}.npz')==row['prediction_sha256'][split]
            for k,value in c.load(path.parent/f'{split}.npz').items():np.testing.assert_array_equal(pred[k],value)
        del model;gc.collect();torch.cuda.empty_cache()
    best_tune=max(r['TUNE_PD'] for r in rows)
    eligible=[r for r in rows if best_tune-r['TUNE_PD']<=TUNE_TOLERANCE+1e-12]
    assert max(eligible,key=lambda r:(r['HOLD_PD'],r['TUNE_PD']))['arm']==selection['selected']
    c.write(args.out/'runner_verification.json',dict(verified=True,teacher_key_replay_error=0.,
        student_checkpoints_replayed=2,prediction_replay_max_error=0.,source_hashes_unchanged=True,
        additive_interaction112_retained=True,gamma_interaction112_absent=True,
        user_HOLD_tiebreak_rule_verified=True,baseline_overwritten=False))
    recipe.emit('VERIFIED',c.panel.read_json(args.out/'runner_verification.json'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','preflight','teacher','student','verify'))
    p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    stage.t.s.a.b.guard();c.base.seed_all(SEED);stage.d.PRESERVE_QUERY_CORE=True
    c.a.frozen.representations=stage.representations;torch.backends.mha.set_fastpath_enabled(False)
    globals()[args.phase](args)


if __name__=='__main__':main()
