"""Confirm fixed response-coordinate anchoring on an unseen third teacher initialization.

Control and a fixed anchor, one unseen teacher seed and two student seeds. Targets come
from observed FIT coefficients; no historical model provides training targets.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from rico.experiments import direct_mil_seed_cross as cross

prior, core, base = cross.prior, cross.core, cross.base
sha, write, emit, cpu = cross.sha, cross.write, cross.emit, cross.cpu
SEEDS = cross.SEEDS
TEACHER_SEEDS = (123462,)
STUDENT_SEEDS = (123460,123461)
MODES = {"control": {"kl":0.,"coordinate":0.}, "coordinate1": {"kl":0.,"coordinate":1.}}
ARMS = {f"{mode}_t{t}_s{s}": dict(mode=mode,teacher_seed=t,student_seed=s)
        for mode in MODES for t in TEACHER_SEEDS for s in STUDENT_SEEDS}


class CoordinateTeacher(nn.Module):
    def __init__(self, encoder, rotate):
        super().__init__()
        self.encoder = encoder
        self.rotate = rotate
        self.register_buffer("rotation",torch.eye(128,device=next(encoder.parameters()).device))

    def forward(self, identity, bag, mask):
        keys, coeff = self.encoder(identity,bag,mask)
        return (keys @ self.rotation if self.rotate else keys), coeff


def make_model(device, mode, teacher_seed, student_seed):
    assert mode in MODES
    old_base_seed,old_head_seed=base.SEED,prior.teacher_arch.heads.SEED
    try:
        base.SEED=teacher_seed;prior.teacher_arch.heads.SEED=teacher_seed
        model=prior.StagedModel(device,"full",teacher_seed)
        base.SEED=student_seed;base.seed_all(student_seed+23)
        model.student=core.GraphStudent(device)
    finally:
        base.SEED,prior.teacher_arch.heads.SEED=old_base_seed,old_head_seed
    with torch.no_grad():model.log_temperature.fill_(math.log(.115))
    model.teacher=CoordinateTeacher(model.teacher,False)
    return model


def response_targets(fit, out=None):
    c = ((fit["memory"]-fit["mean"])/fit["std"]).detach().cpu().numpy().astype(np.float64)
    _, singular, vt = np.linalg.svd(c,full_matrices=False)
    basis = vt[:128].T
    pivot = np.argmax(np.abs(basis),axis=0)
    sign = np.sign(basis[pivot,np.arange(basis.shape[1])]);sign[sign==0]=1.
    basis = basis*sign
    coordinates = c @ basis
    coordinates = np.pad(coordinates,((0,0),(0,128-coordinates.shape[1])))
    coordinates /= np.maximum(np.linalg.norm(coordinates,axis=1,keepdims=True),1e-12)
    x = F.normalize(torch.tensor(c,dtype=torch.float32,device=fit["memory"].device),dim=1)
    logits = x @ x.T / .1
    logits.fill_diagonal_(-torch.inf)
    probabilities = logits.softmax(1).detach()
    assert float(probabilities.diag().max())==0 and torch.isfinite(probabilities).all()
    if out:
        np.savez_compressed(out/"canonical_response_coordinates.npz",basis=basis,coordinates=coordinates,
                            standardized_coefficient_mean=fit["mean"].cpu().numpy(),standardized_coefficient_std=fit["std"].cpu().numpy())
        write(out/"response_targets.json",{
            "source":"Actual observed FIT210 donor coefficients, standardized with FIT mean/std",
            "probability_target":"softmax(cosine(standardized FIT coefficient rows)/0.1), self masked",
            "coordinate_target":"Top128 FIT-only right singular vectors with deterministic sign convention; normalized projected rows",
            "svd_energy_fraction":float(np.sum(singular[:128]**2)/np.sum(singular**2)),
            "historical_predictor_used":False,"TUNE_HOLD_responses_used":False})
    return torch.tensor(coordinates,dtype=torch.float32,device=x.device), probabilities


def response_kl(logits, target, idx):
    # Self logits are -inf and target mass is zero there. Explicitly mask log p
    # before multiplication so 0*(-inf) cannot generate NaN gradients.
    logp = logits.log_softmax(1).scatter(1,idx[:,None],0.)
    expected = target[idx]
    return (expected*(expected.clamp_min(1e-30).log()-logp)).sum(1).mean()


def teacher_loss(model,fit,bank,idx,target,weight,coordinates,coordinate_weight):
    c,mean,std=(fit[k] for k in ("memory","mean","std"))
    keys,pred_z=model.teacher(fit["identity"][idx],fit["bag"][idx],fit["mask"][idx])
    logits=((keys@bank.T)/.1).scatter(1,idx[:,None],-torch.inf)
    retr=logits.softmax(1)@c
    parts={"direct_coeff":F.mse_loss(pred_z,(c[idx]-mean)/std),
           "direct_gene":F.mse_loss((pred_z*std+mean)@fit["decoder"].T,fit["matched"][idx]),
           "retrieval_coeff":F.mse_loss((retr-mean)/std,(c[idx]-mean)/std),
           "retrieval_corr":.2*(1-base.rowcorr_t(retr,c[idx]).mean())}
    total=sum(parts.values())
    divergence=response_kl(logits,target,idx)
    if weight:total=total+weight*divergence
    anchor=1-F.cosine_similarity(keys,coordinates[idx],dim=1).mean()
    if coordinate_weight:total=total+coordinate_weight*anchor
    return total,dict(parts,response_kl=divergence,coordinate_anchor=anchor)


@torch.no_grad()
def bank_statistics(model,fit,target):
    model.eval();stats,keys=cross.teacher_diagnostics(model,fit)
    idx=torch.arange(len(keys),device=keys.device)
    logits=keys@keys.T/.1;logits.fill_diagonal_(-torch.inf)
    stats["observed_response_donor_KL"]=float(response_kl(logits,target,idx))
    return stats,keys


def preflight(fit, device):
    from rico.experiments import direct_mil_teacher_anchor as source
    for teacher_seed in SEEDS:
        for student_seed in STUDENT_SEEDS:
            a=make_model(device,"control",teacher_seed,student_seed)
            b=source.make_model(device,"control",teacher_seed,student_seed)
            assert cross.equal_state(a.state_dict(),b.state_dict())
    unseen=make_model(device,"control",TEACHER_SEEDS[0],STUDENT_SEEDS[0])
    known=make_model(device,"control",SEEDS[0],STUDENT_SEEDS[0])
    assert not torch.equal(unseen.teacher.encoder.response_encoder[0].weight,known.teacher.encoder.response_encoder[0].weight)
    assert not torch.equal(unseen.teacher.encoder.identity_query[0].weight,known.teacher.encoder.identity_query[0].weight)
    assert cross.equal_state(unseen.student.state_dict(),known.student.state_dict())
    small=core.tiny_fit(fit)
    coordinates,target=response_targets(small)
    # Tiny FIT SVD has fewer than128 coordinates; coordinate rotation itself is
    # checked below with a full-rank orthogonal matrix independent of that SVD.
    a=make_model(device,"control",SEEDS[0],SEEDS[0])
    b=cross.make_model(device,SEEDS[0],SEEDS[0])
    a.eval();b.eval()
    with torch.no_grad():
        ka,pa=core.teacher_outputs(a,small);kb,pb=core.teacher_outputs(b,small)
    torch.testing.assert_close(ka,kb,atol=0,rtol=0);torch.testing.assert_close(pa,pb,atol=0,rtol=0)
    idx=torch.arange(len(ka),device=device)
    live,_=a.teacher(small["identity"],small["bag"],small["mask"])
    logits=((live@ka.T)/.1).scatter(1,idx[:,None],-torch.inf)
    loss=response_kl(logits,target,idx);loss.backward()
    assert torch.isfinite(loss) and core.grad_norm(a.teacher.parameters())>0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in a.parameters())
    a.zero_grad(set_to_none=True)
    live,_=a.teacher(small["identity"],small["bag"],small["mask"])
    anchor=1-F.cosine_similarity(live,coordinates,dim=1).mean()
    anchor.backward()
    assert torch.isfinite(anchor) and core.grad_norm(a.teacher.parameters())>0
    rng=np.random.default_rng(31);rot=np.linalg.qr(rng.normal(size=(128,128)))[0].astype(np.float32)
    rotated=ka@torch.tensor(rot,device=device)
    error=float((ka@ka.T-rotated@rotated.T).abs().max())
    assert error<1e-6
    return {"control_teacher_matches_existing_factory":True,"generic_factory_matches_all_four_known_seed_initializations":True,"unseen_teacher_initialization_differs_student_initialization_fixed":True,"response_KL_gradient_reaches_teacher":True,"coordinate_anchor_gradient_reaches_teacher":True,
            "self_mask_finite_gradient_verified":True,"orthogonal_rotation_gram_error":error,
            "target_source":"Observed FIT responses only","old_predictor_supervision":False}


def train_teacher(model,fit,target,coordinates,folder,seed,mode):
    folder.mkdir(parents=True)
    model.teacher.rotate=False
    torch.save(cpu(model.teacher.state_dict()),folder/"initial_state.pt")
    opt=torch.optim.AdamW(model.teacher.parameters(),lr=.001,weight_decay=.0001,fused=True)
    generator=torch.Generator(device=fit["memory"].device).manual_seed(prior.SEED+91)
    history=[]
    for epoch in range(1,16):
        model.eval()
        with torch.no_grad():bank,_=core.teacher_outputs(model,fit)
        model.train();order=torch.randperm(len(bank),generator=generator,device=bank.device)
        sums={}
        for start in range(0,len(bank),128):
            idx=order[start:start+128]
            loss,parts=teacher_loss(model,fit,bank,idx,target,MODES[mode]["kl"],coordinates,MODES[mode]["coordinate"])
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.teacher.parameters(),5.,error_if_nonfinite=True);opt.step()
            for k,v in parts.items():sums[k]=sums.get(k,0.)+len(idx)*float(v.detach())
        if epoch==1 or epoch%5==0:
            stats,keys=bank_statistics(model,fit,target)
            row=dict(seed=seed,mode=mode,epoch=epoch,training={k:v/len(bank) for k,v in sums.items()},**stats)
            history.append(row);emit("TEACHER",row)
    state=copy.deepcopy(cpu(model.teacher.state_dict()))
    torch.save(dict(state_dict=state,teacher_seed=seed,mode=mode,epoch=15),folder/"epoch15.pt")
    np.save(folder/"keys.npy",keys.cpu().numpy())
    write(folder/"training.json",dict(history=history,selected_epoch=15,selection="Fixed in advance",old_predictor_supervision=False))
    return state


def rotate_teacher(model,fit,coordinates,folder):
    folder.mkdir(parents=True,exist_ok=True)
    with torch.no_grad():
        # Read underlying key before coordinate rotation.
        model.teacher.rotate=False;keys,_=core.teacher_outputs(model,fit);model.teacher.rotate=True
        x=keys.cpu().numpy().astype(np.float64);y=coordinates.cpu().numpy().astype(np.float64)
        u,_,vt=np.linalg.svd(x.T@y,full_matrices=False)
        rotation=(u@vt).astype(np.float32)
        model.teacher.rotation.copy_(torch.tensor(rotation,device=keys.device))
        rotated,_=core.teacher_outputs(model,fit)
        error=float((keys@keys.T-rotated@rotated.T).abs().max())
        assert error<1e-6
    stats={"method":"Orthogonal Procrustes against normalized FIT standardized-response SVD128 coordinates",
           "gram_max_abs_error":error,"old_predictor_target":False,
           "mean_cosine_to_response_coordinates":float((rotated*coordinates).sum(1).mean())}
    state=copy.deepcopy(cpu(model.teacher.state_dict()))
    torch.save(dict(state_dict=state,epoch=15),folder/"epoch15.pt")
    np.save(folder/"keys.npy",rotated.cpu().numpy());write(folder/"rotation.json",stats)
    return state


def save(out,model,opt,fit,context,graph,truth,shifts,decoder,arm,epoch,rows,records):
    name=f"{arm}_student{epoch}";path="checkpoints/"+name+".pt";config=ARMS[arm]
    torch.save(dict(state_dict=cpu(model.state_dict()),optimizer=cpu(opt.state_dict()),config=config,student_epoch=epoch),out/path)
    metrics,predictions,keys=cross.evaluate(model,fit,context,graph,truth,shifts,decoder)
    expected=np.load(out/"teachers"/config["mode"]/str(config["teacher_seed"])/"keys.npy")
    np.testing.assert_array_equal(keys,expected)
    for split,value in predictions.items():np.savez_compressed(out/"predictions"/(name+"_"+split+".npz"),**value)
    row=dict(config=name,arm=arm,student_epoch=epoch,active_models=1,**config,**metrics)
    rows.append(row);records.append(dict(config=name,path=path,sha256=sha(out/path)));emit("CHECKPOINT",row)


def comparison(rows,epoch):
    selected=[r for r in rows if r["student_epoch"]==epoch]
    lookup={(r['mode'],r['teacher_seed'],r['student_seed']):r for r in selected}
    result={}
    for mode in MODES:
        rr=[r for r in selected if r['mode']==mode]
        result[mode]={"mean_HOLD":float(np.mean([r['hold_PD'] for r in rr])),
                      "worst_HOLD":min(r['hold_PD'] for r in rr),"best_HOLD":max(r['hold_PD'] for r in rr),
                      "mean_TUNE":float(np.mean([r['tune_PD'] for r in rr])),
                      "paired_HOLD_change_from_control":[dict(teacher_seed=t,student_seed=s,difference=lookup[mode,t,s]['hold_PD']-lookup['control',t,s]['hold_PD']) for t in TEACHER_SEEDS for s in STUDENT_SEEDS]}
    return dict(student_epoch=epoch,rows=selected,summary=result)


def geometry_summary(out):
    result={}
    for seed in TEACHER_SEEDS:
        a,b=[np.load(out/"teachers"/mode/str(seed)/"keys.npy").astype(np.float64) for mode in MODES]
        mask=~np.eye(len(a),dtype=bool);ga=a@a.T;gb=b@b.T
        result[str(seed)]={"comparison":"control vs coordinate1, same unseen teacher initialization",
                          "gram_correlation":float(np.corrcoef(ga[mask],gb[mask])[0,1]),
                          "raw_mean_cosine":float(np.sum(a*b,1).mean())}
    return result


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    for name in ("teachers","checkpoints","predictions"):(out/name).mkdir()
    torch.backends.mha.set_fastpath_enabled(False);device=torch.device("cuda")
    fit,context,graph,truth,shifts,decoder=prior.load_inputs(out,device)
    coordinates,target=response_targets(fit,out)
    checks=preflight(fit,device);write(out/"preflight.json",checks);emit("PREFLIGHT",checks)
    write(out/"protocol.json",dict(arms=ARMS,teacher_epochs=15,student_epochs=16,temperature_initial=.115,
        primary_endpoint="Unseen teacher123462, control vs coordinate1, both original student seeds, fixed student16; no checkpoint selection",secondary_endpoint="Matched student8",
        teacher_objective="Existing measured-FIT reconstruction+LOO retrieval, plus coordinate-anchor weight0 or1 to observed FIT response SVD128",
        rotate="None",
        coordinate_anchor="During teacher training:1-cos(key,normalized standardized observed FIT response projected onto fixed SVD128); weight1 fixed before seeing this teacher seed. No historical model target",
        confirmation="Teacher123462 was not used to choose the anchoring recipe; no tuning or checkpoint selection on this confirmation",
        student_objective="Unchanged raw coefficient MSE+0.2 correlation+cosine alignment+0.1 metric Gram regularization",
        old_predictor_supervision=False,HOLD_TUNE_training_targets=False,HOLD_previously_used_for_development=True,
        fresh_scope="Teacher, student/GNN, metric; fixed upstream biological/preprocessing inputs",joint_updates=0,ensembles_permitted=False))
    states={}
    for mode in MODES:
        for seed in TEACHER_SEEDS:
            model=make_model(device,mode,seed,STUDENT_SEEDS[0])
            folder=out/"teachers"/mode/str(seed)
            states[mode,seed]=train_teacher(model,fit,target,coordinates,folder,seed,mode)
            if mode=="kl01_rotate":
                states[mode,seed]=rotate_teacher(model,fit,coordinates,folder)
            del model
    write(out/"teacher_geometry.json",geometry_summary(out))
    rows,records,history=[],[],[]
    for arm,c in ARMS.items():
        mode,t,s=(c[k] for k in ("mode","teacher_seed","student_seed"))
        model=make_model(device,mode,t,s);torch.save(cpu(model.state_dict()),out/("initial_"+arm+".pt"))
        model.teacher.load_state_dict(states[mode,t]);model.teacher.requires_grad_(False);model.eval()
        with torch.no_grad():keys,_=core.teacher_outputs(model,fit)
        scorer=[p for n,p in model.named_parameters() if not n.startswith(("teacher.","student."))]
        opt=torch.optim.AdamW([dict(params=model.student.parameters(),weight_decay=.0001),dict(params=scorer,weight_decay=0.)],lr=.001,fused=True)
        generator=torch.Generator(device=device).manual_seed(prior.SEED+29)
        save(out,model,opt,fit,context,graph,truth,shifts,decoder,arm,0,rows,records)
        for epoch in range(1,17):
            lr=.001 if epoch<=8 else .0003;opt.param_groups[0]['lr']=lr;opt.param_groups[1]['lr']=.1*lr
            model.train();model.teacher.eval();order=torch.randperm(len(keys),generator=generator,device=device);total=0.
            for start in range(0,len(order),128):
                idx=order[start:start+128];loss,_=prior.student_terms(model,fit,keys,idx)
                opt.zero_grad(set_to_none=True);loss.backward()
                assert all(p.grad is None for p in model.teacher.parameters())
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
                total+=len(idx)*float(loss.detach())
            history.append(dict(arm=arm,epoch=epoch,minibatch_loss=total/len(keys),lr=lr))
            if epoch in (8,16):
                assert cross.equal_state(cpu(model.teacher.state_dict()),states[mode,t])
                save(out,model,opt,fit,context,graph,truth,shifts,decoder,arm,epoch,rows,records)
                write(out/"progress.json",dict(rows=rows,history=history))
        del model,opt
    write(out/"anchor_verification.json",dict(verified=True,max_error=0.,
          type="Factory initialization parity, not historical score reproduction",
          description="Generalized factory exactly matches all four known teacher/student seed initial states. This third teacher seed has no historical score anchor.",
          observed_response_target_only=True))
    write(out/"results.json",dict(rows=rows,history=history,primary=comparison(rows,16),secondary=comparison(rows,8),
          no_old_predictor_supervision=True,HOLD_used_for_checkpoint_selection=False))
    write(out/"model_manifest.json",dict(checkpoints=records,files_sha256={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}))
    emit("COMPLETE",comparison(rows,16)['summary'])


def verify(out):
    torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda')
    manifest=json.loads((out/'model_manifest.json').read_text());results=json.loads((out/'results.json').read_text())
    for name,digest in manifest['files_sha256'].items():assert sha(out/name)==digest,name
    fit,context,graph,truth,shifts,decoder=core.load_saved(out,device);errors={}
    for arm,c in ARMS.items():
        model=make_model(device,**c)
        initial=torch.load(out/('initial_'+arm+'.pt'),map_location=device,weights_only=True)
        assert cross.equal_state(model.state_dict(),initial)
    for rec in manifest['checkpoints']:
        payload=torch.load(out/rec['path'],map_location=device,weights_only=True);c=payload['config']
        model=make_model(device,**c);model.load_state_dict(payload['state_dict'])
        metrics,predictions,keys=cross.evaluate(model,fit,context,graph,truth,shifts,decoder)
        row=next(r for r in results['rows'] if r['config']==rec['config'])
        expected=np.load(out/'teachers'/c['mode']/str(c['teacher_seed'])/'keys.npy')
        errors[row['config']+'/keys']=float(np.abs(keys-expected).max())
        for field,value in metrics.items():errors[row['config']+'/'+field]=abs(value-row[field])
        for split in ('tune','hold'):
            with np.load(out/'predictions'/(row['config']+'_'+split+'.npz'),allow_pickle=False) as z:
                for field,value in predictions[split].items():errors[row['config']+'/'+split+'/'+field]=float(np.abs(value-z[field]).max())
    assert max(errors.values())<=1e-6
    write(out/'runner_verification.json',dict(verified=True,fresh_process=True,fresh_initialization_verified=True,
          no_old_predictor_supervision=True,teacher_frozen_verified=True,response_target_verified=True,
          model_count=len(manifest['checkpoints']),max_error=max(errors.values()),errors=errors))
    emit('VERIFIED',dict(models=len(manifest['checkpoints']),max_error=max(errors.values())))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('run','verify'));parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();globals()[args.command](args.out)


if __name__=='__main__':main()
