"""Fresh full-anchor teachers trained with same-size bootstrap response bags.

Same actual FIT population and fixed basis/targets. Draw new bags every epoch
from the complete available FIT response-cell pool, with replacement, retaining
the original per-perturbation bag size capped at192. No new consistency loss.
Canonical fixed bags define the frozen deployment key bank.
"""
from pathlib import Path
import argparse,copy,json,shutil
import numpy as np
import torch
from rico.experiments import direct_mil_varpro_episodic as exp
from rico.experiments import direct_mil_graph_trust_groups as screen

CACHE={}
CODE=['src/rico/experiments/direct_mil_teacher_bag_bootstrap.py',
      'src/rico/experiments/direct_mil_graph_trust_groups.py',
      '.github/workflows/direct-mil-teacher-bag-bootstrap.yml',
      'reports/direct_mil_teacher_bag_bootstrap_protocol_2026-09-28.md']


def pool(fit,out):
    if 'pool' in CACHE:return CACHE['pool']
    device=fit['memory'].device;manifest=json.loads((out/'input_manifest.json').read_text())['files']
    paths={k:Path(manifest[k]['path']) for k in ('teacher_cells','teacher_summary')}
    for k,p in paths.items():assert exp.sha(p)==manifest[k]['sha256'],k
    with np.load(out/'teacher_cell_selection.npz',allow_pickle=False) as z:
        perts=z['perts'].astype(str);basis=z['basis'];mean=z['mean'];scale=z['scale'];selected=z['rows']
    with np.load(paths['teacher_summary'],allow_pickle=False) as z:
        labels=z['residual_cell_perturbation_labels'].astype(str);splits=z['residual_cell_split_labels'].astype(str)
    lookup={p:i for i,p in enumerate(perts)};rows=np.where(splits=='fit')[0]
    assert all(x in lookup for x in labels[rows])
    group=np.array([lookup[x] for x in labels[rows]]);order=np.argsort(group,kind='stable');counts=np.bincount(group,minlength=len(perts))
    assert np.array_equal(np.minimum(counts,192),fit['mask'].sum(1).cpu().numpy())
    decoder=fit['decoder'].cpu().numpy();gram=np.asarray(decoder.T@decoder,np.float64)
    encoder=(decoder.astype(np.float64)@np.linalg.inv(gram+exp.core.COEFF_ENCODER_RIDGE*np.eye(210))).astype(np.float32)
    projection=torch.tensor(encoder@basis,device=device)
    raw=np.load(paths['teacher_cells'],mmap_mode='r');values=torch.empty(len(rows),64,device=device)
    with torch.no_grad():
        for start in range(0,len(rows),4096):
            x=torch.tensor(np.asarray(raw[rows[start:start+4096]],np.float32),device=device)
            values[start:start+4096]=(x@projection-torch.tensor(mean,device=device))/torch.tensor(scale,device=device)
    del raw,projection
    positions=np.searchsorted(rows,selected.clip(min=0));positions=np.minimum(positions,len(rows)-1)
    valid=selected>=0;assert np.array_equal(rows[positions[valid]],selected[valid])
    reproduced=values[torch.tensor(positions[valid],device=device)];expected=fit['bag'][fit['mask']]
    error=float((reproduced-expected).abs().max())
    if error>1e-4:
        # No tolerance widening or training after a projection mismatch.
        raise RuntimeError(('Canonical cell reprojection differs',error))
    values=values[torch.tensor(order,device=device)];ordered_rows=rows[order]
    offsets=np.r_[0,np.cumsum(counts)[:-1]]
    np.savez_compressed(out/'fit_cell_pool.npz',source_rows=ordered_rows,counts=counts,offsets=offsets,perts=perts)
    torch.save(exp.cpu(values),out/'fit_cell_pool.pt')
    audit=dict(fit_cells=len(rows),canonical_selected_cells=int(valid.sum()),perturbations=len(perts),counts_quantiles=np.quantile(counts,[0,.1,.5,.9,1]).tolist(),
        canonical_reprojection_max_error=error,sampling='With replacement, original bag size per perturbation, cap192; new bag once per epoch',
        includes_only_fit_cells=bool((splits[ordered_rows]=='fit').all()),sources={k:manifest[k] for k in paths},projection='Original fixed coefficient encoder and response64 basis, mean and scale')
    exp.write(out/'cell_pool_audit.json',audit);exp.emit('CELL_POOL',audit)
    CACHE['pool']=(values,torch.tensor(counts,device=device),torch.tensor(offsets,device=device),ordered_rows)
    return CACHE['pool']


def train_teacher(model,fit,target,coordinates,folder,seed,dims):
    out=folder.parents[2];values,counts,offsets,source_rows=pool(fit,out)
    folder.mkdir(parents=True);torch.save(exp.cpu(model.teacher.state_dict()),folder/'initial_state.pt')
    opt=torch.optim.AdamW(model.teacher.parameters(),lr=.001,weight_decay=.0001,fused=True);device=fit['memory'].device
    generator=torch.Generator(device=device).manual_seed(exp.prior.SEED+91)
    bag_gen=torch.Generator(device=device).manual_seed(exp.prior.SEED+63771)
    history=[]
    for epoch in range(1,16):
        draw=(torch.rand(fit['mask'].shape,device=device,generator=bag_gen)*counts[:,None]).long()+offsets[:,None]
        sampled=dict(fit);sampled['bag']=values[draw]*fit['mask'][...,None]
        array=source_rows[draw.cpu().numpy()];array[~fit['mask'].cpu().numpy()]=-1
        np.savez_compressed(folder/f'bag_rows_epoch{epoch}.npz',rows=array)
        model.eval()
        with torch.no_grad():bank,_=exp.core.teacher_outputs(model,sampled)
        assert not bank.requires_grad
        model.train();order=torch.randperm(len(bank),generator=generator,device=device);sums={}
        for start in range(0,len(bank),128):
            idx=order[start:start+128]
            loss,parts=exp.engine.teacher_terms(model,sampled,bank,idx,target,coordinates,epoch,dims)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.teacher.parameters(),5.,error_if_nonfinite=True);opt.step()
            for k,v in parts.items():sums[k]=sums.get(k,0.)+len(idx)*float(v.detach())
        stats,keys=exp.fade.bank_statistics(model,fit,target)
        row=dict(seed=seed,anchor_dims=dims,epoch=epoch,anchor_weight=exp.fade.anchor_weight('fade10',epoch),
            training={k:v/len(bank) for k,v in sums.items()},first32_key_energy_fraction=float(keys[:,:32].square().sum(1).mean()),**stats,
            bag_rows_sha256=exp.sha(folder/f'bag_rows_epoch{epoch}.npz'),canonical_bag_statistics=True)
        history.append(row);exp.write(folder/'training.json',dict(history=history,selected_epoch=15,selection='Fixed in advance',old_predictor_supervision=False,sampling='Same-size bootstrap from full available FIT pool'))
        if epoch in (1,5,10,15):exp.emit('TEACHER',row)
    state=copy.deepcopy(exp.cpu(model.teacher.state_dict()));torch.save(dict(state_dict=state,teacher_seed=seed,anchor_dims=dims,epoch=15),folder/'epoch15.pt');np.save(folder/'keys.npy',keys.cpu().numpy())
    return state


def run(out):
    exp.RIDGE=.01
    original=exp.engine.train_teacher
    try:
        exp.engine.train_teacher=train_teacher
        exp.run(out,('combined',),exp.TEACHERS)
    finally:exp.engine.train_teacher=original
    fit=exp.core.load_saved(out,torch.device('cuda'))[0]
    states={seed:torch.load(out/'teachers'/'d128'/str(seed)/'epoch15.pt',map_location='cpu',weights_only=True)['state_dict'] for seed in exp.TEACHERS}
    diagnostic=screen.cell_diagnostics(fit,states,out,torch.device('cuda'))
    pre=json.loads((out/'preflight.json').read_text());pre['cell_diagnostics']=diagnostic;pre['cell_pool_audit']=json.loads((out/'cell_pool_audit.json').read_text());exp.write(out/'preflight.json',pre)
    protocol=json.loads((out/'protocol.json').read_text());protocol.pop('promise_rule',None);protocol.pop('combination_rule',None)
    protocol.update(teacher_bag_sampling='New with-replacement bags from full available FIT pool each epoch; same original count cap192',
        bank_refresh='Detached bank on same epoch sampled bags; final frozen keys on canonical fixed bags',
        new_consistency_loss=False,unchanged_targets=True,diagnostic_trigger='Prior graph screen same-perturbation half-bag key cosine about.68 and FIT LOO corr drop about.02',
        current_reference='reports/donor_ridge_combined_20260928/results.json',reference_parameters_loaded=False)
    exp.write(out/'protocol.json',protocol)
    for name in CODE:
        target=out/'code'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,target)
    manifest=json.loads((out/'model_manifest.json').read_text());manifest['files_sha256']={str(p.relative_to(out)):exp.sha(p) for p in out.rglob('*') if p.is_file() and p.name!='model_manifest.json'};exp.write(out/'model_manifest.json',manifest)
    exp.emit('POSTTRAIN_SENSITIVITY',{k:v for k,v in diagnostic.items() if k not in ('coordinate_by_repeat','mean_coordinate_reliability')})


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','verify'));p.add_argument('--out',type=Path,required=True);a=p.parse_args();exp.RIDGE=.01
    if a.command=='run':run(a.out)
    else:exp.verify(a.out)
if __name__=='__main__':main()
