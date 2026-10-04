"""Rebuild the response-dependent MIL path under the frozen control contract.

Execution requires Actions on regular-2. Raw restored expression is restricted
 to FIT; TUNE selects student checkpoints; HOLD is opened after global freeze.
The control predictor and its own legacy input branch remain immutable.
"""
from __future__ import annotations
import argparse
import copy
import json
import os
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from anndata.io import read_elem

from rico.config import MatchedControlTransportConfig
from rico.data.fast_h5ad import FastH5ADLoader
from rico.domain.control_state import _load_program_bank
from rico.domain.transport_residuals import _whiten_on_controls, _pairwise_squared_distances, _sinkhorn_plan
from rico.experiments.archive import direct_mil_response_population as pop
from rico.experiments.archive import direct_mil_family_press as press
from rico.experiments.archive.clean_mil_behavior_distill import _fit_standardize, _select_even_rows
from rico.experiments.archive.clean_mil_frozen_teacher import PrivilegedTeacher
from rico.hashing import typed_array_sha256
from rico.identifiers import load_gene_catalog
from rico.priors.family64 import Family64Config, load_prior_build, _grouped_ridge_predictions, _ridge_penalty_vector
from rico.solvers.nnls import prepare_dense_nnls, solve_dense_nnls_tensor

gap, frozen, learning, readout, base, panel = pop.gap, pop.frozen, pop.learning, pop.readout, pop.base, pop.panel
SPLITS = pop.SPLITS
PARENT = gap.ROOT / '36291627460-1'
SEEDS = (123460, 123461, 123462)
EPOCHS = (8, 16, 32, 48, 64, 80, 96)
ATLAS = Path('/dev/shm/direct_mil_aligned_population/historical_atlas.h5ad')
ATLAS_HASH = '51d6c7ecb349d34ec4c0e1bfb44a6d832e4113b26f46a319fc7993c028a5f060'
SOURCE_HASHES = {
    'control_program_bank.npz':'4432d031f609bfa6a5a6aa2d23194da26d1bbd83d3c7dc5106143a70469c2104',
    'control_state.npz':'abb27ebd81bc8655b9f6b1255f96997295506dfa60218aceec375073ed6844c3',
    'matched_control_residuals.npz':'56c2749b6830b7b5c61da7db21253543c01990b1eeb5e90a01db144d0faee091'}
TARGETS_HASH = '5f4218035d4034dae0ee5b2971b2d911201ffe27fddbf5dffa5c0e0edb7d2cdd'
write = base.write_json
save = readout.save
load = readout.load


def prepare(args):
    pop.prepare(args.out)
    assert base.sha(PARENT/'response_targets.npz') == TARGETS_HASH
    shutil.copyfile(PARENT/'response_targets.npz', args.out/'response_targets.npz')
    folder = args.out/'sources'; folder.mkdir()
    names = list(SOURCE_HASHES) + ['control_program_bank.json', 'control_state.json', 'matched_control_residuals.json']
    prefix = 'gs://mantra-mlfg-prod-uscentral1-8e7a/rico_gap_inputs/20260927/aligned_population/'
    subprocess.run(['gcloud', 'storage', 'cp', *[prefix+n for n in names], str(folder)], check=True)
    for n,h in SOURCE_HASHES.items(): assert base.sha(folder/n)==h
    write(args.out/'source_manifest.json', {n:base.sha(folder/n) for n in names})
    # Import only the range downloader, never the truth-audit main routine.
    import importlib.util
    spec = importlib.util.spec_from_file_location('atlas_download', 'tools/direct_mil_gap_truth_rebuild.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.download('https://huggingface.co/datasets/pvd232/k562-gwps-raw/resolve/c4c0363249c7770a1e3e0bd4cfcf9cc51f5f09ee/k562_gwps_essential_atlas_slim.h5ad', ATLAS, ATLAS_HASH)


def family(args, current, arrays):
    axes = base._family_axes()
    paths = {'gene_family':base.PROD/'inputs/regenerated/priors/gene_family.npz',
             'ppi_spectral':press.SOURCE/'sources/ppi_spectral.npz',
             'grn_ppr_src':base.GRN_RECOVERY_ROOT/'features/ppi_joung_src.npz',
             'corum':base.PROD/'inputs/regenerated/priors/corum.npz'}
    catalog_path = base.PROD/'inputs/regenerated/gene_catalog.json'
    catalog = load_gene_catalog(catalog_path)
    canonical = tuple(g.hgnc_id for g in catalog.genes)
    lookup = {g:i for i,g in enumerate(canonical)}
    selected = np.array([lookup[g] for s in SPLITS for g in axes['hgnc_'+s]])
    for s in SPLITS: np.testing.assert_array_equal(axes['perts_'+s], current['perts'][s])
    blocks, widths = [], {}
    for n,p in paths.items():
        b=load_prior_build(p,catalog=catalog)
        assert tuple(b.hgnc_ids)==canonical
        a=np.asarray(b.matrix,np.float32); blocks.append(a[selected]); widths[n]=a.shape[1]
    raw=np.concatenate(blocks,1)
    nf,nt,nh=(len(current['perts'][s]) for s in SPLITS)
    xf,xq=base._clean_standardize(raw[:nf],raw[nf:],widths)
    config=Family64Config(source_names=tuple(paths),dimensions=64,
        penalties={'gene_family':1.,'ppi_spectral':.125,'grn_ppr_src':1.,'corum':1.},
        ridge_scale=100000.,target_mode='direct_whiten_svd64',refit_scope='fit_only',compute_device='cuda')
    arrays_out={}
    results={}
    for variant,prefix in [('current','current'),('rebuilt','rebuilt')]:
        target,basis,tm,ts=press._fixed_targets({s:arrays[prefix+'_'+s] for s in ('fit','tune')})
        pred=_grouped_ridge_predictions({'fit':xf,'query':xq},{'fit':target['fit']},widths,config)
        m=pred['fit'].mean(0,keepdims=True); st=np.maximum(pred['fit'].std(0,keepdims=True),1e-6)
        f=(1.4*(pred['fit']-m)/st).astype(np.float32)
        q=(1.4*(pred['query']-m)/st).astype(np.float32)
        results[variant]=dict(zip(SPLITS,_fit_standardize(f,q[:nt],q[nt:])))
        arrays_out.update({variant+'_target_basis':basis,variant+'_target_mean':tm,variant+'_target_scale':ts})
        if variant=='rebuilt':
            # Persist a reusable FIT-only ridge state and source preprocessing.
            x=torch.as_tensor(xf[:,:-1],device='cuda'); y=torch.as_tensor(target['fit'],device='cuda')
            xm=x.mean(0,keepdim=True); ym=y.mean(0,keepdim=True); xc=x-xm
            penalty=torch.as_tensor(_ridge_penalty_vector(widths,config),device='cuda')
            kernel=(xc/penalty)@xc.T; kernel=.5*(kernel+kernel.T); kernel.diagonal().add_(1.)
            beta=(xc.T@torch.cholesky_solve(y-ym,torch.linalg.cholesky(kernel)))/penalty[:,None]
            ridge_pred=((x-xm)@beta+ym).cpu().numpy()
            np.testing.assert_allclose(ridge_pred,pred['fit'],atol=2e-6,rtol=2e-5)
            arrays_out.update(ridge_beta=beta.cpu().numpy(),ridge_x_mean=xm.cpu().numpy(),ridge_y_mean=ym.cpu().numpy(),
                source_fit_mean=raw[:nf].mean(0,keepdims=True),source_fit_std=raw[:nf].std(0,keepdims=True),
                source_selected_raw=raw,ridge_fit_predictions=pred['fit'],output_mean=m,output_std=st,
                family_preloader_fit=f,source_penalties=penalty.cpu().numpy())
    parity={s:float(abs(results['current'][s]-current['legacy'][s][:,:64].cpu().numpy()).max()) for s in SPLITS}
    write(args.out/'family_parity.json',{'maximum_absolute_error':parity,'tolerance':press.PARITY_TOL})
    assert max(parity.values()) < press.PARITY_TOL, parity
    for s in SPLITS:
        arrays_out['family_'+s]=results['rebuilt'][s]
        arrays_out['perts_'+s]=current['perts'][s]
    save(args.out/'family.npz',**arrays_out)
    write(args.out/'family_build.json',{'config':config.model_dump(mode='json'),'widths':widths,
          'sources_sha256':{str(p):base.sha(p) for p in [*paths.values(),catalog_path]},
          'centered_response_SVD':True,'response_basis_fitted_on':'FIT only',
          'use':'MIL student input and family similarity; frozen control predictor retains its own original input branch'})
    print('FAMILY_REBUILT',json.dumps(parity),flush=True)
    return results['rebuilt']


def response_cells(args, current, arrays):
    """Refresh FIT cell heterogeneity while preserving the frozen control mean.

    Apply (do not fit) frozen control programs to restored-only cells. Reuse
    archived state coefficients on shared cells. Recompute unbalanced OT using
    the unchanged controls and constants. Anchor OT barycenters per perturbation
    to its existing matched-control mean, so E[cell residual] equals the already
    approved restored matched target. This explicit constraint changes neither
    control-state predictions nor gene-shift targets.
    """
    source=args.out/'sources'
    state=load(source/'control_state.npz'); summary=load(source/'matched_control_residuals.npz')
    bank=_load_program_bank(source/'control_program_bank.npz',source/'control_program_bank.json')
    state_meta=panel.read_json(source/'control_state.json')
    assert typed_array_sha256(bank.programs)==state_meta['program_bank_sha256']
    assert typed_array_sha256(state['coefficients'])==state_meta['coefficients_sha256']
    assert bank.programs.shape==(2000,20)
    decoder=arrays['decoder_rebuilt']; coeff=arrays['rebuilt_fit']
    _,singular,vh=np.linalg.svd(coeff.astype(np.float64),full_matrices=False)
    basis=vh[:64].T.astype(np.float32); response_fit=coeff@basis
    gram=(decoder.T@decoder).astype(np.float64)
    encoder=(decoder.astype(np.float64)@np.linalg.inv(gram+.001*np.eye(210))).astype(np.float32)
    gene_to64=(encoder@basis).astype(np.float32)
    response_mean=response_fit.mean(0,keepdims=True); response_std=np.maximum(response_fit.std(0,keepdims=True),1e-6)
    with np.load(args.stack/'response_target_bundle.npz',allow_pickle=False) as z: genes=z['response_gene_ids'].astype(str)
    np.testing.assert_array_equal(summary['response_gene_ids'].astype(str),genes)
    with h5py.File(ATLAS,'r') as h:
        obs=read_elem(h['obs']); var=read_elem(h['var'])
    assert obs.index.is_unique
    fitset=set(current['perts']['fit'].tolist())
    selected=np.flatnonzero(obs['gene'].astype(str).isin(fitset).to_numpy() & obs['qc_pass_minimal'].to_numpy(bool))
    assert len(selected)==202537
    cellids=np.asarray(obs.index[selected],dtype=str); labels=np.asarray(obs.iloc[selected]['gene'],dtype=str)
    sl={str(c):i for i,c in enumerate(state['cell_ids'])}
    shared=np.array([sl.get(str(c),-1) for c in cellids]); missing=np.flatnonzero(shared<0)
    assert len(missing)==5386
    glookup={str(g):i for i,g in enumerate(var['gene_id'])}
    gi=np.array([glookup[g] for g in genes]); ci=np.array([glookup[g] for g in bank.gene_ids])
    projected=np.empty((len(selected),64),np.float32)
    extra_expression=np.empty((len(missing),2000),np.float32)
    missing_lookup={int(row):i for i,row in enumerate(missing)}
    pt=torch.as_tensor(gene_to64,device='cuda')
    # Fancy selection reads only FIT expression rows; no TUNE/HOLD expression.
    with h5py.File(ATLAS,'r') as h:
        for start in range(0,len(selected),1024):
            end=min(start+1024,len(selected))
            block=np.asarray(h['X'][selected[start:end],:],np.float32)
            projected[start:end]=(torch.as_tensor(block[:,gi],device='cuda')@pt).cpu().numpy()
            local=[(i,missing_lookup[i]) for i in range(start,end) if i in missing_lookup]
            for i,j in local: extra_expression[j]=block[i-start,ci]
            if start%(1024*32)==0: print('FIT_EXPRESSION_PROJECTED',start,len(selected),flush=True)
    kernel=prepare_dense_nnls(bank.programs,device='cuda')
    extra=solve_dense_nnls_tensor(torch.as_tensor(extra_expression,device='cuda'),kernel,max_iterations=1500,tolerance=1e-5)
    fitstate=np.empty((len(selected),20),np.float32)
    fitstate[shared>=0]=state['coefficients'][shared[shared>=0]]
    fitstate[missing]=extra.coefficients.cpu().numpy()
    controlmask=state['split_labels'].astype(str)=='control'
    controls=state['coefficients'][controlmask].astype(np.float32)
    both=np.concatenate([controls,fitstate]); cm=np.arange(len(both))<len(controls)
    white=_whiten_on_controls(both,cm,ridge=1e-4)
    wc=torch.as_tensor(white[:len(controls)],device='cuda'); wf=torch.as_tensor(white[len(controls):],device='cuda')
    current_atlas=gap.ROOT/'truth_inputs/K562_essential_slim_log1p.h5ad'
    with h5py.File(current_atlas,'r') as h: current_obs=read_elem(h['obs'])
    current_lookup={str(c):i for i,c in enumerate(current_obs.index)}
    control_rows=np.array([current_lookup[str(c)] for c in state['cell_ids'][controlmask]])
    with FastH5ADLoader(current_atlas) as atlas:
        values=atlas.read_selected(row_idx=control_rows,gene_ids=tuple(genes)).values
    control_projection=torch.as_tensor(values,device='cuda')@pt
    summary_lookup={str(p):i for i,p in enumerate(summary['perturbation_labels'])}
    cfg=MatchedControlTransportConfig()
    bags=np.zeros((1427,192,64),np.float32); masks=np.zeros((1427,192),bool)
    bagids=np.full((1427,192),'',dtype=f'U{max(map(len,cellids))}')
    shifts=[]; mean_errors=[]; parity=[]; counts=[]
    indices={p:np.flatnonzero(labels==p) for p in current['perts']['fit']}
    def match(ix):
        cost=_pairwise_squared_distances(wf[ix],wc)/20.
        tm=torch.full((len(ix),),1./len(ix),device='cuda'); cm=torch.full((len(wc),),1./len(wc),device='cuda')
        plan=_sinkhorn_plan(cost,tm,cm,cfg).plan
        return (plan/plan.sum(1,keepdim=True).clamp_min(1e-30))@control_projection
    for j,p in enumerate(current['perts']['fit']):
        ix=indices[p]; matched=match(ix)
        oldmean=summary['matched_control_means'][summary_lookup[str(p)]]
        anchor=torch.as_tensor(oldmean,device='cuda')@pt
        shift=anchor-matched.mean(0); shifts.append(shift.cpu().numpy())
        residual=torch.as_tensor(projected[ix],device='cuda')-matched-shift
        expected=torch.as_tensor(arrays['matched_restored_fit'][j],device='cuda')@pt
        mean_errors.append(float((residual.mean(0)-expected).abs().max()))
        # Current-population OT replay checks cover every perturbation. The
        # changed ones require a second solve with only their original cells.
        oldix=ix[shared[ix]>=0]
        oldmatched=matched if len(oldix)==len(ix) else match(oldix)
        parity.append(float((oldmatched.mean(0)-anchor).abs().max()))
        selected_local=_select_even_rows(np.arange(len(ix)),192)
        value=((residual.cpu().numpy()-response_mean)/response_std).astype(np.float32)
        bags[j,:len(selected_local)]=value[selected_local]; masks[j,:len(selected_local)]=True
        bagids[j,:len(selected_local)]=cellids[ix[selected_local]]; counts.append(len(ix))
        if j%200==0: print('FIT_MATCHING',j,'old_projection_parity_max',max(parity),'target_mean_error_max',max(mean_errors),flush=True)
    # Projection and averaging are linear but float32 accumulation is not byte
    # exact. Fail before teacher training if mean consistency is not tight.
    diagnostics={'FIT_cells':len(selected),'restored_cells':len(missing),'control_cells':len(controls),
        'FIT_bag_cells':int(masks.sum()),'max_current_OT_projected_mean_error':max(parity),
        'max_restored_residual_projected_mean_error':max(mean_errors),
        'anchor_correction_response64_rms':float(np.sqrt(np.mean(np.array(shifts)**2))),
        'anchor_correction_response64_max':float(np.max(np.abs(shifts))),
        'contract':'recomputed FIT cell OT with frozen control programs, then perturbation-mean anchoring to frozen matched controls',
        'control_programs_refitted':False,'control_predictor_refitted':False,'gene_shift_refitted':False,
        'TUNE_expression_read':False,'HOLD_expression_read':False,'source_atlas_sha256':ATLAS_HASH,
        'teacher_SVD':'uncentered FIT coefficients, no rotation; original uncentered decoder ridge encoder',
        'transport':cfg.model_dump(mode='json')}
    write(args.out/'cell_build.json',diagnostics)
    assert max(parity)<.003, diagnostics
    assert max(mean_errors)<.003, diagnostics
    save(args.out/'response64_bags.npz',bags=bags,masks=masks,cell_ids=bagids,counts=np.array(counts),
        response_basis=basis,response_mean=response_mean,response_std=response_std,gene_to_response64=gene_to64,
        coefficient_encoder=encoder,singular_values=singular,control_anchor_corrections=np.array(shifts),
        fit_control_states=fitstate,fit_cell_ids=cellids,fit_cell_labels=labels)
    print('RESPONSE64_REBUILT',json.dumps(diagnostics),flush=True)


def teacher(args, current, arrays, fam):
    """Current architecture/loss and fixed 40 epochs; no FIT-score selection."""
    b=load(args.out/'response64_bags.npz'); device=current['device']
    base.seed_all(123460); model=PrivilegedTeacher(64,128).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=base.LR,weight_decay=base.WD,fused=True)
    identity=torch.as_tensor(fam['fit'],device=device); bag=torch.as_tensor(b['bags'],device=device); mask=torch.as_tensor(b['masks'],device=device)
    coeff=torch.as_tensor(arrays['rebuilt_fit'],device=device)
    mean=torch.as_tensor(arrays['rebuilt_fit'].mean(0,keepdims=True),device=device); std=torch.as_tensor(np.maximum(arrays['rebuilt_fit'].std(0,keepdims=True),1e-6),device=device); z=(coeff-mean)/std
    decoder=torch.as_tensor(arrays['decoder_rebuilt'],device=device); matched=torch.as_tensor(arrays['matched_restored_fit'],device=device)
    rng=torch.Generator(device=device).manual_seed(123460+91); n=len(coeff); history=[]
    def forward_all():
        keys=[]; predictions=[]
        for st in range(0,n,256):
            k,p=model(identity[st:st+256],bag[st:st+256],mask[st:st+256]); keys.append(k); predictions.append(p)
        return torch.cat(keys),torch.cat(predictions)
    for epoch in range(1,41):
        model.eval()
        with torch.no_grad(): lagged,_=forward_all()
        model.train(); order=torch.randperm(n,generator=rng,device=device); running=np.zeros(4)
        for st in range(0,n,base.BATCH):
            ix=order[st:st+base.BATCH]; key,predz=model(identity[ix],bag[ix],mask[ix]); pred=predz*std+mean
            logits=key@lagged.T/.1; logits[torch.arange(len(ix),device=device),ix]=-1e9
            retr=torch.softmax(logits,1)@coeff
            terms=[F.mse_loss(predz,z[ix]),F.mse_loss(pred@decoder.T,matched[ix]),F.mse_loss((retr-mean)/std,z[ix]),1-base.rowcorr_t(retr,coeff[ix]).mean()]
            loss=terms[0]+terms[1]+terms[2]+.2*terms[3]
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True); opt.step()
            running+=np.array([float(t.detach()) for t in terms])*len(ix)
        row={'epoch':epoch,'FIT_training_terms':dict(zip(('coefficient_MSE_standardized','decoded_gene_MSE','retrieval_MSE_standardized','retrieval_corr_loss'),(running/n).tolist()))}
        if epoch==1 or epoch%5==0:
            model.eval()
            with torch.no_grad():
                keys,predz=forward_all(); logits=keys@keys.T/.1; logits.fill_diagonal_(-1e9); retr=torch.softmax(logits,1)@coeff
                row['FIT_loo_coefficient_rowcorr']=float(base.rowcorr_t(retr,coeff).mean())
            print('ALIGNED_TEACHER',json.dumps(row),flush=True)
        history.append(row)
    model.eval()
    with torch.no_grad(): keys,_=forward_all()
    torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'epoch':40},args.out/'teacher.pt')
    save(args.out/'teacher_keys.npz',keys=keys.cpu().numpy(),coefficient_mean=mean.cpu().numpy(),coefficient_std=std.cpu().numpy())
    write(args.out/'teacher_build.json',{'history':history,'epoch':40,'selection':'fixed predeclared original 40-epoch budget; no FIT/TUNE checkpoint search',
          'TUNE_loss':None,'unavailable_reason':'No privileged TUNE response-cell input is constructed',
          'checkpoint_sha256':base.sha(args.out/'teacher.pt'),'keys_sha256':base.sha(args.out/'teacher_keys.npz')})


def build(args):
    readout.guard()
    original,current,truth=pop.load_current(args)
    gap.replay(argparse.Namespace(out=args.out/'baseline_original'),original)
    arrays=load(args.out/'response_targets.npz'); assert base.sha(args.out/'response_targets.npz')==TARGETS_HASH
    fam=family(args,current,arrays)
    response_cells(args,current,arrays)
    teacher(args,current,arrays,fam)
    write(args.out/'build_complete.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
          'files_sha256':{str(p.relative_to(args.out)):base.sha(p) for p in args.out.glob('*.npz')}})



def resume(args):
    """Reuse completed numerical construction; repair our own pinned metadata."""
    readout.guard()
    source=gap.ROOT/'36295964634-1'
    expected={'family.npz':'e012da7abb71ad96ce67fc316ee3633572803dee81457a450058e29389654ab8',
              'response64_bags.npz':'990db9bef49a404c89b52117f60ab0adc9693ec472d61a7bd93f727dfdbc466d',
              'response_targets.npz':TARGETS_HASH}
    for name,digest in expected.items(): assert base.sha(source/name)==digest
    shutil.copytree(source,args.out)
    # Only this exact artifact was produced by the preceding audited Actions
    # run. Its two pandas string axes were accidentally serialized as object
    # arrays. Convert them once to Unicode; all numeric arrays remain exact.
    with np.load(source/'response64_bags.npz',allow_pickle=True) as z:
        numeric={}; converted={}
        for name in z.files:
            a=z[name]
            if a.dtype.hasobject:
                assert name in ('fit_cell_ids','fit_cell_labels')
                assert all(isinstance(v,str) for v in a.ravel())
                converted[name]=np.asarray(a,dtype=str)
            else: numeric[name]=a
    save(args.out/'response64_bags.npz',**numeric,**converted)
    repaired=load(args.out/'response64_bags.npz')
    for name,a in numeric.items(): np.testing.assert_array_equal(a,repaired[name])
    original,current,_=pop.load_current(args)
    gap.replay(argparse.Namespace(out=args.out/'baseline_resume'),original)
    atlas=gap.ROOT/'truth_inputs/K562_essential_slim_log1p.h5ad'
    expected_atlas='9438ee7004c2f68b2bdeb98a6216b5218a89417d4d95cddce431aaca2f74b45b'
    assert base.sha(atlas)==expected_atlas
    write(args.out/'resume_provenance.json',{'builder_run':'36295964634',
        'builder_source_commit':'2588e2919d2a7e3b3755ebb2d38976e183a82885',
        'source_artifact_hashes':expected,'repair':'Two cell-label arrays converted from object dtype to Unicode; all numerical arrays byte-identical',
        'numeric_max_error':0.,'repaired_bags_sha256':base.sha(args.out/'response64_bags.npz'),
        'current_control_atlas_sha256':expected_atlas,
        'training_source_commit':os.environ['GITHUB_SHA'],'training_run':os.environ['GITHUB_RUN_ID']})
    arrays=load(args.out/'response_targets.npz'); f=load(args.out/'family.npz')
    teacher(args,current,arrays,{s:f['family_'+s] for s in SPLITS})
    write(args.out/'build_complete.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'upstream_builder_run':'36295964634','files_sha256':{str(p.relative_to(args.out)):base.sha(p) for p in args.out.glob('*.npz')}})


def data_for(args,current,arrays,variant):
    data=pop.arm_data(current,arrays,('full','rebuilt','restored','restored',True))
    if variant in ('family','full'):
        fam=load(args.out/'family.npz')
        data['legacy']={s:torch.cat([torch.as_tensor(fam['family_'+s],device='cuda'),current['legacy'][s][:,64:]],1) for s in SPLITS}
    if variant=='full': data['keys']=F.normalize(torch.as_tensor(load(args.out/'teacher_keys.npz')['keys'],device='cuda'),dim=1)
    return data


def checkpoint(args, model, data, variant, seed, epoch, history, truth):
    name=f'{variant}_s{seed}_e{epoch}'; folder=args.out/'arms'/name; folder.mkdir(parents=True)
    model.eval(); predictions,stats=pop.predict(model,data)
    for s in SPLITS: save(folder/(s+'.npz'),**predictions[s])
    torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'epoch':epoch,'seed':seed},folder/'model.pt')
    with torch.no_grad(): losses={s:pop.numeric_terms(learning.terms(model,data,s,{})) for s in ('fit','tune')}
    row={'arm':name,'variant':variant,'seed':seed,'selected_epoch':epoch,'retrained':variant!='response_frozen',
         'changed_components':{'response_frozen':['response210_basis','FIT_donor_values'],'response':['response210_basis','FIT_donor_values','FIT_targets','student'],
              'family':['response210_basis','FIT_donor_values','FIT_targets','Family64_response_SVD64','Family64_grouped_ridge','student','family_similarity'],
              'full':['response210_basis','FIT_donor_values','FIT_targets','Family64_response_SVD64','Family64_grouped_ridge','teacher_response_SVD64','restored_FIT_teacher_bags','teacher','student','family_similarity']}[variant],
         'tune_PD':float(panel.pearson_delta(predictions['tune']['gene_delta'],truth['tune'])),
         'fit_PD':float(panel.pearson_delta(predictions['fit']['gene_delta'],truth['fit'])),
         'coefficient_row_correlation':{s:float(panel.pearson_rows(predictions[s]['coefficients'],data['targets'][s].cpu().numpy()).mean()) for s in ('fit','tune')},
         'loss_terms':losses,'history':list(history),'collapse':frozen.collapse_statistics(model,data),'retrieval':stats,
         'teacher_alignment_fit':float(F.cosine_similarity(torch.as_tensor(predictions['fit']['student_query'],device='cuda'),data['keys'],dim=1).mean()),
         'teacher_alignment_tune':None,'unavailable_diagnostics':{'teacher_alignment_tune':'No privileged TUNE teacher embedding exists; identity loss and total loss unavailable on TUNE'},
         'checkpoint_sha256':base.sha(folder/'model.pt'),'hold_prediction_sha256':base.sha(folder/'hold.npz'),
         'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
         'input_manifest_sha256':base.sha(args.out/'input_manifest.json'),
         'legality':{'FIT_used_for_fitting':variant!='response_frozen','TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,
             'HOLD_response_truth_access_before_freeze':False,'already_frozen_baseline_replay_exception':True},
         'population_contract':'historical_treated_current_controls_v1','control_boundary':'All deployed control states, control predictor inputs, matched means and alpha10000 shift remain frozen'}
    write(folder/'tune_result.json',row)
    print('ALIGNED_TUNE',json.dumps({k:row[k] for k in ('arm','tune_PD','coefficient_row_correlation')}),flush=True)
    return row


def students(args):
    readout.guard(); _,current,truth=pop.load_current(args); arrays=load(args.out/'response_targets.npz')
    complete=panel.read_json(args.out/'build_complete.json')
    for n,h in complete['files_sha256'].items(): assert base.sha(args.out/n)==h
    manifest={**current['hashes'],**{str(args.out/n):h for n,h in complete['files_sha256'].items()},
        str(pop.ROOT/'models/retuned_shift.npz'):base.sha(pop.ROOT/'models/retuned_shift.npz')}
    write(args.out/'input_manifest.json',{'files_sha256':manifest,'source_manifest':panel.read_json(args.out/'source_manifest.json'),
        'response_parent_run':'36291627460','response_parent_viper':'01d9cf70fd89de63389e33db042a6244b6c2e19e2e25fff14ebcada52a0b83c5',
        'build':complete,'frozen_control_config':panel.read_json(pop.CONFIG)})
    records=[]
    for seed in SEEDS:
        for variant in ('response_frozen','response','family','full'):
            if seed!=123460 and variant in ('response','family'): continue
            data=data_for(args,current,arrays,variant)
            if variant=='response_frozen':
                model,_=gap.load_model(seed,data)
                row=checkpoint(args,model,data,variant,seed,16,[],truth); records.append(row)
                if seed==123460:
                    old=load(PARENT/'arms/rebuilt_basis_frozen_student/hold.npz'); new=load(args.out/'arms'/row['arm']/'hold.npz')
                    for k in ('coefficients','gene_delta','student_query','identity_z'): np.testing.assert_array_equal(old[k],new[k])
                continue
            model=gap.pinned.initialize('baseline',seed,data['device'])
            opt=torch.optim.AdamW(model.parameters(),lr=base.LR,weight_decay=base.WD,fused=True)
            rng=torch.Generator(device='cuda').manual_seed(seed+29); history=[]
            epochs=EPOCHS if variant=='full' else (16,)
            for epoch in range(1,max(epochs)+1):
                model.train(); order=torch.randperm(len(data['memory']),generator=rng,device='cuda')
                for start in range(0,len(order),base.BATCH):
                    terms=learning.terms(model,data,'fit',{},order[start:start+base.BATCH]); assert torch.isfinite(terms[0])
                    opt.zero_grad(set_to_none=True); terms[0].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),base.GRAD_CLIP,error_if_nonfinite=True); opt.step()
                model.eval()
                with torch.no_grad(): history.append({'epoch':epoch,**{s:pop.numeric_terms(learning.terms(model,data,s,{})) for s in ('fit','tune')}})
                if epoch in epochs:
                    row=checkpoint(args,model,data,variant,seed,epoch,history,truth); records.append(row)
                    if variant=='response':
                        old=torch.load(PARENT/'arms/rebuilt_basis_retrained/model.pt',map_location='cpu',weights_only=False)['state_dict']
                        error=max(float((v.cpu()-old[k]).abs().max()) for k,v in model.state_dict().items())
                        assert error==0., error
                        write(args.out/'student_parity.json',{'max_parameter_error':error,'parent_run':'36291627460'})
    candidates=[]
    for epoch in EPOCHS:
        rows=[r for r in records if r['variant']=='full' and r['selected_epoch']==epoch]
        assert len(rows)==3
        candidates.append({'epoch':epoch,'mean_tune_PD':float(np.mean([r['tune_PD'] for r in rows]))})
    selected=max(candidates,key=lambda r:r['mean_tune_PD'])
    write(args.out/'tune_freeze.json',{'selection':'maximum mean TUNE PD over three seeds, fully aligned response path only',
        'selected_variant':'full','selected_epoch':selected['epoch'],'checkpoint_curve':candidates,
        'ranking':sorted(candidates,key=lambda r:r['mean_tune_PD'],reverse=True),
        'baseline_mean_tune_PD':float(np.mean([r['tune_PD'] for r in records if r['variant']=='response_frozen'])),
        'all_predictions_frozen':True,'HOLD_truth_opened_for_new_arms':False,
        'hold_prediction_sha256':{r['arm']:r['hold_prediction_sha256'] for r in records}})
    write(args.out/'tune_records.json',records)
    print('ALIGNED_FROZEN',json.dumps(selected),flush=True)


def evaluate(args):
    readout.guard(); freeze=panel.read_json(args.out/'tune_freeze.json'); records=panel.read_json(args.out/'tune_records.json')
    truth=load(args.out/'labels/hold.npz')
    for row in records:
        p=args.out/'arms'/row['arm']/'hold.npz'; assert base.sha(p)==freeze['hold_prediction_sha256'][row['arm']]
        pred=load(p); np.testing.assert_array_equal(pred['perts'],truth['perts'])
        pd=float(panel.pearson_delta(pred['gene_delta'],truth['gene_delta']))
        oldpd=float(panel.pearson_delta(pred['gene_delta'],truth['current_gene_delta']))
        row.update(step02_hold_PD=pd,step03_hold_PD=pd,step03_mode='no additional calibration',
            query_only_hold_PD=float(panel.pearson_delta(pred['gene_delta_q_only'],truth['gene_delta'])),
            original_current_truth_hold_PD=oldpd,delta_hold_vs_response_frozen_canonical=pd-.5877786346026234,
            delta_hold_vs_adopted_control_baseline=pd-pop.BASELINE,delta_hold_vs_original_0574751=oldpd-gap.CURRENT,
            recovered_fraction_remaining=(pd-pop.BASELINE)/(pop.TARGET-pop.BASELINE),
            selected_by_TUNE=row['variant']=='full' and row['selected_epoch']==freeze['selected_epoch'])
        print('ALIGNED_HOLD',json.dumps({k:row[k] for k in ('arm','tune_PD','step02_hold_PD','delta_hold_vs_response_frozen_canonical','selected_by_TUNE')}),flush=True)
    write(args.out/'results.json',records)
    table=['| Arm | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Gain vs response-only canonical | Original-truth HOLD |',
           '|---|---:|---:|---:|---:|---:|']
    for r in records: table.append(f"| {r['arm']} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['delta_hold_vs_response_frozen_canonical']:+.9f} | {r['original_current_truth_hold_PD']:.9f} |")
    (args.out/'results.md').write_text('\n'.join(table)+'\n')


def verify(args):
    readout.guard(); _,current,_=pop.load_current(args); arrays=load(args.out/'response_targets.npz')
    records=panel.read_json(args.out/'results.json'); errors={}
    for row in records:
        data=data_for(args,current,arrays,row['variant']); folder=args.out/'arms'/row['arm']
        assert base.sha(folder/'model.pt')==row['checkpoint_sha256']
        assert base.sha(folder/'hold.npz')==row['hold_prediction_sha256']
        model=gap.pinned.initialize('baseline',row['seed'],data['device'])
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=False)['state_dict']); model.eval()
        predictions,_=pop.predict(model,data)
        for s in SPLITS:
            saved=load(folder/(s+'.npz'))
            for k in ('coefficients','gene_delta','gene_delta_q_only','student_query','identity_z'):
                error=float(abs(predictions[s][k]-saved[k]).max()); errors[f"{row['arm']}/{s}/{k}"]=error
                np.testing.assert_array_equal(predictions[s][k],saved[k])
    # Recompute the saved teacher keys directly from its saved model and bags.
    fam=load(args.out/'family.npz'); b=load(args.out/'response64_bags.npz')
    model=PrivilegedTeacher(64,128).to('cuda'); model.load_state_dict(torch.load(args.out/'teacher.pt',map_location='cuda',weights_only=False)['state_dict']); model.eval()
    keys=[]
    with torch.no_grad():
        for st in range(0,1427,256):
            k,_=model(torch.as_tensor(fam['family_fit'][st:st+256],device='cuda'),torch.as_tensor(b['bags'][st:st+256],device='cuda'),torch.as_tensor(b['masks'][st:st+256],device='cuda')); keys.append(k)
    k=torch.cat(keys).cpu().numpy(); saved=load(args.out/'teacher_keys.npz')['keys']
    np.testing.assert_array_equal(k,saved); errors['teacher_keys']=float(abs(k-saved).max())
    write(args.out/'runner_verification.json',{'verified':True,'max_absolute_error':max(errors.values()),'errors':errors,
          'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})
    print('ALIGNED_VERIFIED',max(errors.values()),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('phase',choices=('prepare','build','resume','students','evaluate','verify')); p.add_argument('--out',type=Path,required=True)
    args=p.parse_args(); readout.guard()
    globals()[args.phase](args)

if __name__=='__main__': main()
