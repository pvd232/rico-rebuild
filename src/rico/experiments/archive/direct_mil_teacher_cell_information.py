"""Isolate missing teacher cell information with all existing inputs frozen."""
from __future__ import annotations
import argparse,os
from pathlib import Path
import h5py,numpy as np,torch
from anndata.io import read_elem
from rico.experiments.archive import direct_mil_teacher_normalization_probe as n
from rico.experiments.archive import direct_mil_crossfit_inputs as i
from rico.config import MatchedControlTransportConfig
from rico.domain.transport_residuals import _whiten_on_controls,_pairwise_squared_distances,_sinkhorn_plan
from rico.data.fast_h5ad import FastH5ADLoader
b,c,R=n.b,n.c,n.R
MODES=('response_complement146','frozen_cell_control20')

def prepare(args):
 b.guard();args.out.mkdir(parents=True,exist_ok=False)
 z=c.load(R/'response64_bags.npz');a=c.load(R/'response_targets.npz');raw=i.WORK/'raw';perts=c.load(R/'descriptor.npz')['perts_fit'];genes=c.load(R/'labels/fit.npz')['response_gene_ids'].astype(str)
 # The first64 input coordinates remain exactly the frozen current bag. New
 # response coordinates complete its210-D coefficient-space orthogonal basis.
 _,singular,vh=np.linalg.svd(a['rebuilt_fit'].astype(np.float64),full_matrices=False);basis=vh.T.astype(np.float32);np.testing.assert_array_equal(basis[:,:64],z['response_basis'])
 projection=(z['coefficient_encoder']@basis[:,64:]).astype(np.float32);scores=a['rebuilt_fit']@basis[:,64:];mean=scores.mean(0,keepdims=True);std=np.maximum(scores.std(0,keepdims=True),1e-6);pt=torch.as_tensor(projection,device='cuda')
 with h5py.File(raw/'historical_atlas.h5ad','r') as h:obs=read_elem(h['obs']);var=read_elem(h['var'])
 selected=np.flatnonzero(obs['gene'].astype(str).isin(set(perts)).to_numpy()&obs['qc_pass_minimal'].to_numpy(bool));ids=np.asarray(obs.index[selected],dtype=str);labels=np.asarray(obs.iloc[selected]['gene'],dtype=str);np.testing.assert_array_equal(ids,z['fit_cell_ids']);np.testing.assert_array_equal(labels,z['fit_cell_labels'])
 lookup={str(g):j for j,g in enumerate(var['gene_id'])};gi=np.array([lookup[g] for g in genes]);projected=np.empty((len(ids),146),np.float32)
 with h5py.File(raw/'historical_atlas.h5ad','r') as h:
  for start in range(0,len(selected),1024):
   stop=min(len(selected),start+1024);block=np.asarray(h['X'][selected[start:stop],:],np.float32)[:,gi];projected[start:stop]=(torch.as_tensor(block,device='cuda')@pt).cpu().numpy()
   if start%32768==0:print('COMPLEMENT_PROJECTED',start,len(ids),flush=True)
 state=c.load(raw/'control_state.npz');summary=c.load(raw/'matched_control_residuals.npz');cmask=state['split_labels'].astype(str)=='control';controls=state['coefficients'][cmask].astype(np.float32);both=np.concatenate([controls,z['fit_control_states']]);white=_whiten_on_controls(both,np.arange(len(both))<len(controls),ridge=1e-4);wc=torch.as_tensor(white[:len(controls)],device='cuda');wf=torch.as_tensor(white[len(controls):],device='cuda')
 with h5py.File(raw/'current_atlas.h5ad','r') as h:co=read_elem(h['obs'])
 clookup={str(cid):j for j,cid in enumerate(co.index)};rows=np.array([clookup[str(cid)] for cid in state['cell_ids'][cmask]])
 with FastH5ADLoader(raw/'current_atlas.h5ad') as atlas:cv=atlas.read_selected(row_idx=rows,gene_ids=tuple(genes)).values
 cp=torch.as_tensor(cv,device='cuda')@pt;sl={str(p):j for j,p in enumerate(summary['perturbation_labels'])};cfg=MatchedControlTransportConfig();extra=np.zeros((1427,192,146),np.float32);ctrl=np.zeros((1427,192,20),np.float32);errors=[]
 for j,p in enumerate(perts):
  ix=np.flatnonzero(labels==p);cost=_pairwise_squared_distances(wf[ix],wc)/20.;tm=torch.full((len(ix),),1./len(ix),device='cuda');cm=torch.full((len(wc),),1./len(wc),device='cuda');plan=_sinkhorn_plan(cost,tm,cm,cfg).plan;matched=(plan/plan.sum(1,keepdim=True).clamp_min(1e-30))@cp
  anchor=torch.as_tensor(summary['matched_control_means'][sl[str(p)]],device='cuda')@pt;residual=torch.as_tensor(projected[ix],device='cuda')-matched-(anchor-matched.mean(0));expected=torch.as_tensor(a['matched_restored_fit'][j],device='cuda')@pt;errors.append(float((residual.mean(0)-expected).abs().max()))
  chosen=c.a._select_even_rows(np.arange(len(ix)),192);np.testing.assert_array_equal(ids[ix[chosen]],z['cell_ids'][j,:len(chosen)]);extra[j,:len(chosen)]=((residual.cpu().numpy()[chosen]-mean)/std).astype(np.float32);ctrl[j,:len(chosen)]=z['fit_control_states'][ix[chosen]]
  if j%250==0:print('COMPLEMENT_OT',j,max(errors),flush=True)
 assert max(errors)<.003,max(errors)
 valid=ctrl[z['masks']];ctrlmean=valid.mean(0,keepdims=True);ctrlstd=np.maximum(valid.std(0,keepdims=True),1e-6);ctrl=(ctrl-ctrlmean)/ctrlstd;ctrl[~z['masks']]=0.
 c.save(args.out/'transforms.npz',response_basis=basis,response_projection=projection,response_mean=mean,response_std=std,control_mean=ctrlmean,control_std=ctrlstd)
 for mode,new in zip(MODES,(extra,ctrl)):
  bag=np.concatenate([z['bags'],new],2).astype(np.float32);np.testing.assert_array_equal(bag[:,:,:64],z['bags']);c.save(args.out/'teachers'/mode/'bags.npz',bags=bag,masks=z['masks'],cell_ids=z['cell_ids'])
 c.write(args.out/'protocol.json',{'variants':MODES,'student_seed':123460,'teacher_epoch':10,'student_epoch':16,'selection':'canonical TUNE gain>=.0002 triggers two extra seed confirmation; otherwise stop each input branch',
  'response_probe':'Complete64-D privileged response input to210 using its orthogonal146-D complement; same FIT-only basis and projection, first64 coordinates byte-identical',
  'control_probe':'Append existing frozen FIT cell control-program coordinates; no control program, cluster predictor, ctrl19, matched-control target or gene shift refit',
  'initialization':'Copy every existing teacher weight; new input columns start at zero. Same seeded optimizer and batch order.',
  'differences_from_historical':'Tests available information under current normalization/objective/teacher10 and conditioning, not an exact historical230-D teacher port',
  'max_projected_mean_error':max(errors),'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
  'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False,
  'inputs':{p.name:c.base.sha(p) for p in (R/'response64_bags.npz',R/'response_targets.npz',raw/'control_state.npz',raw/'matched_control_residuals.npz')},'raw_source_receipts':c.panel.read_json(i.WORK/'raw_sources.json')})

def teachers(args):
 b.guard()
 for mode in MODES:
  folder=args.out/'teachers'/mode;z=c.load(folder/'bags.npz');n.fit_teacher(z['bags'],z['masks'],folder)

def students(args):
 old=n.MODES;n.MODES=MODES
 try:n.students(args)
 finally:n.MODES=old
 rows=c.panel.read_json(args.out/'tune_records.json')
 for r in rows:r['changed_components']=['teacher.cell_information.'+r['variant']]
 c.write(args.out/'tune_records.json',rows)

def evaluate(args):n.evaluate(args)

def verify(args):
 n.verify(args)
 for mode in MODES:
  folder=args.out/'teachers'/mode;z=c.load(folder/'bags.npz');model=n.teacher_model(z['bags'].shape[2]);model.load_state_dict(torch.load(folder/'teacher.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval();identity=torch.as_tensor(c.load(R/'family.npz')['family_fit'],device='cuda');bag=torch.as_tensor(z['bags'],device='cuda');mask=torch.as_tensor(z['masks'],device='cuda');keys=[]
  with torch.no_grad():
   for start in range(0,len(identity),256):keys.append(model(identity[start:start+256],bag[start:start+256],mask[start:start+256])[0])
  np.testing.assert_array_equal(torch.cat(keys).cpu().numpy(),c.load(folder/'keys.npz')['keys'])
 c.write(args.out/'teacher_verification.json',{'verified':True,'maximum_absolute_error':0.,'no_fitting':True})

def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=('prepare','teachers','students','evaluate','verify'));p.add_argument('--out',type=Path,required=True);p.add_argument('--confirm');args=p.parse_args();globals()[args.phase](args)
if __name__=='__main__':main()
