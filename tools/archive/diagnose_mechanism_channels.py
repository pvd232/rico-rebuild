"""Capped checkpoint-only audit of all terminal activity channels."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from diagnose_decoder_pressure import load_environment,load_model,coefficient_query,j,mechanisms,prepare
from rico.domain.archive.mechanism_channel_audit import channel_predictions


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for name in ('run','graph-run','regulatory-assets','out'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    env=load_environment(a,'training_probe.json')
    training,graph,ctx,fit,ep,keys,shift,truth,offsets=env
    model,cfg,saved=load_model(a,env,checkpoint_suffix='_probe');model.eval()
    assert model.activity.enabled and not model.activity.shuffled
    head=model.shared_decoder;channels=model.activity.outputs
    names=['full','off']+[f'{kind}_{c}' for c in range(len(channels)) for kind in ('drop','only','only_shuffled','shuffle')]
    lookup={name:i for i,name in enumerate(names)}
    monitor=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    wp,wm=head.output.weight.chunk(2,-1)
    gain=(.5*(wp-wm)@head.input.weight[:,head.basis.shape[1]:]).flatten()*head.output_scale*head.activity_scale
    result=dict(status='in_progress',execution={k:os.environ.get(k) for k in ('GITHUB_SHA','GITHUB_RUN_ID','GITHUB_RUN_ATTEMPT')},
        source_run=str(a.run),checkpoint_sha256=training['arms']['real']['checkpoint_sha256'],graph_sha256=training['graph_sha256'],
        channels=list(channels),effective_linear_channel_gain=gain.cpu().tolist(),channel_calibration=model.activity.calibration.cpu().tolist(),
        protocol=dict(checkpoint='real_probe.pt',training_updates=0,FIT='All 1703 queries; self donor excluded; no artificial hiding/noise',
            interventions='full, all terminal channels off, and drop/only/only target-shuffled/full target-shuffled for every channel',
            shuffle='Saved seed-91517 gene permutation; per-query/channel input norm and support count unchanged',
            scope='Terminal activity inputs only; all upstream graph states, AG backbone and nonlinear decoder fixed',
            selection='Descriptive checkpoint audit; no selected/retrained model. Repeatedly inspected HOLD is development evidence',
            execution='CUDA resident input graph and readout; retrieve and propagate once per query; four readouts batched per channel; no per-channel graph reruns'),
        splits={},parity={})
    arrays={};permutation=model.activity.null_output_permutation
    setup=time.perf_counter();result['setup_seconds']=setup-start
    print('CHANNEL_PROGRESS '+json.dumps(dict(phase='loaded',seconds=setup-start)),flush=True)
    for split in j.x.SPLITS:
        tick=time.perf_counter();n=len(ctx['perts'][split]);genes=len(graph['output_genes'])
        scores=torch.empty((len(names),n),device='cuda',dtype=torch.float64)
        rms_off=torch.empty_like(scores,dtype=head.input.weight.dtype);rms_full=torch.empty_like(rms_off)
        channel_rms=torch.empty((n,len(channels)),device='cuda')
        channel_support=torch.empty((n,len(channels)),device='cuda',dtype=torch.int64)
        for ix in torch.arange(n,device='cuda').split(128):
            if split=='fit':co,_=coefficient_query(model,ctx,ep,keys,ix)
            else:
                identity=ctx['student_features'][split][ix];desc=prepare(ep,ep.roots[split][ix])
                query=model.query(identity,desc);old=model.log_temperature.clone()
                model.log_temperature.add_(np.log(j.a.POLICY['temperature_multiplier']))
                try:co,_=model.retrieve(query,identity,ctx['student_features']['fit'],keys,ctx['memory'])
                finally:model.log_temperature.copy_(old)
            activity=mechanisms(model,ix+offsets[split])
            channel_rms[ix]=activity.square().mean(1).sqrt()
            channel_support[ix]=(activity.abs()>1e-12).sum(1)
            for local in torch.arange(len(ix),device='cuda').split(32):
                rows=ix[local];target=truth[split][rows];off=shift[split][rows]
                for labels,predictions in channel_predictions(head,co[local],activity[local],permutation):
                    if labels[0]=='full':
                        full_prediction,off_prediction=predictions.unbind(0)
                        if not result['parity']:
                            direct=head(co[local],activity[local])
                            error=float((direct-full_prediction).abs().max())
                            result['parity']['cached_full_max_abs_error']=error
                            torch.testing.assert_close(direct,full_prediction,rtol=2e-4,atol=2e-6)
                    indices=torch.as_tensor([lookup[label] for label in labels],device='cuda')
                    shape=predictions.shape
                    pd=j.r.row_pd((predictions+off).reshape(-1,genes),target.expand(shape).reshape(-1,genes)).reshape(shape[:2])
                    scores[indices[:,None],rows[None]]=pd
                    rms_off[indices[:,None],rows[None]]=(predictions-off_prediction).square().mean(-1).sqrt()
                    rms_full[indices[:,None],rows[None]]=(predictions-full_prediction).square().mean(-1).sqrt()
            del co,activity
        assert torch.isfinite(scores).all()
        if split=='fit':
            actual=scores[lookup['full'],monitor].mean();actual_off=scores[lookup['off'],monitor].mean()
        else:actual=scores[lookup['full']].mean();actual_off=scores[lookup['off']].mean()
        for name,value,reference in [('full',actual,training['arms']['real']['after'][split+'_PD']),
                                      ('off',actual_off,training['arms']['real']['mechanism_disabled'][split+'_PD'])]:
            error=abs(float(value)-reference);result['parity'][split+'_'+name+'_score_error']=error
            assert error<3e-7,(split,name,float(value),reference)
        s=scores.cpu().numpy();r0=rms_off.cpu().numpy();rf=rms_full.cpu().numpy()
        cr=channel_rms.cpu().numpy();cs=channel_support.cpu().numpy()
        arrays.update({split+'_PD':s,split+'_rms_off':r0,split+'_rms_full':rf,split+'_channel_rms':cr,split+'_channel_support':cs})
        def summary(label,mask=None):
            i=lookup[label];mask=np.ones(n,bool) if mask is None else mask
            return dict(PD=float(s[i,mask].mean()),delta_full=float((s[i,mask]-s[0,mask]).mean()),
                        delta_off=float((s[i,mask]-s[1,mask]).mean()),prediction_RMS_vs_off=float(np.sqrt(np.mean(r0[i,mask]**2))),
                        prediction_RMS_vs_full=float(np.sqrt(np.mean(rf[i,mask]**2)))) if mask.any() else None
        result['splits'][split]=dict(queries=n,full=summary('full'),off=summary('off'),channels={})
        for c,channel in enumerate(channels):
            active=cr[:,c]>1e-12
            row=dict(active_queries=int(active.sum()),activity_RMS=float(np.sqrt(np.mean(cr[:,c]**2))),
                mean_target_count_active=float(cs[active,c].mean()) if active.any() else 0.,
                interventions={kind:summary(f'{kind}_{c}') for kind in ('drop','only','only_shuffled','shuffle')},
                active_only={kind:summary(f'{kind}_{c}',active) for kind in ('drop','only','only_shuffled','shuffle')},
                real_minus_shuffled_alone=float((s[lookup[f'only_{c}']]-s[lookup[f'only_shuffled_{c}']]).mean()),
                real_minus_shuffled_in_full=float((s[0]-s[lookup[f'shuffle_{c}']]).mean()))
            result['splits'][split]['channels'][channel]=row
        print('CHANNEL_PROGRESS '+json.dumps(dict(phase=split,seconds=time.perf_counter()-tick,full_PD=float(s[0].mean()),off_PD=float(s[1].mean()))),flush=True)
    result.update(status='complete',seconds=time.perf_counter()-start,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    (a.out/'channel_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    # Per-query derived data stays in the Actions artifact, never committed.
    np.savez_compressed(a.out/'channel_scores.npz',interventions=np.array(names),channels=np.array(channels),**arrays)
    print('CHANNEL_RESULT '+json.dumps(result),flush=True)


if __name__=='__main__':main()
