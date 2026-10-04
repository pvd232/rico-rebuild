"""Audit a fixed fresh-training endpoint without fitting or selecting a model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from scipy import sparse
from rico.domain.archive.mechanism_activity import MechanismActivity


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def summary(x):
    x = np.asarray(x, dtype=float)
    if not len(x):
        return dict(n=0)
    return dict(n=len(x), mean=float(x.mean()), quantiles={
        str(q):float(np.quantile(x,q)) for q in (0.,.1,.25,.5,.75,.9,1.)},
        exact_zero=int((x==0).sum()))


def paired(a,b,mask=None):
    d = np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    if mask is not None:
        d = d[mask]
    if not len(d):
        return dict(n=0)
    rng = np.random.default_rng(460162)
    boot = d[rng.integers(len(d),size=(4000,len(d)))].mean(1)
    return dict(n=len(d),mean_delta=float(d.mean()),median_delta=float(np.median(d)),
        positive=int((d>0).sum()),negative=int((d<0).sum()),
        perturbation_bootstrap_95=[float(v) for v in np.quantile(boot,[.025,.975])])


def structural_depth(graph,maximum=12):
    n = len(graph['state_ids'])
    pairs = [graph[f'edge_{i}_index'] for i in range(len(graph['relation_names']))]
    ix = np.concatenate(pairs,axis=1)
    reverse = sparse.coo_matrix((np.ones(ix.shape[1],bool),ix),shape=(n,n)).tocsr()
    ix = np.stack((graph['seed_query'],graph['seed_node']))
    seed = sparse.coo_matrix((np.ones(ix.shape[1],bool),ix),
        shape=(len(graph['hgnc_ids']),n)).tocsr()
    reached = np.zeros(n,bool)
    for i in range(len(graph['output_relations'])):
        reached[graph[f'output_{i}_index'][0]]=True
    depth = np.full(len(graph['hgnc_ids']),-1,np.int32)
    for d in range(maximum+1):
        covered=(seed@reached)|reached[graph['query_gene_nodes']]
        depth[(depth<0)&covered]=d
        reached |= reverse@reached
    np.testing.assert_array_equal(depth>=0,graph['coverage'])
    return depth


@torch.no_grad()
def activity_snapshot(graph,state,depth=12):
    model=MechanismActivity(graph)
    selected={k.removeprefix('activity.'):v for k,v in state.items() if k.startswith('activity.')}
    model.load_state_dict(selected,strict=True)
    model.eval()
    raw_rms=[];bounded_rms=[]
    for rows in torch.arange(model.n_queries,device='cuda').split(64):
        raw=model.raw_outputs(rows,depth=depth)
        bounded=model.bound_outputs(raw)
        raw_rms.append(raw.square().mean(1).sqrt().cpu().numpy())
        bounded_rms.append(bounded.square().mean(1).sqrt().cpu().numpy())
    info=dict(propagation_rho=float(.8*model.propagation_logit.sigmoid()),
        relation_coefficients={name:float(value) for name,value in zip(model.names,model.coefficients())},
        calibration=model.calibration.cpu().tolist(),
        process_gain=summary(model.source_gains()[model.is_process].cpu().numpy()))
    del model
    torch.cuda.empty_cache()
    return np.concatenate(raw_rms),np.concatenate(bounded_rms),info


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--training',type=Path,required=True)
    p.add_argument('--graph',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    result=json.loads((a.training/'fresh_training.json').read_text())
    assert result['status']=='complete' and result['completed_epochs']==16
    assert sha(a.graph)==result['graph_sha256']
    graph=dict(np.load(a.graph,allow_pickle=False))
    depth=structural_depth(graph)
    checkpoints={}
    for label in result['arms']:
        path=a.training/(label+'_latest.pt')
        assert sha(path)==result['arms'][label]['checkpoint_sha256']
        saved=torch.load(path,map_location='cpu',weights_only=True)
        assert saved['epoch']==16 and saved['fresh_predictor_initialization']
        assert saved['input_manifest_sha256']==result['input_manifest_sha256']
        checkpoints[label]=saved
    initial_path=a.training/'fresh_initialization.pt'
    assert sha(initial_path)==result['fresh_initialization_sha256']
    initial=torch.load(initial_path,map_location='cpu',weights_only=True)
    assert initial['training_updates']==0
    audit=dict(training_run_id=result['run_id'],training_code_revision=result['code_revision'],
        analysis_code_revision=os.environ['GITHUB_SHA'],
        input_manifest_sha256=result['input_manifest_sha256'],
        graph_sha256=result['graph_sha256'],structural={},paired={},activity={},
        caveats=[
            'Structural reachability is an upper bound; it ignores sign cancellation and joint component requirements.',
            'Bootstrap resamples perturbation identities in one fixed split and seed; it is not seed uncertainty or independent biological replication.',
            'Terminal shuffling preserves per-query channel coverage and norms, not every output gene incoming degree.',
            'Raw and bounded activity RMS quantify graph signal, not final prediction influence. The training record reports checkpoint-disabled prediction influence.',
            'HOLD has been repeatedly inspected and remains development evidence.',
            'No fitting, checkpoint selection, or model update is performed by this audit.'])
    scores={label:dict(np.load(a.training/(label+'_epoch16_scores.npz'),allow_pickle=False)) for label in result['arms']}
    for split in ('tune','hold'):
        mask=graph['splits']==split
        depths=depth[mask]
        for label in scores:
            assert len(scores[label][split])==mask.sum()
        audit['structural'][split]=dict(n=int(mask.sum()),covered=int((depths>=0).sum()),
            shortest_depth_counts={str(d):int((depths==d).sum()) for d in range(-1,13)})
        audit['paired'][split]={}
        for other in ('heterogeneous_baseline','target_shuffled'):
            audit['paired'][split]['real_minus_'+other]={name:paired(scores['real'][split],scores[other][split],m)
                for name,m in [('all',None),('reachable',depths>=0),('unreachable',depths<0),
                    ('depth_0_to_2',(depths>=0)&(depths<=2)),('depth_3_to_12',depths>=3)]}
    fit=graph['splits']=='fit'
    audit['structural']['fit']=dict(n=int(fit.sum()),covered=int((depth[fit]>=0).sum()),
        shortest_depth_counts={str(d):int((depth[fit]==d).sum()) for d in range(-1,13)})
    arrays=dict(perturbations=graph['perturbations'],hgnc_ids=graph['hgnc_ids'],
        splits=graph['splits'],structural_depth=depth,output_relations=graph['output_relations'])
    for label,state in [('initial',initial['state_dict']),('real_final',checkpoints['real']['state_dict']),
                        ('shuffled_final',checkpoints['target_shuffled']['state_dict'])]:
        raw,bounded,info=activity_snapshot(graph,state)
        assert np.isfinite(raw).all() and np.isfinite(bounded).all()
        arrays[label+'_raw_channel_rms']=raw
        arrays[label+'_bounded_channel_rms']=bounded
        audit['activity'][label]=dict(parameters=info,by_split={})
        for split in ('fit','tune','hold'):
            mask=graph['splits']==split
            rms=np.sqrt((bounded[mask]**2).mean(1))
            ref=np.sqrt((bounded[fit]**2).mean(1))
            ref=np.median(ref[depth[fit]>=0])
            audit['activity'][label]['by_split'][split]=dict(
                active_FIT_median_RMS=float(ref),
                bounded_RMS_by_structural_depth={str(d):summary(rms[depth[mask]==d]) for d in range(-1,13)},
                bounded_RMS_all=summary(rms),
                bounded_RMS_reachable=summary(rms[depth[mask]>=0]),
                reachable_below_one_percent_active_FIT_median=int(((depth[mask]>=0)&(rms<.01*ref)).sum()),
                by_channel={str(name):summary(bounded[mask,i]) for i,name in enumerate(graph['output_relations'])})
    movement={}
    for name,value in checkpoints['real']['state_dict'].items():
        if name.startswith('activity.') and name in initial['state_dict'] and value.is_floating_point():
            change=value-initial['state_dict'][name]
            movement[name]=dict(initial_norm=float(initial['state_dict'][name].norm()),
                final_norm=float(value.norm()),change_norm=float(change.norm()),max_change=float(change.abs().max()))
    audit['activity_parameter_changes']=movement
    np.savez_compressed(a.out/'per_query_activity_audit.npz',**arrays)
    for split in ('tune','hold'):
        mask=graph['splits']==split
        ix=np.flatnonzero(mask)
        rows=[]
        for local,global_i in enumerate(ix):
            rows.append(dict(perturbation=str(graph['perturbations'][global_i]),hgnc_id=str(graph['hgnc_ids'][global_i]),
                structural_depth=int(depth[global_i]),
                scores={label:float(scores[label][split][local]) for label in scores},
                real_activity_RMS=float(np.sqrt((arrays['real_final_bounded_channel_rms'][global_i]**2).mean()))))
        (a.out/(split+'_per_perturbation.json')).write_text(json.dumps(rows,indent=2)+'\n')
    # Standard plotting only; no outcome-based choice of axis or checkpoint.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,3.6),constrained_layout=True)
    for label,arm in result['arms'].items():
        epochs=[v['epoch'] for v in arm['history']]
        for axis,split in zip(axes[:2],('tune','hold')):
            axis.plot(epochs,[v['scores'][split+'_PD'] for v in arm['history']],label=label)
            axis.set(xlabel='Complete FIT epochs',ylabel='Mean perturbation correlation',title=split.upper(),xticks=[1,4,8,12,16])
        if label!='heterogeneous_baseline':
            axes[2].plot(epochs,[100*v['activity_relative_FIT_RMS'] for v in arm['history']],label=label)
    axes[1].axhline(.6188527199180677,color='black',ls=':',lw=1,label='Historical reference')
    axes[2].set(xlabel='Complete FIT epochs',ylabel='% of fixed FIT response RMS',title='Activity prediction influence',xticks=[1,4,8,12,16])
    for ax in axes:
        ax.grid(alpha=.2);ax.legend(fontsize=6)
    fig.savefig(a.out/'learning_curves.png',dpi=160);fig.savefig(a.out/'learning_curves.svg')
    audit['seconds']=time.perf_counter()-started
    (a.out/'fresh_analysis.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('FRESH_ANALYSIS_RESULT '+json.dumps(audit),flush=True)
    print('FRESH_CURVE_SVG '+json.dumps((a.out/'learning_curves.svg').read_text()),flush=True)


if __name__=='__main__':
    main()
