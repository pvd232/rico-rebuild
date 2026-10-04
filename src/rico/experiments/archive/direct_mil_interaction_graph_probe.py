"""Matched Interaction112 topology substitution; reuse the selected cell teacher."""
from __future__ import annotations

import argparse
import gc
import os
import socket
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_cell_augmentation as a

x, r, c, stage, recipe = a.x, a.r, a.c, a.stage, a.recipe
ORIGINAL_LOAD = x.load
PARENT = stage.ROOT/'direct_mil_cell_augmentation/36628150383-1'
CONFIRM = stage.ROOT/'direct_mil_cell_augmentation/36628492055-1'
ARM = 'mean_cells_farthest192'
ACTIVE_OUT = None


def paired_root(seed):
    return PARENT if seed == 123460 else CONFIRM


@torch.no_grad()
def build(args):
    args.out.mkdir(parents=True, exist_ok=True)
    refs = {}
    x.cloud_file(r.SOURCE.parent, 'expanded/graph.pt', refs, 'cloud_results.ref.json')
    old = torch.load(r.SOURCE/'graph.pt', map_location='cuda', weights_only=True)
    ctx, fit, _, _ = ORIGINAL_LOAD(r.SOURCE)
    n = len(old['family']); nf = len(fit['memory'])
    identity = torch.empty((n,176),device='cuda')
    text = torch.empty((n,64),device='cuda')
    roots = {s:old['nodes'][s][:,0] for s in x.SPLITS}
    assert torch.equal(torch.cat(list(roots.values())).sort().values,torch.arange(n,device='cuda'))
    for s in x.SPLITS:
        identity[roots[s]] = ctx['student_features'][s]
        text[roots[s]] = old['graph'][s]['text'][:,0]
    torch.testing.assert_close(identity[:,:64],old['family'],rtol=0,atol=0)
    # Recover GenePT by global node ID, then gather it at the NEW node positions.
    for s in x.SPLITS:
        torch.testing.assert_close(text[old['nodes'][s]],old['graph'][s]['text'],rtol=0,atol=0)
    normalized = F.normalize(identity[:,64:],dim=1)
    sim = normalized@normalized.T
    sim.fill_diagonal_(-torch.inf)
    cosine, neighbors = sim.topk(4,dim=1)
    weights = cosine.clamp_min(0).pow(.35)
    weights /= weights.sum(1,keepdim=True).clamp_min(1e-8)
    assert not (neighbors == torch.arange(n,device='cuda')[:,None]).any()
    nodes, graphs = {}, {}
    for s in x.SPLITS:
        root = roots[s]; child = neighbors[root]
        nodes[s] = torch.cat((root[:,None],child,neighbors[child].flatten(1)),1)
        graphs[s] = dict(text=text[nodes[s]],root_weight=weights[root],child_weight=weights[child])
    episode = x.SplitEpisodeGraph({'graph':graphs},old['family'],nodes,old['values'])
    graphs['fit'] = episode.build(torch.arange(nf,device='cuda'))
    for s in ('tune','hold'):
        local = nodes[s]; top = episode.similarity[local].topk(16,dim=-1)
        proxy = ((top.values/.18).softmax(-1)[...,None]*old['values'][top.indices]).sum(2)
        row = episode.row[local]; observed = row >= 0
        assert not observed[:,0].any()
        graphs[s].update(seed=torch.where(observed[...,None],old['values'][row.clamp_min(0)],proxy),observed=observed)
    episode.template = graphs['fit']
    idx = torch.arange(64,device='cuda')
    hidden = episode.hide(idx,torch.Generator(device='cuda').manual_seed(123460+8871))
    before = episode.build(idx,hidden); altered = old['values'].clone(); altered[hidden] += 1000
    after = episode.build(idx,hidden,altered)
    assert torch.equal(before['seed'],after['seed'])
    for k,v in episode.build(idx).items():
        torch.testing.assert_close(v,graphs['fit'][k][idx],rtol=0,atol=0)
    bundle = dict(graph=graphs,nodes=nodes,family=old['family'],values=old['values'])
    torch.save(stage.cpu(bundle),args.out/'interaction_graph.pt')
    stats = {}
    for s in x.SPLITS:
        shared=(old['nodes'][s][:,1:5,None] == nodes[s][:,None,1:5]).any(2).sum(1)
        stats[s]=dict(mean_shared_neighbors_of4=float(shared.float().mean()),identical_neighbor_fraction=float((shared==4).float().mean()),
                      original_observed_fraction=float(old['graph'][s]['observed'].float().mean()),
                      interaction_observed_fraction=float(graphs[s]['observed'].float().mean()),
                      rows_without_positive_weight=int((graphs[s]['root_weight'].sum(1)==0).sum()))
    a.register();cfg=r.ARMS[ARM]
    keys_path=x.cloud_file(PARENT,'teacher_cell_farthest192/keys.npz',refs,'cloud_results.ref.json')
    keys=x.tensor(c.load(keys_path)['keys'])
    shift_path=x.cloud_file(r.CALIBRATED,'shift_100.npz',refs,'cloud_results.ref.json')
    shift=c.load(shift_path); baseline=[]
    for seed in args.seeds:
        model=r.model_for(seed,cfg,fit).eval()
        for s in x.SPLITS:
            old_query=model.query(ctx['student_features'][s],ctx['graph'][s])
            new_query=model.query(ctx['student_features'][s],graphs[s])
            torch.testing.assert_close(old_query,new_query,rtol=0,atol=0)
        root=paired_root(seed)
        assert c.panel.read_json(root/'runner_verification.json')['verified']
        path=x.cloud_file(root,f'{ARM}/s{seed}/model.pt',refs,'cloud_results.ref.json')
        model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True)['state_dict'])
        pred=a.current_predictions(model,ctx,keys,shift)
        row=c.panel.read_json(x.cloud_file(root,f'{ARM}/s{seed}/result.json',refs,'cloud_results.ref.json'))
        assert row['teacher_keys_sha256']==c.base.sha(keys_path)
        for s in ('tune','hold'):
            saved=x.cloud_file(root,f'{ARM}/s{seed}/current_policy/{s}.npz',refs,'cloud_results.ref.json')
            for name,value in c.load(saved).items():np.testing.assert_array_equal(pred[s][name],value)
        baseline.append(dict(seed=seed,tune_PD=row['current_policy']['tune_PD'],hold_PD=row['current_policy']['hold_PD'],
                             checkpoint_sha256=row['checkpoint_sha256'],teacher_keys_sha256=row['teacher_keys_sha256'],replay_error=0.))
        del model
    contract=dict(source_commit=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        intervention='Use saved biological Interaction112 cosine top4 instead of spectral128; positive cosine power0.35, two hops unchanged',
        graph_sha256=c.base.sha(args.out/'interaction_graph.pt'),input_hashes=refs,baseline=baseline,topology=stats,
        teacher='Reused selected farthest192 full240 teacher; all-cell final keys',teacher_keys_sha256=c.base.sha(keys_path),
        preserved=['direct176 identity','GenePT64 per global node','response64 seeds','Family64 KNN16/T0.18','20% withholding',
                   'C304 metric','noise0.6','16 epochs','all-cell reliability','temperature multiplier0.975/gain2/shift100'],
        initial_query_parity=0.,hidden_response_poison_invariant=True,production_pointer_changed=False,
        inference_requires_spectral_embedding=False,ancestral_node_index_and_text_carrier='Pinned graph.pt; copied spectral neighbors/weights are not used by the replacement')
    c.write(args.out/'graph_protocol.json',contract)
    recipe.emit('INTERACTION_GRAPH_READY',dict(topology=stats,baseline=baseline))
    del old,ctx,fit,bundle,graphs,episode
    gc.collect();torch.cuda.empty_cache()


def load(out):
    ctx,fit,bags,_=ORIGINAL_LOAD(out)
    path=ACTIVE_OUT/'interaction_graph.pt'
    assert c.base.sha(path)==c.panel.read_json(ACTIVE_OUT/'graph_protocol.json')['graph_sha256']
    z=torch.load(path,map_location='cuda',weights_only=True)
    ctx['graph']=z['graph']
    return ctx,fit,bags,x.SplitEpisodeGraph(ctx,z['family'],z['nodes'],z['values'])


def comparison(args):
    contract=c.panel.read_json(args.out/'graph_protocol.json')
    bases={v['seed']:v for v in contract['baseline']};rows=[]
    for v in c.panel.read_json(args.out/'results.json'):
        b=bases[v['seed']];assert v['teacher_keys_sha256']==b['teacher_keys_sha256']
        rows.append(dict(seed=v['seed'],baseline=b,interaction={s:v['current_policy'][s+'_PD'] for s in ('tune','hold')},
                         delta={s:v['current_policy'][s+'_PD']-b[s+'_PD'] for s in ('tune','hold')}))
    result=dict(rows=rows,mean_delta={s:float(np.mean([v['delta'][s] for v in rows])) for s in ('tune','hold')},
                mean_HOLD=float(np.mean([v['interaction']['hold'] for v in rows])),no_ensemble=True)
    c.write(args.out/'comparison.json',result);recipe.emit('INTERACTION_COMPARISON',result)


def main():
    global ACTIVE_OUT
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('run','verify'))
    p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[123460])
    args=p.parse_args();args.cell_cache=stage.ROOT/'direct_mil_cell_augmentation/36624919769-1'
    args.cell_teacher_cache=PARENT;args.full_cell_statistics=True;args.arms=[ARM]
    assert os.environ.get('GITHUB_ACTIONS')=='true' and socket.gethostname()=='mantra-rico-l4'
    assert torch.cuda.is_available() and 'L4' in torch.cuda.get_device_name(0)
    c.base.seed_all(123460);stage.d.PRESERVE_QUERY_CORE=True;torch.backends.mha.set_fastpath_enabled(False)
    ACTIVE_OUT=args.out
    if args.phase=='run':build(args)
    x.load=load
    # Sampling is unchanged and already audited; no repeated sampler diagnostics.
    a.sampling_diagnostics=lambda *_:None
    if args.phase=='run':a.run(args);comparison(args)
    else:
        protocol=c.panel.read_json(args.out/'graph_protocol.json')
        for path,sha in protocol['input_hashes'].items():assert c.base.sha(Path(path))==sha,path
        a.verify(args)
        verification=c.panel.read_json(args.out/'runner_verification.json')
        verification.update(interaction_graph_sha256=protocol['graph_sha256'],baseline_replay_error=0.,teacher_retrained=False)
        c.write(args.out/'runner_verification.json',verification)


if __name__=='__main__':main()
