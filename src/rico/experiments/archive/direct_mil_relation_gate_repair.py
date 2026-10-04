"""Three-seed, gate-only repair of the saved GenePT heterogeneous graph.

The repaired gate uses v.T LeakyReLU(W h_i + W m_ir). Wq=Wm is a
parameter-constrained special case; all encoder initialization outside the gate
is bit-identical to the original. No production model is promoted here.
"""
from __future__ import annotations
import argparse
import json
import os
import platform
import shutil
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_unified_encoder_panel as panel

ORIGINAL_ENCODER = panel.UnifiedEncoder
ORIGINAL = panel.base.EXP / 'unified_encoder_panel/36160635802-1'
ARM = 'genept_hetero'
EXPECTED_PANEL_SHA = '68bae69f17c20a008d979201533af5abe314414ff582bab2388a9a60bbf233e3'


class RepairedEncoder(ORIGINAL_ENCODER):
    def __init__(self, dimensions, relations):
        super().__init__(dimensions, relations)
        if self.relations:
            # Constructing the original class first preserves all other random
            # initializations, including the subsequent graph_update MLP.
            original_weight = self.channel_score.weight.detach()[:, 128:].clone()
            with torch.random.fork_rng(devices=[]):
                self.channel_score = nn.Linear(128, 1, bias=False)
            with torch.no_grad():
                self.channel_score.weight.copy_(original_weight)

    def forward(self, features, masks, adjacency):
        blocks = []
        for name in self.modalities:
            mask = masks[name][:, None].to(features[name].dtype)
            blocks.extend((self.blocks[name](features[name] * mask) * mask, mask))
        node = self.fusion(torch.cat(blocks, dim=1))
        if self.relations:
            projected_self = self.channel_projection(node)
            messages = torch.stack([self.channel_projection(self.messages[r](node, adjacency[r]))
                                    for r in self.relations], dim=1)
            scores = self.channel_score(F.leaky_relu(projected_self[:, None] + messages,
                                                     negative_slope=.2)).squeeze(-1)
            channels = F.softmax(scores, dim=1)
            node = self.graph_update((channels[:, :, None] * messages).sum(1))
        return node


def set_variant(repaired):
    panel.UnifiedEncoder = RepairedEncoder if repaired else ORIGINAL_ENCODER


def gate_test():
    """A query change must change relative preferences, and receive gradient."""
    q = torch.tensor([[-1.5, 1.5]], dtype=torch.float64, requires_grad=True)
    msg = torch.tensor([[[-1., 2.], [2., -1.]]], dtype=torch.float64)
    v = torch.tensor([[1., 1.]], dtype=torch.float64, requires_grad=True)
    def probs(query):
        return F.softmax(F.linear(F.leaky_relu(query[:, None] + msg, .2), v).squeeze(-1), 1)
    initial = probs(q)
    changed = probs(-q.detach())
    loss = initial[0, 0]
    loss.backward()
    delta = float((initial - changed).abs().max().detach())
    gradient = float(q.grad.abs().max())
    assert delta > .1 and gradient > 1e-5
    # Single relation is expected to normalize to exactly one.
    assert torch.equal(F.softmax(torch.randn(3, 1), 1), torch.ones(3, 1))
    torch.manual_seed(81)
    old = ORIGINAL_ENCODER({'test': 3}, ('ppi', 'go'))
    torch.manual_seed(81)
    new = RepairedEncoder({'test': 3}, ('ppi', 'go'))
    for key, value in old.state_dict().items():
        if key != 'channel_score.weight':
            assert torch.equal(value, new.state_dict()[key]), key
    assert torch.equal(old.channel_score.weight[:, 128:], new.channel_score.weight)
    return {'passed': True, 'query_change_max_probability_change': delta,
            'query_gradient_abs_max': gradient, 'all_other_initial_parameters_bit_identical': True,
            'removed_dead_parameters': 128, 'single_relation_degeneracy_expected': True}


def prepare(args):
    if panel.base.sha(Path(panel.__file__)) != EXPECTED_PANEL_SHA:
        raise RuntimeError('Original implementation changed; gate-only control invalid')
    manifest = panel.read_json(args.original / 'manifest.json')
    asset = args.original / 'assets/assets.npz'
    expected = manifest['files_sha256'][str(asset)]
    if panel.base.sha(asset) != expected:
        raise RuntimeError('Original source assets changed')
    norms = args.original / 'assets/normalizers.npz'
    if panel.base.sha(norms) != manifest['preprocessing_sha256']:
        raise RuntimeError('Original normalization changed')
    metadata = panel.read_json(args.original / 'assets/metadata.json')
    metadata['arms'] = {ARM: metadata['arms'][ARM]}
    args.out.mkdir(parents=True, exist_ok=True)
    args.assets = asset
    args.asset_metadata = args.out / 'restricted_metadata.json'
    panel.base.write_json(args.asset_metadata, metadata)
    data = panel.prepare(args, args.out / 'assets', normalizer_input=norms)
    data['hashes'][str(Path(__file__))] = panel.base.sha(Path(__file__))
    data['hashes'][str(norms)] = panel.base.sha(norms)
    return data


def original_controls(args, data):
    set_variant(False)
    results = {}
    for epoch in panel.CHECKPOINT_EPOCHS:
        rows = {}
        for seed in panel.SEEDS:
            folder = args.original / 'runs' / ARM / str(seed) / str(epoch)
            row = panel.read_json(folder / 'result.json')
            row = {k: v for k, v in row.items() if not k.startswith('hold_')}
            data['hashes'][str(folder / 'model.pt')] = panel.base.sha(folder / 'model.pt')
            if data['hashes'][str(folder / 'model.pt')] != row['checkpoint_sha256']:
                raise RuntimeError('Original comparator checkpoint changed')
            if epoch == 32:
                model = panel.initialize(ARM, seed, data)
                model.load_state_dict(torch.load(folder/'model.pt',map_location=data['device'],weights_only=False)['state_dict'])
                errors = {}
                for split in ('tune', 'hold'):
                    actual = panel.predict(model, ARM, data, split)
                    with np.load(folder/(split+'.npz'),allow_pickle=False) as saved:
                        np.testing.assert_array_equal(actual['perts'], saved['perts'].astype(str))
                        for key in panel.PREDICTION_FIELDS:
                            error = float(np.max(np.abs(actual[key]-saved[key])))
                            if error > 1e-6:
                                raise RuntimeError(f'Original replay mismatch: {seed}/{split}/{key}: {error}')
                            errors[split+'_'+key] = error
                row['comparator_replay_errors'] = errors
                del model
            rows[str(seed)] = row
        results['original@'+str(epoch)] = rows
    return results


def average(results, key):
    return {name: {'mean': float(np.mean([r[key] for r in rows.values()])),
                   'sample_sd': float(np.std([r[key] for r in rows.values()],ddof=1))}
            for name,rows in results.items()}


@torch.no_grad()
def selected_gate_diagnostic(model, data):
    e=model.encoder
    blocks=[]
    for name in e.modalities:
        mask=data['assets']['masks'][name][:,None].float()
        blocks.extend((e.blocks[name](data['assets']['features'][name]*mask)*mask,mask))
    h=e.fusion(torch.cat(blocks,1)); projected=e.channel_projection(h)
    messages=torch.stack([e.channel_projection(e.messages[r](h,data['assets']['adjacency'][r])) for r in e.relations],1)
    # Hold branch outputs fixed to isolate direct query dependence.
    query=projected.detach().clone().requires_grad_()
    with torch.enable_grad():
        channel=F.softmax(e.channel_score(F.leaky_relu(query[:,None]+messages.detach(),.2)).squeeze(-1),1)
        loss=(channel*torch.arange(len(e.relations),device=query.device)[None,:]).sum()
        grad=torch.autograd.grad(loss,query)[0]
    reverse=F.softmax(e.channel_score(F.leaky_relu(projected.flip(0)[:,None]+messages,.2)).squeeze(-1),1)
    change=(channel.detach()-reverse).abs()
    return {'query_grad_abs_max':float(grad.abs().max().cpu()),
            'query_grad_norm':float(grad.norm().cpu()),
            'reversed_query_max_channel_change':float(change.max().cpu()),
            'reversed_query_mean_channel_change':float(change.mean().cpu()),
            'mean_channel_weights':{r:float(channel[:,i].mean().cpu()) for i,r in enumerate(e.relations)}}


def verify(args):
    data=prepare(args)
    selected=panel.read_json(args.out/'selected.json')
    if panel.base.sha(args.out/'selected.pt') != selected['checkpoint_sha256']:
        raise RuntimeError('Repair checkpoint changed')
    set_variant(True)
    model=panel.initialize(ARM,selected['seed'],data)
    model.load_state_dict(torch.load(args.out/'selected.pt',map_location=data['device'],weights_only=False)['state_dict'])
    errors={}
    for split in ('tune','hold'):
        actual=panel.predict(model,ARM,data,split)
        with np.load(args.out/('selected_'+split+'.npz'),allow_pickle=False) as saved:
            np.testing.assert_array_equal(actual['perts'],saved['perts'].astype(str))
            for key in panel.PREDICTION_FIELDS:
                error=float(np.max(np.abs(actual[key]-saved[key])))
                assert error <= 1e-6,(split,key,error)
                errors[split+'_'+key]=error
    gate=selected_gate_diagnostic(model,data)
    assert gate['query_grad_abs_max'] > 1e-10 and gate['reversed_query_max_channel_change'] > 1e-8,gate
    panel.base.write_json(args.out/'runner_verification.json',{'verified':True,'max_absolute_errors':errors,'selected_gate':gate,'host':platform.node()})
    print('REPAIRED_GATE_VERIFIED',json.dumps({'errors':errors,'gate':gate}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--original',type=Path,default=ORIGINAL)
    p.add_argument('--cache',type=Path,default=panel.CACHE)
    p.add_argument('--control',type=Path,default=panel.CONTROL)
    p.add_argument('--stack',type=Path,default=panel.SOURCE/'stack')
    p.add_argument('--freeze',type=Path,default=Path('configs/frozen_direct_mil_1500_clean_2026-09-25.json'))
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    if args.verify:
        verify(args);return
    if (args.out/'predeclared_policy.json').exists():
        raise RuntimeError('Fresh run directory required')
    args.out.mkdir(parents=True,exist_ok=True)
    policy={'comparison':'Gate only; same features/topology/objective/teacher/memory/control/optimizer/schedule',
            'gate':'v^T LeakyReLU(W h_i + W m_ir), shared Wq=Wm; 128 formerly dead parameters removed',
            'initialization':'Original encoder instantiated first, corrected v copies original message-half; every other initial parameter bit-identical',
            'seeds':list(panel.SEEDS),'epochs':list(panel.CHECKPOINT_EPOCHS),'new_fits':3,'canonical_seed':panel.SEEDS[0],
            'reference':'Original genept_hetero@32 fixed before repair training; matched epochs also reported',
            'selection':'Choose corrected epoch by maximum mean TUNE, ties earlier; eligible only if mean TUNE exceeds original@32 and >=2/3 matched seeds win TUNE',
            'hold_truth_opened':False,'production_promotion':False,
            'scope':'Previously observed HOLD development set; no claim of independent test or TxPert full reproduction'}
    panel.base.write_json(args.out/'predeclared_policy.json',policy)
    panel.base.write_json(args.out/'numerical_gate_test.json',gate_test())
    data=prepare(args)
    results=original_controls(args,data)
    set_variant(True)
    for seed in panel.SEEDS:
        for epoch,row in panel.train(ARM,seed,data,args.out).items():
            row['variant']='repaired_gate'
            results.setdefault('repaired@'+str(epoch),{})[str(seed)]=row
    tune=average(results,'tune_PearsonDelta')
    epoch=max(panel.CHECKPOINT_EPOCHS,key=lambda ep:tune['repaired@'+str(ep)]['mean'])
    config='repaired@'+str(epoch)
    deltas=[results[config][str(s)]['tune_PearsonDelta']-results['original@32'][str(s)]['tune_PearsonDelta'] for s in panel.SEEDS]
    eligible=float(np.mean(deltas))>0 and sum(d>0 for d in deltas)>=2
    freeze={'selected_repaired_configuration':config,'fixed_reference':'original@32','repair_eligible_on_tune':eligible,
            'tune_mean_gain':float(np.mean(deltas)),'tune_seed_wins':sum(d>0 for d in deltas),'aggregate_tune':tune,
            'hold_truth_opened':False,'production_promotion':False}
    panel.base.write_json(args.out/'tune_freeze.json',freeze)
    row=results[config][str(panel.SEEDS[0])]
    folder=Path(row['checkpoint']).parent
    shutil.copyfile(folder/'model.pt',args.out/'selected.pt')
    shutil.copyfile(folder/'fit_identity.npz',args.out/'selected_fit_identity.npz')
    for split in ('tune','hold'):shutil.copyfile(folder/(split+'.npz'),args.out/('selected_'+split+'.npz'))
    selected={**freeze,'seed':panel.SEEDS[0],'epoch':epoch,'arm':ARM,'variant':'repaired_gate',
              'checkpoint_sha256':panel.base.sha(args.out/'selected.pt'),'status':'FROZEN_REPAIR_COMPARATOR'}
    panel.base.write_json(args.out/'selected.json',selected)
    panel.base.write_json(args.out/'manifest.json',{'files_sha256':data['hashes'],'github_sha':os.environ.get('GITHUB_SHA'),
                            'run_id':os.environ.get('GITHUB_RUN_ID'),'host':platform.node(),'gpu':torch.cuda.get_device_name(),
                            'policy_sha256':panel.base.sha(args.out/'predeclared_policy.json'),
                            'normalizers_sha256':panel.base.sha(args.out/'assets/normalizers.npz')})
    print('REPAIR_TUNE_FREEZE',json.dumps(selected),flush=True)
    with np.load(data['scoring'],allow_pickle=False) as z:
        truth=np.asarray(z['global_delta_hold'],np.float32)
        np.testing.assert_array_equal(z['perts_hold'].astype(str),data['perts']['hold'])
    row_scores={}
    for name,rows in results.items():
        scores=[]
        for seed in panel.SEEDS:
            row=rows[str(seed)]
            with np.load(Path(row['checkpoint']).parent/'hold.npz',allow_pickle=False) as z:
                np.testing.assert_array_equal(z['perts'].astype(str),data['perts']['hold'])
                row['hold_PearsonDelta']=float(panel.pearson_delta(z['gene_delta'],truth))
                row['hold_q_only_PearsonDelta']=float(panel.pearson_delta(z['gene_delta_q_only'],truth))
                scores.append(panel.pearson_rows(z['gene_delta'],truth))
            if name.startswith('repaired@'):panel.base.write_json(Path(row['checkpoint']).parent/'result.json',row)
        row_scores[name]=np.stack(scores)
    np.savez_compressed(args.out/'hold_row_scores.npz',perts=data['perts']['hold'],seeds=np.asarray(panel.SEEDS),**row_scores)
    comparisons={}
    for ep in panel.CHECKPOINT_EPOCHS:
        comparisons['matched_epoch'+str(ep)]=panel.paired_uncertainty(row_scores['repaired@'+str(ep)],row_scores['original@'+str(ep)])
    comparisons['tune_selected_vs_fixed_reference']=panel.paired_uncertainty(row_scores[config],row_scores['original@32'])
    summary={'selection':freeze,'results':results,'aggregate_tune':tune,'aggregate_hold':average(results,'hold_PearsonDelta'),
             'paired_hold_uncertainty':comparisons,'new_fits':3,'production_promotion':False,
             'caveat':'Descriptive development-set bootstrap; fixed teacher and split, student seeds only; selection uncertainty excluded'}
    panel.base.write_json(args.out/'summary.json',summary)
    print('REPAIR_FINAL',json.dumps({'selection':freeze,'aggregate_hold':summary['aggregate_hold'],'uncertainty':comparisons}),flush=True)


if __name__=='__main__':main()
