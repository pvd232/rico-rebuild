"""Short matched AG edge-profile experiment; no test or checkpoint-replay phase.

Retains the completed joint-graph training loop and changes only GRN edge gates.
The flat control has identical nominal parameter count and availability, but no
binding profile information. The wrong-TF arm rotates complete assay bundles.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch import nn

from rico.experiments.archive import direct_mil_joint_hetero as j
from rico.domain.joint_response_graph import JointResponseCore, named_seed

ARMS = ('ag_flat', 'ag_profile', 'ag_shuffled')
REFERENCE = j.stage.ROOT/'direct_mil_joint_hetero/36659796544-1'
original_setup, original_diagnostic, original_groups = j.setup, j.diagnostic, j.groups
original_activations = j.activations


def profile_assets(out, episode):
    """Keep 16 bins separately in three recorded assay-context categories."""
    folder=out/'assets'
    receipt=j.c.panel.read_json(folder/'asset_receipt.json')
    channel_rows=j.c.panel.read_json(folder/'channels.json')
    norm=j.c.load(folder/'ag_normalization.npz')
    names=norm['names'].astype(str)
    docs=j.c.panel.read_json(j.old.HGNC_PATH)['response']['docs']
    exact={v['symbol']:v['hgnc_id'] for v in docs};aliases=defaultdict(set)
    for row in docs:
        for name in row.get('alias_symbol',[])+row.get('prev_symbol',[]):aliases[name].add(row['hgnc_id'])
    with np.load(j.old.CURATED/'features.npz',allow_pickle=True) as source:
        pinned=dict(zip(source['names'].astype(str),source['hgnc_ids'].astype(str)))
    def resolve(name):
        if name in exact:return exact[name]
        if name in pinned:return pinned[name]
        return next(iter(aliases[name])) if len(aliases[name])==1 else None
    with np.load(j.old.AG_PATH,allow_pickle=True) as raw:
        lookup={resolve(v):i for i,v in enumerate(raw['genes'].astype(str))}
        index=np.array([lookup[v] for v in norm['hgnc_ids'].astype(str)])
        cols=np.flatnonzero(raw['feature_groups'].astype(str)=='alphagenome.CHIP_TF').reshape(306,128)
        all_values=raw['values']
        values=all_values[:,cols[:,56:72].reshape(-1)].reshape(-1,306,16)[index].astype(np.float32)
        del all_values
    logged=np.log1p(values.astype(np.float64))
    fit=episode.roots['fit'].cpu().numpy()
    mean=logged[fit].mean(0);sd=logged[fit].std(0)
    floor=max(1e-6,.01*float(np.median(sd[sd>1e-8])))
    denom=np.maximum(sd,floor)
    z=((logged-mean)/denom).astype(np.float32)
    ids=receipt['protein_ids'];categories=('no_modification_label','CRISPR_insertion','BAC_tagging')
    pair=torch.unique(episode.assets['ag_pair'][episode.assets['ag_pair']>=0]).cpu().numpy()
    target=pair//len(ids);protein=pair%len(ids)
    shuffle=episode.assets['ag_shuffle'].cpu().numpy()

    def features(proteins):
        result=np.zeros((len(pair),3,16),np.float32);present=np.zeros((len(pair),3),np.float32)
        for pi in np.unique(proteins):
            rows=np.flatnonzero(proteins==pi)
            for ci,category in enumerate(categories):
                channels=[r['channel'] for r in channel_rows if r['hgnc_id']==ids[pi] and r['used'] and r['assay_context']==category]
                if channels:
                    result[rows,ci]=z[target[rows]][:,channels].mean(1)
                    present[rows,ci]=1
        return np.concatenate([result.reshape(len(pair),48),present],axis=1)

    real=features(protein);wrong=features(shuffle[protein]);flat=real.copy();flat[:,:48]=0
    bundle=dict(pair=torch.as_tensor(pair,device='cuda'),
        features={k:torch.as_tensor(v,device='cuda') for k,v in zip(ARMS,(flat,real,wrong))},
        support_size=len(names)*len(ids))
    j.c.save(folder/'ag_edge_profiles.npz',pair=pair,real=real,shuffled=wrong,flat=flat,
        normalization_mean=mean,normalization_std=denom,original_std=sd,fit_rows=fit)
    metadata=dict(source_cache=str(j.old.AG_PATH),source_cache_sha256=j.old.AG_SHA,
        source_cache_rehashed=False,source_cache_identity='Reuse the authenticated immutable cache from the prior run',
        shape=list(real.shape),bins=list(range(56,72)),window='TSS +/-1024 bp; 16 x 128-bp bins',
        categories=list(categories),columns='3 assay contexts x 16 standardized bins, then 3 availability indicators',
        normalization='Per-channel per-bin log1p mean/std fitted only on FIT, same SD floor rule',
        std_floor=floor,standardized_profile_abs_max=float(np.abs(real[:,:48]).max()),
        unique_covered_pairs=len(pair),covered_directed_GRN_edges=1152,
        wrong_TF='Pinned derangement of the 28 covered regulators; target, graph, and edge coverage unchanged',
        flat='Binding coordinates set to FIT mean (zero); actual assay availability retained',
        nominal_capacity_matched=True,effective_input_information_matched=False,
        distal_features_added=False,topology_changed=False,API_revision=receipt['AG_original_API_revision'])
    j.c.write(folder/'ag_edge_profile_receipt.json',metadata)
    j.emit('AG_PROFILE_ASSETS',metadata)
    return bundle


class AGEdgeCore(JointResponseCore):
    def __init__(self,base,episode,seed,arm,chunk):
        super().__init__(base,episode,seed,'hetero',chunk)
        self.arm=arm
        with torch.random.fork_rng():
            torch.manual_seed(named_seed(seed,'AG_edge_profile/head'))
            self.edge_encoder=nn.Sequential(nn.Linear(51,32),nn.SiLU())
            self.edge_output=nn.Linear(32,1)
            nn.init.zeros_(self.edge_output.weight);nn.init.zeros_(self.edge_output.bias)
        self.edge_encoder.to(self.eta.device);self.edge_output.to(self.eta.device)
        # Existing attention computes 1 + eta*support. support=(gate-1), eta=1.
        # This leaves uncovered edges at 1 and preserves singleton attenuation.
        self.eta.data.fill_(1.)

    def graph_parameters(self):
        return super().graph_parameters()+list(self.edge_encoder.parameters())+list(self.edge_output.parameters())

    def ag(self,capture):
        asset=self.episode.ag_profile
        feature=asset['features'][self.arm]
        if capture:feature=feature.detach().requires_grad_(True)
        encoded=self.edge_encoder(feature);logit=self.edge_output(encoded).squeeze(-1)
        gate=2*logit.sigmoid()
        support=gate.new_zeros(asset['support_size']).scatter(0,asset['pair'],gate-1)
        fields=dict(ag_standardized=feature,ag_encoded=encoded,ag_logits=logit,ag_edge_gate=gate)
        return support,fields


def setup(args):
    result=original_setup(args);episode=result[3]
    episode.ag_profile=profile_assets(args.out,episode)
    return result


def model_for(seed,arm,fit,episode,chunk):
    j.a.register();cfg=j.r.ARMS[j.old.parent.ARM].copy()
    model=j.r.model_for(seed,cfg,fit)
    model.core=AGEdgeCore(model.core,episode,seed,arm,chunk)
    return model,cfg


def baseline(seed,legacy,fit,episode,keys,shift,refs):
    return {s:j.c.load(REFERENCE/'hetero'/f's{seed}'/f'{s}.npz') for s in j.x.SPLITS}


def groups(named):
    result=original_groups(named)
    for prefix,label in (('core.edge_encoder.','AG_edge_encoder'),('core.edge_output.','AG_gate_output')):
        indices=[]
        for key in list(result):
            if key.startswith(prefix):indices.extend(result.pop(key))
        if indices:result[label]=indices
    return result


def diagnostic(*args):
    epoch=args[-2]
    if epoch not in (1,16):return dict(epoch=epoch,omitted='Short sprint; per-loss probes only at epochs 1 and 16')
    result=original_diagnostic(*args)
    for record in result['activations']:
        record['gate_interpretation']='Actual multiplier is ag_edge_gate; constant eta=1 is only an adapter'
    return result


def activations(core,folder=None):
    rows=original_activations(core,folder)
    for row,record in zip(rows,core.records):
        gate=record['fields']['ag_edge_gate'].detach()
        row['gate_summary']=dict(minimum=float(gate.min()),mean=float(gate.mean()),maximum=float(gate.max()),
            fraction_below_1=float((gate<1).float().mean()),fraction_below_point1=float((gate<.1).float().mean()),
            fraction_above_1point9=float((gate>1.9).float().mean()))
    return rows


def run(args):
    j.setup=setup;j.model_for=model_for;j.baseline=baseline;j.groups=groups;j.diagnostic=diagnostic;j.activations=activations
    j.preflight=lambda *unused:dict(skipped=True,reason='User requested no tests or extra verification',
                                  initial={},estimated_seconds_per_arm=200.)
    j.run(args)
    protocol=j.c.panel.read_json(args.out/'protocol.json')
    protocol.update(architecture='Shared 51->32->1 AG edge model; 2*sigmoid(logit) gates existing GRN messages',
        intervention='Only the GRN edge gate inputs differ among flat, real, and wrong-TF arms',
        initialization='Named RNG; zero output layer -> gate exactly 1; inherited shared graph/student initialization',
        tests_run=False,checkpoint_replay_run=False,teacher_retrained=False,topology_changed=False,
        reference='Saved full joint hetero seed123460, HOLD 0.6188527202431726; not the older legacy baseline',
        optimizer='Same AdamW multipliers; both new edge layers use graph learning rate and inherited weight decay',
        diagnostics='Per-step relative gradients; first-batch per-epoch activations and updates; per-loss probes at 1/16')
    j.c.write(args.out/'protocol.json',protocol)


def publish(args):
    """Archive experiment outputs without claiming independent replay verification."""
    from viper._cloud import ViperCloudDestination,manifest_revision
    from viper.gcs import GcsProvider
    from viper.references import SnapshotFileRef
    provider=GcsProvider(args.out,'mantra-mlfg-prod-uscentral1-8e7a')
    prefix='experiments/direct_mil_ag_edge_profile/'+os.environ['GITHUB_RUN_ID']+'/'
    files=sorted(p for p in args.out.rglob('*') if p.is_file() and p.name!='cloud_results.ref.json')
    items=tuple(SnapshotFileRef(path=prefix+p.relative_to(args.out).as_posix(),sha256=j.c.base.sha(p),bytes=p.stat().st_size) for p in files)
    snapshot=provider.publish_revision(destination=ViperCloudDestination(owner='pvd232',workspace='rico_rebuild'),
        revision=manifest_revision(items),sources={i.path:p for i,p in zip(items,files,strict=True)},files=items)
    result=dict(snapshot=snapshot.model_dump(mode='json'),files=len(items),bytes=sum(i.bytes for i in items),
        independent_remote_readback=False,checkpoint_replay_run=False,
        verification_policy='No extra replay or readback pass, as requested; publisher records content hashes')
    j.c.write(args.out/'cloud_results.ref.json',result);j.emit('ARCHIVED',result)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('run','publish'))
    p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',nargs='+',type=int,default=[123460])
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS));p.add_argument('--chunk',type=int,default=512)
    args=p.parse_args();args.preflight_only=False
    if args.phase=='run':
        j.stage.d.PRESERVE_QUERY_CORE=True;torch.backends.mha.set_fastpath_enabled(False);j.c.base.seed_all(123460)
        run(args)
    else:publish(args)


if __name__=='__main__':main()
