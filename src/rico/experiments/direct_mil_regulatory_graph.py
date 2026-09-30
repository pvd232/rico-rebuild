"""One-seed regulatory graph pilot; cached AG coverage is explicitly incomplete."""
from __future__ import annotations

import argparse
from functools import partial
import json
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from rico.experiments import direct_mil_joint_hetero as j
from rico.domain.joint_response_graph import JointResponseCore
from rico.domain.regulatory_response_graph import RegulatoryEpisodes,RegulatoryResponseCore,RELATIONS

ASSETS=j.stage.ROOT/'direct_mil_regulatory_graph/20260930'
REFERENCE=j.stage.ROOT/'direct_mil_joint_hetero/36659796544-1'
original_setup,original_diagnostic,original_groups,original_activations=j.setup,j.diagnostic,j.groups,j.activations


def setup(args):
    ctx,legacy,fit,episode,keys,shift,refs=original_setup(args)
    destination=args.out/'regulatory_assets';destination.mkdir(exist_ok=True)
    receipt=json.loads((args.assets/'asset_receipt.json').read_text())
    # Copy the complete declared asset set so the topology audit travels with
    # the checkpoint. Never fall back silently to an older feature directory.
    for name,expected_sha256 in receipt['assets'].items():
        source=args.assets/name
        if j.c.base.sha(source)!=expected_sha256:
            raise ValueError(f'Regulatory asset checksum mismatch: {name}')
        target=destination/name
        if source.resolve()!=target.resolve():
            shutil.copy2(source,target)
    if args.assets.resolve()!=destination.resolve():
        shutil.copy2(args.assets/'asset_receipt.json',destination/'asset_receipt.json')
    features=np.load(destination/'regulatory_features.npz')
    np.testing.assert_array_equal(features['hgnc_ids'],j.c.load(args.out/'assets/ag_normalization.npz')['hgnc_ids'])
    data={k:features[k] for k in features.files}
    for key in ('profiles','measured','edge_features','availability','occupancy_profiles'):
        data[key]=torch.as_tensor(data[key],device='cuda')
    episode=RegulatoryEpisodes(episode,data)
    ctx=dict(ctx,graph={s:episode.descriptor(episode.roots[s]) for s in j.x.SPLITS})
    graph_size=dict(gene_nodes=episode.gene_count,region_nodes=episode.region_count,
        per_query_leaf_nodes_quantiles=np.quantile([len(p['nodes']) for p in episode.plans],[.5,.9,.99,1]).tolist(),
        per_query_edges_quantiles=np.quantile([sum(len(e[0]) for layer in p['edges'] for e in layer) for p in episode.plans],[.5,.9,.99,1]).tolist())
    j.c.write(args.out/'graph_size.json',graph_size);j.emit('REGULATORY_GRAPH_SIZE',graph_size)
    return ctx,legacy,fit,episode,keys,shift,refs


def model_for(seed,arm,fit,episode,chunk):
    j.a.register();cfg=j.r.ARMS[j.old.parent.ARM].copy();model=j.r.model_for(seed,cfg,fit)
    model.core=RegulatoryResponseCore(model.core,episode,seed,arm,chunk)
    return model,cfg


def baseline(seed,legacy,fit,episode,keys,shift,refs,*,reference_root,reference_arm):
    return {s:j.c.load(reference_root/reference_arm/f's{seed}'/f'{s}.npz') for s in j.x.SPLITS}


def groups(named):
    result=original_groups(named)
    prefixes={'core.region_encoder.atac.':'AG_ATAC_encoder','core.region_encoder.histone.':'AG_histone_encoder',
        'core.region_encoder.binding.':'AG_binding_encoder','core.region_encoder.measured.':'measured_region_encoder',
        'core.region_encoder.fusion.':'region_fusion','core.occupancy_encoder.':'AG_occupancy_encoder','core.cis_encoder.':'cis_edge_encoder'}
    for prefix,label in prefixes.items():
        indices=[]
        for key in list(result):
            if key.startswith(prefix):indices.extend(result.pop(key))
        if indices:result[label]=indices
    return result


def activations(core,folder=None):
    rows=original_activations(core,folder)
    for row,record in zip(rows,core.records):
        profile=record['fields']['AG_profiles']
        for name,sl in (('ATAC',slice(0,1)),('histone',slice(1,11)),('binding',slice(11,None))):
            item=j.stats(profile[:,sl])
            if profile.grad is not None:
                item['gradient']=j.stats(profile.grad[:,sl])
                item['gradient_times_input_rms']=float((profile.grad[:,sl]*profile[:,sl].detach()).square().mean().sqrt())
            row['modality_'+name]=item
        gate=record['fields']['regulatory_edge_gate'].detach()
        row['gate_summary']=dict(min=float(gate.min()),max=float(gate.max()),mean=float(gate.mean()),
            fraction_below_1=float((gate<1).float().mean()),fraction_saturated=float(((gate<.1)|(gate>1.9)).float().mean()))
    return rows


def diagnostic(*args):
    if args[-2] not in (1,16):return dict(epoch=args[-2],omitted='Short sprint; detailed per-loss probes at epochs1/16')
    return original_diagnostic(*args)


def run(args):
    j.setup=setup;j.model_for=model_for;j.groups=groups;j.activations=activations
    j.baseline=partial(baseline,reference_root=args.reference,reference_arm=args.reference_arm)
    j.diagnostic=diagnostic;j.RELATIONS=RELATIONS
    j.preflight=lambda *unused:dict(skipped=True,reason='No extra tests or replay requested',initial={},estimated_seconds_per_arm=600.)
    j.run(args)
    protocol=j.c.panel.read_json(args.out/'protocol.json')
    protocol.update(asset_source=str(args.assets),asset_receipt_sha256=j.c.base.sha(args.assets/'asset_receipt.json'),
        comparison_reference=dict(root=str(args.reference),arm=args.reference_arm),
        architecture='Joint gene/region two-layer graph; 8 existing gene relations plus occupancy and cis in both traversal directions',
        input_semantics='Genes carry response64/KNN/GenePT; regions carry learned multimodal evidence64, never measured responses',
        AG_scope='Existing16kb cache only; missing distal profiles explicitly masked, no new AG predictions',
        region_encoder='Separate16->32 ATAC,160->32 histone,4896->32 binding,4->32 measured; fusion129->64',
        edge_encoders='Occupancy51->32->1, cis6->32->1, 2sigmoid gates initially1; unknown occupancy unsigned',
        initialization='Named RNG; inherited student/metric/GenePT and zero graph-to-student; existing relation maps unchanged',
        new_occupancy_candidates='Regulator FIT-linked region95th percentile; fixed before response training, not statistical significance',
        rE2G_used=False,tests_run=False,checkpoint_replay_run=False,teacher_retrained=False,
        interpretation='See asset receipt for topology intervention; no standalone AG or distal performance attribution')
    j.c.write(args.out/'protocol.json',protocol)


def publish(args):
    from viper._cloud import ViperCloudDestination,manifest_revision
    from viper.gcs import GcsProvider
    from viper.references import SnapshotFileRef
    provider=GcsProvider(args.out,'mantra-mlfg-prod-uscentral1-8e7a')
    prefix='experiments/direct_mil_regulatory_graph/'+os.environ['GITHUB_RUN_ID']+'/'
    files=sorted(p for p in args.out.rglob('*') if p.is_file() and p.name!='cloud_results.ref.json')
    items=tuple(SnapshotFileRef(path=prefix+p.relative_to(args.out).as_posix(),sha256=j.c.base.sha(p),bytes=p.stat().st_size) for p in files)
    snapshot=provider.publish_revision(destination=ViperCloudDestination(owner='pvd232',workspace='rico_rebuild'),
        revision=manifest_revision(items),sources={i.path:p for i,p in zip(items,files,strict=True)},files=items)
    j.c.write(args.out/'cloud_results.ref.json',dict(snapshot=snapshot.model_dump(mode='json'),files=len(items),
        bytes=sum(i.bytes for i in items),independent_remote_readback=False,checkpoint_replay_run=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('run','publish'));p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[123460]);p.add_argument('--arms',nargs='+',choices=('regulatory','regulatory_flat'),default=['regulatory'])
    p.add_argument('--assets',type=Path,default=ASSETS)
    p.add_argument('--reference',type=Path,default=REFERENCE)
    p.add_argument('--reference-arm',choices=('hetero','regulatory','regulatory_flat'),default='hetero')
    p.add_argument('--chunk',type=int,default=128);args=p.parse_args();args.preflight_only=False
    j.stage.d.PRESERVE_QUERY_CORE=True;torch.backends.mha.set_fastpath_enabled(False);j.c.base.seed_all(123460)
    globals()[args.phase](args)


if __name__=='__main__':main()
