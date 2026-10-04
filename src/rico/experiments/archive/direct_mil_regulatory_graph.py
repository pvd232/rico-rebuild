"""Matched legacy/typed regulatory experiments with explicit evidence assets."""
from __future__ import annotations

import argparse
from functools import partial
import json
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from rico.experiments.archive import direct_mil_joint_hetero as j
from rico.domain.joint_response_graph import JointResponseCore
from rico.domain.regulatory_response_graph import RegulatoryEpisodes,RegulatoryResponseCore,RELATIONS
from rico.domain.typed_regulatory_response_graph import TypedRegulatoryResponseCore
from rico.domain.resident_regulatory_graph import ResidentRegulatoryEpisodes, ResidentTypedRegulatoryCore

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
    if args.architecture=='typed' and receipt.get('schema')!='rico.regulatory_element_context.v2':
        raise ValueError('Typed regulatory architecture requires explicit element/context v2 assets')
    for key in ('profiles','element_profiles','measured','edge_features','availability','occupancy_profiles',
                'context_occupancy_profiles','region_log_length'):
        if key in data:data[key]=torch.as_tensor(data[key],device='cuda')
    episode=RegulatoryEpisodes(episode,data)
    ctx=dict(ctx,graph={s:episode.descriptor(episode.roots[s]) for s in j.x.SPLITS})
    graph_size=dict(gene_nodes=episode.gene_count,region_nodes=episode.region_count,
        per_query_leaf_nodes_quantiles=np.quantile([len(p['nodes']) for p in episode.plans],[.5,.9,.99,1]).tolist(),
        per_query_edges_quantiles=np.quantile([sum(len(e[0]) for layer in p['edges'] for e in layer) for p in episode.plans],[.5,.9,.99,1]).tolist())
    j.c.write(args.out/'graph_size.json',graph_size);j.emit('REGULATORY_GRAPH_SIZE',graph_size)
    if getattr(args, 'execution', 'reference') == 'resident':
        if args.architecture != 'typed':
            raise ValueError('Resident execution requires the typed architecture')
        episode = ResidentRegulatoryEpisodes.from_episode(episode, args.chunk)
        ctx = dict(ctx, graph=episode.fixed_descriptors)
    return ctx,legacy,fit,episode,keys,shift,refs


def model_for(seed,arm,fit,episode,chunk,*,architecture,distillation_weight,initial_regulatory_share,execution='reference',cis_gate='learned'):
    j.a.register();cfg=j.r.ARMS[j.old.parent.ARM].copy();model=j.r.model_for(seed,cfg,fit)
    cfg['alignment']=distillation_weight
    cfg['cis_gate']=cis_gate
    if architecture=='typed':
        core = ResidentTypedRegulatoryCore if execution == 'resident' else TypedRegulatoryResponseCore
        model.core=core(model.core,episode,seed,arm,chunk,initial_regulatory_share,cis_gate=cis_gate)
    else:
        if cis_gate != 'learned':raise ValueError('Fixed cis gates require typed architecture')
        model.core=RegulatoryResponseCore(model.core,episode,seed,arm,chunk)
    return model,cfg


def baseline(seed,legacy,fit,episode,keys,shift,refs,*,reference_root,reference_arm):
    return {s:j.c.load(reference_root/reference_arm/f's{seed}'/f'{s}.npz') for s in j.x.SPLITS}


def groups(named):
    result=original_groups(named)
    if 'core.region_encoder.log_scale' in result:
        result['region_scale']=result.pop('core.region_encoder.log_scale')
    prefixes={'core.region_encoder.atac.':'AG_ATAC_encoder','core.region_encoder.histone.':'AG_histone_encoder',
        'core.region_encoder.binding.':'AG_binding_encoder','core.region_encoder.measured.':'measured_region_encoder',
        'core.region_encoder.fusion.':'region_fusion',
        'core.occupancy_encoder.binding.':'AG_occupancy_binding_encoder','core.occupancy_encoder.atac.':'AG_occupancy_ATAC_encoder',
        'core.occupancy_encoder.histone.':'AG_occupancy_histone_encoder','core.occupancy_encoder.measured.':'occupancy_auxiliary_encoder',
        'core.occupancy_encoder.head.':'occupancy_gate_head','core.cis_encoder.link.':'cis_link_encoder',
        'core.cis_encoder.evidence.':'cis_evidence_encoder','core.cis_encoder.head.':'cis_gate_head',
        'core.occupancy_encoder.':'AG_occupancy_encoder','core.cis_encoder.':'cis_edge_encoder'}
    for prefix,label in prefixes.items():
        indices=[]
        for key in list(result):
            if key.startswith(prefix):indices.extend(result.pop(key))
        if indices:result[label]=indices
    return result


def activations(core,folder=None):
    rows=original_activations(core,folder)
    channel_statistics={}
    for row,record in zip(rows,core.records):
        for field,prefix in (('AG_profiles','context'),('AG_element_profiles','element')):
            if field not in record['fields']:continue
            profile=record['fields'][field]
            for name,sl in (('ATAC',slice(0,1)),('histone',slice(1,11)),('binding',slice(11,None))):
                item=j.stats(profile[:,sl])
                if profile.grad is not None:
                    item['gradient']=j.stats(profile.grad[:,sl])
                    item['gradient_times_input_rms']=float((profile.grad[:,sl]*profile[:,sl].detach()).square().mean().sqrt())
                    item['gradient_RMS_per_input_RMS']=item['gradient']['rms']/max(item['rms'],1e-30)
                row['modality_'+prefix+'_'+name]=item
            channel_statistics[prefix+'_channel_rms']=profile.detach().square().mean((0,2)).sqrt().cpu().numpy()
            if profile.grad is not None:
                channel_statistics[prefix+'_channel_gradient_rms']=profile.grad.detach().square().mean((0,2)).sqrt().cpu().numpy()
                channel_statistics[prefix+'_channel_gradient_times_input_rms']=(profile.grad*profile.detach()).square().mean((0,2)).sqrt().cpu().numpy()
        for layer in (0,1):
            present=record['fields'].get(f'layer{layer}_present')
            if present is not None:
                row[f'layer{layer}_presence']={relation:int(present[:,index].sum()) for index,relation in enumerate(RELATIONS)}
                for field in ('message','relation_logits'):
                    value=record['fields'][f'layer{layer}_{field}']
                    for index,relation in enumerate(RELATIONS):
                        selected=present[:,index]
                        entry=row[f'layer{layer}_{field}']['relations'][relation]
                        entry['present_targets']=j.stats(value[selected,index])
                        if value.grad is not None:entry['present_target_gradient']=j.stats(value.grad[selected,index])
        if 'gene_target' in record:
            share=record['fields']['regulatory_share_layer0']
            row['initial_layer_gene_regulatory_share']=j.stats(share[record['gene_target']])
        gate=record['fields']['regulatory_edge_gate'].detach()
        row['gate_summary']=dict(min=float(gate.min()) if gate.numel() else 1.,max=float(gate.max()) if gate.numel() else 1.,mean=float(gate.mean()) if gate.numel() else 1.,
            fraction_below_1=float((gate<1).float().mean()) if gate.numel() else 0.,
            fraction_saturated=float(((gate<.1)|(gate>1.9)).float().mean()) if gate.numel() else 0.)
    if folder is not None and channel_statistics:np.savez_compressed(folder,**channel_statistics)
    return rows


def diagnostic(*args):
    if args[-2] not in (1,16):return dict(epoch=args[-2],omitted='Short sprint; detailed per-loss probes at epochs1/16')
    return original_diagnostic(*args)


def resident_preflight(args, *unused):
    if args.verification is None:
        raise ValueError('Resident training requires --verification from verify_regulatory_resident.py')
    check = j.c.panel.read_json(args.verification)
    if not check.get('passed') or check['chunk'] != args.chunk:
        raise ValueError('Missing successful parity/timing gate for this graph chunk size')
    if check.get('cis_gate', 'learned') != args.cis_gate:
        raise ValueError('Verification used a different cis gate policy')
    if check['asset_receipt_sha256'] != j.c.base.sha(args.assets/'asset_receipt.json'):
        raise ValueError('Verification used different regulatory assets')
    for name, digest in check['source_sha256'].items():
        if j.c.base.sha(Path(name)) != digest:
            raise ValueError(f'Code changed since verification: {name}')
    return dict(initial={}, estimated_seconds_per_arm=check['timing']['resident']['median_seconds']*14*16,
                verification=str(args.verification), passed=True)


def run(args):
    j.setup=setup;j.groups=groups;j.activations=activations
    j.model_for=partial(model_for,architecture=args.architecture,distillation_weight=args.distillation_weight,
        initial_regulatory_share=args.initial_regulatory_share,execution=args.execution,cis_gate=args.cis_gate)
    j.baseline=partial(baseline,reference_root=args.reference,reference_arm=args.reference_arm)
    j.diagnostic=diagnostic;j.RELATIONS=RELATIONS
    j.preflight = resident_preflight if args.execution == 'resident' else (lambda *unused:dict(
        skipped=True,reason='Historical reference execution; use resident verification for the refactored path',initial={},estimated_seconds_per_arm=600.))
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
    protocol.update(architecture_variant=args.architecture,distillation_weight=args.distillation_weight,
        execution=args.execution,cis_gate=args.cis_gate,
        objective=f'coefficient0.1 + genePearson0.2 + raw teacher cosine{args.distillation_weight:g} + varpro0.1 + metricGram0.1; inherited reliability weights',
        optimizer='AdamW: student/graph/region/gates1x with weight_decay1e-4; metric0.3x, temperature0.1x, biological balance30x without decay',
        diagnostics='Message, attention-logit, edge-message and parameter gradients; contribution gradients excluded from attribution')
    if args.execution == 'resident':
        protocol.update(tests_run=True, checkpoint_replay_run=True, verification_receipt=str(args.verification),
            reconstruction='Full1703 FIT ordinary LOO; GPU-resident fixed packs, shared evidence encoder, vectorized relations; activations retained on GPU without recomputation',
            residency='All graph/response/AG/identity input tensors resident; ragged CUDA shape discovery can synchronize; diagnostic metadata intentionally copied to host')
    if args.architecture=='typed':
        protocol.update(AG_scope='Pinned complete K562 ALL_FOLDS cache; separate element/context profiles; FIT-only AG statistics',
            region_encoder='Element+context: ATAC32->32, histone320->32, binding9792->32, measured4->32; fusion129->64',
            edge_encoders='Joint occupancy binding99/ATAC32/histone320/auxiliary6; cis6 plus region evidence64; bounded2sigmoid gates start1',
            initial_regulatory_share=args.initial_regulatory_share,
            initialization='Named RNG; orthogonal cross-type translations; separate region self map; learned regulatory share inside both joint layers',
            new_occupancy_candidates='Element-only regulator FIT-region95th percentile; context cannot create occupancy')
        if args.cis_gate == 'unit':
            protocol.update(cis_intervention='Both cis traversal directions use gate1; cis encoder frozen and bypassed; occupancy gate remains learned')
    protocol['selection']='Fixed final epoch16; TUNE comparison; HOLD reported as exploratory development evidence'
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
    p.add_argument('--architecture',choices=('legacy','typed'),default='legacy')
    p.add_argument('--distillation-weight',type=float,choices=(0.,1.),default=1.)
    p.add_argument('--initial-regulatory-share',type=float,default=.05)
    p.add_argument('--execution',choices=('reference','resident'),default='reference')
    p.add_argument('--cis-gate',choices=('learned','unit'),default='learned')
    p.add_argument('--verification',type=Path)
    p.add_argument('--chunk',type=int,default=128);args=p.parse_args();args.preflight_only=False
    j.stage.d.PRESERVE_QUERY_CORE=True;torch.backends.mha.set_fastpath_enabled(False);j.c.base.seed_all(123460)
    globals()[args.phase](args)


if __name__=='__main__':main()
