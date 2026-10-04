"""Intact interaction112 plus non-interaction supervised64; FIT-only source ablations."""
from __future__ import annotations
import argparse,os
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_ppi_dedup_heads as h
from rico.experiments.archive import direct_mil_ppi_dedup_sequence as q
d,c,s=h.d,h.c,h.s
MODES=('split_raw_learned','split_balanced_learned','split_scale4_learned','split_go_learned','split_esm_learned','split_no_corum_learned')
MODES=tuple(os.environ.get('SPLIT_PRIOR_MODES',','.join(MODES)).split(','))
ACTIVE_OUT=None
ORIGINAL_DATA=h.data
ORIGINAL_INIT=h.initialize


def restore_annotations(out):
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef
    snap=GcsStageResultSnapshotRef(kind='gcs',bucket=s.a.BUCKET,prefix='viper',owner='pvd232',workspace='rico_rebuild',revision='53f6b760e3d12032aa5ea744699fe40944a0c11ef9e1a40a89d42ed74a039ccc')
    folder=out/'external_annotations';folder.mkdir()
    provider=GcsProvider(folder,s.a.BUCKET);manifest={v.path:v for v in provider.list_files(snap)};receipts=[]
    for name in ('features.npz','source_registry.json','source_receipts.json'):
        matches=[v for path,v in manifest.items() if path.endswith('/'+name)]
        assert len(matches)==1,(name,[v.path for v in matches])
        entry=matches[0];dst=folder/name
        provider.fetch_to_path(provider.file_ref(snap,entry.path),entry,dst);assert c.base.sha(dst)==entry.sha256
        receipts.append({'relative_path':str(dst.relative_to(out)),'sha256':entry.sha256,'viper_path':entry.path})
    assert c.base.sha(folder/'features.npz')=='ea61fcbde4716ca8629ac97566a86f9a2c41b12d4d65f4b00c0da6ba8c4a428b'
    c.write(out/'annotation_source_receipts.json',{'snapshot':snap.model_dump(mode='json'),'files':receipts,'used':['UniProt Pfam domains','Reactome human pathways'],'not_used':['family','localization','sequence','relations']})


def build_identities(out,write=True):
    if write:q.restore_sequence(out)
    receipt=c.panel.read_json(out/'sequence_source_receipts.json')
    for item in receipt['files']:assert c.base.sha(out/item['file'])==item['sha256']
    parts,frame=d.primitive_blocks(out);shared=c.load(out/'shared_identity.npz')
    coeff=c.load(out/'parent/fixed/response_targets.npz')['rebuilt_fit']
    p=c.load(out/'external_sequence/primitive_features.npz')
    names=np.concatenate([shared['perts_'+v] for v in d.SPLITS]);lookup={str(n):i for i,n in enumerate(p['names'])}
    ix=np.array([lookup[str(n)] for n in names]);assert len(set(map(str,p['names'])))==len(p['names'])
    for source in ('go','esm'):
        x=p[source][ix].astype(np.float32);mask=p[source+'_mask'][ix].astype(bool)
        assert x.shape==(2057,256) and np.all(x[~mask]==0)
        x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
        parts[source+'257']=np.concatenate([x,mask[:,None].astype(np.float32)],1)
    if any('domain' in m or 'reactome' in m for m in MODES):
        if write:restore_annotations(out)
        for item in c.panel.read_json(out/'annotation_source_receipts.json')['files']:assert c.base.sha(out/item['relative_path'])==item['sha256']
        annotations=c.load(out/'external_annotations/features.npz');lookup2={str(n):i for i,n in enumerate(annotations['names'])}
        ix2=np.array([lookup2[str(n)] for n in names])
        assert len(lookup2)==len(annotations['names'])
        for source in ('domain','reactome'):
            x=annotations[source][ix2].astype(np.float32)
            parts[source]=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
    raw=parts['physical_ppi112'];rms=float(np.sqrt(np.mean(raw[:d.NF].astype(np.float64)**2)));assert rms>0
    identities={};metas={}
    for mode in MODES:
        blocks=('gene_family',) if 'no_corum' in mode else ('gene_family','corum')
        if mode=='split_go_learned':blocks+=('go257',)
        if mode=='split_esm_learned':blocks+=('esm257',)
        if mode=='split_domain_learned':blocks+=('domain',)
        if mode=='split_reactome_learned':blocks+=('reactome',)
        saved=dict(d.PENALTIES)
        try:
            d.PENALTIES.update(go257=1.,esm257=1.,domain=1.,reactome=1.)
            family,cfg=d.ridge_identity(parts,frame,coeff,blocks)
        finally:d.PENALTIES.clear();d.PENALTIES.update(saved)
        multiplier=1. if 'raw' in mode else (4. if 'scale4' in mode else 1.)/rms
        ident={v:np.concatenate([family[v],shared['ppi_'+v]*multiplier],1).astype(np.float32) for v in d.SPLITS}
        identities[mode]=ident
        meta={'mode':mode,'width':176,'non_interaction_sources':blocks,'interaction_sources':'Pinned full interaction union; not STRING-only',
          'source_array_sha256':{n:s.array_sha(parts[n]) for n in blocks+('physical_ppi112',)},
          'array_sha256':{v:s.array_sha(ident[v]) for v in d.SPLITS},'ridge':cfg,
          'interaction_scalar':multiplier,'interaction_FIT_RMS':rms,'residualization':False,
          'same_identity_all_three_heads':True,'PPI_deduplicated':True,
          'similarity':'learned176->64 initialized [I64,0], anchor0.1/64',
          'initializer':'Same seeded random function on [noninteraction64,intact interaction112]; scalar coordinate correction only; no pretrained predictions',
          'source_overlap_caveat':'CORUM can overlap Complex Portal biologically. GO can overlap gene-family biology; neither is a PPI composite.'}
        metas[mode]=meta
        if write:
            folder=out/'identities'/mode;folder.mkdir(parents=True)
            c.save(folder/'identity.npz',**{'identity_'+v:ident[v] for v in d.SPLITS},**{'perts_'+v:shared['perts_'+v] for v in d.SPLITS})
            c.write(folder/'metadata.json',meta)
    if write:
        receipt.update(used='Independent GO256 and ESM256 plus their coverage indicators; each in a separate arm.',not_used=['PPI256','sequence_composite','shared_AG','RNA_completion','AlphaGenome'])
        c.write(out/'sequence_source_receipts.json',receipt)
        c.write(out/'source_registry.json',{'variants':metas,'external_receipts':receipt,'primitive_provenance':c.panel.read_json(out/'family_build_original.json'),'old_model_predictions_used_as_targets':False})
        c.write(out/'family_builder_replay.json',{'fresh_fit_fusion':True,'exact_fresh_process_identity_replay_required':True})
    return identities


def data(out,mode):
    global ACTIVE_OUT
    ACTIVE_OUT=out
    return ORIGINAL_DATA(out,mode)


def initialize(width,seed):
    model=ORIGINAL_INIT(width,seed)
    meta=c.panel.read_json(ACTIVE_OUT/'identities'/h.ACTIVE_MODE/'metadata.json')
    with torch.no_grad():model.student.body[0].weight[:,64:].div_(meta['interaction_scalar'])
    return model


def prepare(args):
    d.prepare(args)
    p=c.panel.read_json(args.out/'protocol.json')
    p.update(variants=MODES,source_goal='PPI-free supervised64 + intact interaction112, shared by all biological consumers.',
      ablations='Raw learned-head control; scalar-balanced interaction; scale4; GO-only addition; ESM-only addition; CORUM removal; separate Pfam and Reactome additions when requested.',
      initialization='Student raw-coordinate random function preserved under scalar normalization; teacher keeps random first64 query columns and initializes additional112 at zero.',
      similarity='Learned anchored176->64; anchor0.1/64; initial [I64,0].',
      residualization=False,scorer='Train and inference T0.2/family4, matched to prior split screen.',
      fixed='Response basis, donor values, decoder, cluster controls, ctrl19, gene shift, privileged FIT-response teacher contract.',
      selection='User-authorized HOLD development comparison; no parameter fitting outside FIT.',
      comparison_final_frozen_HOLD=.5894348329576722,confirmation_seeds='123460/123461/123462 for base and GO only' if os.environ.get('CONFIRM_SEEDS')=='true' else 'canonical only')
    c.write(args.out/'protocol.json',p)


def train(args):
    all_rows=[]
    original_teacher=d.train_teacher
    def train_once(out,mode):
        if not (out/'teachers'/mode/'teacher.pt').exists():original_teacher(out,mode)
    d.train_teacher=train_once
    original_modes=h.MODES
    seeds=(123460,123461,123462) if os.environ.get('CONFIRM_SEEDS')=='true' else (123460,)
    for seed in seeds:
        h.MODES=original_modes if seed==123460 else tuple(m for m in original_modes if m in ('split_balanced_learned','split_go_learned'))
        if not h.MODES:continue
        d.SEED=seed;c.base.seed_all(seed);h.train(args)
        all_rows.extend(c.panel.read_json(args.out/'metrics_before_HOLD.json'))
    h.MODES=original_modes;d.SEED=123460
    for row in all_rows:
        row['learned_interaction_head_weight_norm']=row.pop('learned_residual_head_weight_norm')
        row['residualization']=False
    c.write(args.out/'metrics_before_HOLD.json',all_rows)
    c.write(args.out/'prediction_freeze.json',{'all_predictions_frozen':True,'HOLD_truth_opened_for_new_predictions':False,'HOLD_development_selection_authorized':True,'prediction_hashes':{v['arm']:v['hold_prediction_sha256'] for v in all_rows}})


def verify(args):
    d.verify(args)
    z=c.panel.read_json(args.out/'runner_verification.json');z['scope']='All intact-interaction identities, teacher keys and completed student predictions replayed exactly; no residualization.'
    c.write(args.out/'runner_verification.json',z)


def install():
    h.MODES=MODES;h.install();d.build_identities=build_identities;d.data=data;d.initialize=initialize;h.data=data;h.initialize=initialize


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','train','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    c.base.seed_all(d.SEED);install();{'prepare':prepare,'train':train,'evaluate':d.evaluate,'verify':verify}[args.phase](args)
if __name__=='__main__':main()
