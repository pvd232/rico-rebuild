"""Intact interaction112 plus non-interaction supervised64; FIT-only source ablations."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from rico.experiments import direct_mil_ppi_dedup_heads as h
from rico.experiments import direct_mil_ppi_dedup_sequence as q
d,c,s=h.d,h.c,h.s
MODES=('split_raw_learned','split_balanced_learned','split_scale4_learned','split_go_learned','split_esm_learned','split_no_corum_learned')
ACTIVE_OUT=None
ORIGINAL_DATA=h.data
ORIGINAL_INIT=h.initialize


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
    raw=parts['physical_ppi112'];rms=float(np.sqrt(np.mean(raw[:d.NF].astype(np.float64)**2)));assert rms>0
    identities={};metas={}
    for mode in MODES:
        blocks=('gene_family',) if 'no_corum' in mode else ('gene_family','corum')
        if mode=='split_go_learned':blocks+=('go257',)
        if mode=='split_esm_learned':blocks+=('esm257',)
        saved=dict(d.PENALTIES)
        try:
            d.PENALTIES.update(go257=1.,esm257=1.)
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
      ablations='Raw learned-head control; scalar-balanced interaction; scale4; GO-only addition; ESM-only addition; CORUM removal.',
      initialization='Student raw-coordinate random function preserved under scalar normalization; teacher keeps random first64 query columns and initializes additional112 at zero.',
      similarity='Learned anchored176->64; anchor0.1/64; initial [I64,0].',
      residualization=False,scorer='Train and inference T0.2/family4, matched to prior split screen.',
      fixed='Response basis, donor values, decoder, cluster controls, ctrl19, gene shift, privileged FIT-response teacher contract.',
      selection='User-authorized HOLD development comparison; no parameter fitting outside FIT.',
      comparison_final_frozen_HOLD=.5894348329576722)
    c.write(args.out/'protocol.json',p)


def verify(args):
    d.verify(args)
    z=c.panel.read_json(args.out/'runner_verification.json');z['scope']='All intact-interaction identities, teacher keys and completed student predictions replayed exactly; no residualization.'
    c.write(args.out/'runner_verification.json',z)


def install():
    h.MODES=MODES;h.install();d.build_identities=build_identities;d.data=data;d.initialize=initialize;h.data=data;h.initialize=initialize


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','train','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    c.base.seed_all(d.SEED);install();{'prepare':prepare,'train':h.train,'evaluate':d.evaluate,'verify':verify}[args.phase](args)
if __name__=='__main__':main()
