"""Exact full-population cell cache and matched teacher augmentation experiments."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
from pathlib import Path

import numpy as np
import torch

from rico.experiments import direct_mil_expanded_recovery as r

x,c,stage,recipe=r.x,r.c,r.stage,r.recipe


def prepare(args):
    args.out.mkdir(parents=True,exist_ok=True)
    original=r.SOURCE
    assert c.panel.read_json(original.parent/'runner_verification.json')['verified']
    refs={}
    folder=args.out/'expanded';folder.mkdir()
    for relative in ('inputs.npz','teacher_inputs.npz','input_references.json'):
        path=x.cloud_file(original.parent,'expanded/'+relative,refs,'cloud_results.ref.json')
        if relative!='teacher_inputs.npz':shutil.copy2(path,folder/relative)
    c.write(args.out/'protocol.json',dict(source_commit=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        parent=str(original),parent_snapshot=c.panel.read_json(original.parent/'cloud_results.ref.json')['snapshot'],
        population='Historical treated cells + current 5-MAD-QC controls',FIT=1703,TUNE=82,HOLD=272,
        purpose='Export every FIT cell in the exact frozen response64 frame; reproduce every original 192-cell input',
        normalization='Original valid-192 FIT moments retained, excluding padding; no frame or target refit',
        no_ensemble=True,production_pointer_changed=False))
    x.cells(argparse.Namespace(out=args.out,split='expanded',export_all_cells=True))
    old=c.load(original/'teacher_inputs.npz');rebuilt=c.load(folder/'teacher_inputs.npz')
    for key,value in old.items():np.testing.assert_array_equal(rebuilt[key],value,err_msg=key)
    full=c.load(folder/'all_cells.npz');offsets=full['offsets'];ids=full['cell_ids']
    np.testing.assert_array_equal(full['perts'],old['perts_fit'])
    np.testing.assert_array_equal(np.diff(offsets),old['counts'])
    assert len(set(ids))==len(ids) and offsets[-1]==len(full['values'])
    covered=0
    for i in range(len(offsets)-1):
        a,b=offsets[i:i+2];lookup={cid:j for j,cid in enumerate(ids[a:b])}
        index=np.array([lookup[cid] for cid in old['cell_ids'][i,old['masks'][i]]])
        np.testing.assert_array_equal(full['values'][a:b][index],old['new_bags'][i,old['masks'][i]])
        covered+=len(index)
    c.write(args.out/'input_references.json',dict(files=refs))
    result=dict(verified=True,FIT_cells=len(ids),original_sampled_cells=covered,added_cells=len(ids)-covered,
        max_cells_per_perturbation=int(np.diff(offsets).max()),counts_quantiles=np.quantile(np.diff(offsets),[0,.5,.9,.99,1]).tolist(),
        original_input_replay_max_error=0.,normalization_unchanged=True,axes_unchanged=True,
        all_cells_sha256=c.base.sha(folder/'all_cells.npz'),no_TUNE_HOLD_cells=True)
    c.write(args.out/'runner_verification.json',result);recipe.emit('ALL_CELL_CACHE_VERIFIED',result)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare',))
    p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    assert os.environ.get('GITHUB_ACTIONS')=='true' and socket.gethostname()=='mantra-rico-l4'
    assert torch.cuda.is_available() and 'L4' in torch.cuda.get_device_name(0)
    c.base.seed_all(123460);stage.d.PRESERVE_QUERY_CORE=True;torch.backends.mha.set_fastpath_enabled(False)
    globals()[args.phase](args)


if __name__=='__main__':main()
