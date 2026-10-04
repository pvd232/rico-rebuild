"""Matched teacher-package x graph interaction under the locked learned scorer."""
from __future__ import annotations

import argparse
import gc
import os
import shutil
from pathlib import Path

import numpy as np
import torch

from rico.experiments.archive import direct_mil_balanced_validation as v
from rico.domain.balanced_identity_metric import BalancedIdentityMetricStudent

b,c,stage,previous,recipe=v.b,v.c,v.stage,v.previous,v.recipe
ORIGINAL_LOAD=previous.load
ORIGINAL_MAKE=v.make
ARMS={'A_context':(False,False),'teacher_only':(True,False),'graph_only':(False,True),'both':(True,True)}
ACTIVE='both'


class FactorialStudent(BalancedIdentityMetricStudent):
    def __init__(self,core,graph_enabled):
        super().__init__(core,'pre',.1)
        self.graph_enabled=graph_enabled

    def query(self,identity,graph):
        return self.core(identity,graph) if self.graph_enabled else self.core.student(identity)


def load():
    ctx,fit,keys,episode=ORIGINAL_LOAD()
    return ctx,fit,keys if ARMS[ACTIVE][0] else ctx['keys'],episode


def make(seed):
    original=ORIGINAL_MAKE(seed)
    return FactorialStudent(original.core,ARMS[ACTIVE][1])


def activate(arm):
    global ACTIVE
    ACTIVE=arm;previous.load=load;v.make=make


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    assert c.panel.read_json(v.BASE/'runner_verification.json')['verified']
    c.write(args.out/'input_references.json',dict(files=v.inputs()))
    for name in ('profile_definition.json','profile_groups.npz'):shutil.copyfile(v.BASE/name,args.out/name)
    c.write(args.out/'protocol.json',dict(source_commit=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        arms=ARMS,teacher_seed=123460,student_seed=123460,teacher_epochs=25,student_epochs=16,
        A_context='Aligned original25 teacher, graph off, with CURRENT C304 scorer and training recipe. This is not a replay of original A scorer/training.',
        teacher_factor='Original aligned25 teacher versus merged25 teacher with Control64, full176+64 FiLM, fading response anchor',
        graph_factor='Original spectral response graph plus unknown-node GenePT jointly on/off',
        matched='Same fresh student initialization, shared C304 learned balance, all176, W0.3x,20% donor hiding, VarPro, LR schedule, loss weights, gain1 and shift10000',
        reused_both='Frozen canonical C16 from36550500694; require exact state/prediction replay',
        no_teacher_refit=True,additional_students=3,no_seed_or_budget_sweep=True,
        interaction='PD(both)-PD(teacher_only)-PD(graph_only)+PD(A_context)',
        selection='TUNE ranking frozen before new HOLD scores; no automatic replacement of frozen baseline',
        individual_teacher_components_identified=False,HOLD_is_independent_test=False,baseline_pointer_changed=False))
    # Verify graph switching changes no fresh query at its zero-initialized graph input.
    activate('both');ctx,fit,keys,episode=load();on=make(123460).eval()
    activate('teacher_only');off=make(123460).eval()
    assert previous.calibration.equal(on.state_dict(),off.state_dict())
    with torch.no_grad():
        for split in stage.SPLITS:
            assert torch.equal(on.query(ctx['student_features'][split],ctx['graph'][split]),off.query(ctx['student_features'][split],ctx['graph'][split]))
    assert not torch.equal(keys,ctx['keys'])
    del on,off,ctx,fit,keys,episode;gc.collect();torch.cuda.empty_cache()
    rows=[]
    for arm in ('A_context','teacher_only','graph_only'):
        activate(arm)
        sub=argparse.Namespace(out=args.out/arm)
        row=v.train(sub,123460,16)
        row.update(arm=arm,model_path=arm+'/'+row['model_path'],teacher_added=ARMS[arm][0],graph_added=ARMS[arm][1])
        rows.append(row);c.write(args.out/'progress.json',rows)
    folder=args.out/'both/arms/s123460/epoch16';shutil.copytree(v.BASE_MODEL.parent,folder)
    (folder/'result.json').unlink()
    row=c.panel.read_json(folder/'prediction_freeze.json')
    row.update(arm='both',seed=123460,student_epochs=16,model_path=str((folder/'model.pt').relative_to(args.out)),teacher_added=True,graph_added=True)
    row.pop('phase',None);rows.append(row)
    selected=max(rows,key=lambda r:r['TUNE_PD'])['arm']
    c.write(args.out/'tune_selection.json',dict(selected=selected,rows=rows,HOLD_read_for_new_arms=False))
    selection_sha=c.base.sha(args.out/'tune_selection.json')
    hold=c.load(b.SOURCE/'active/parent/labels/hold.npz')
    for row in rows:
        p=c.load((args.out/row['model_path']).parent/'hold.npz')
        np.testing.assert_array_equal(p['perts'],hold['perts'])
        row['HOLD_PD']=float(c.panel.pearson_delta(p['gene_delta'],hold['gene_delta']))
        recipe.emit('FACTORIAL_RESULT',{k:row[k] for k in ('arm','TUNE_PD','HOLD_PD')})
    lookup={r['arm']:r for r in rows}
    effects={metric:dict(teacher_no_graph=lookup['teacher_only'][metric]-lookup['A_context'][metric],
        teacher_with_graph=lookup['both'][metric]-lookup['graph_only'][metric],
        graph_without_teacher=lookup['graph_only'][metric]-lookup['A_context'][metric],
        graph_with_teacher=lookup['both'][metric]-lookup['teacher_only'][metric],
        interaction=lookup['both'][metric]-lookup['teacher_only'][metric]-lookup['graph_only'][metric]+lookup['A_context'][metric])
        for metric in ('TUNE_PD','HOLD_PD')}
    c.write(args.out/'results.json',rows)
    c.write(args.out/'summary.json',dict(selected_by_TUNE=selected,effects=effects,selection_sha256=selection_sha,
        single_matched_seed=True,teacher_components_not_isolated=True,baseline_pointer_changed=False,
        original_A_recipe_factorial=False,current_learned_recipe_factorial=True))
    assert c.base.sha(args.out/'tune_selection.json')==selection_sha
    v.profiles(args,rows)
    recipe.emit('INTERACTION',effects)


def verify(args):
    assert v.inputs()==c.panel.read_json(args.out/'input_references.json')['files']
    summary=c.panel.read_json(args.out/'summary.json')
    assert summary['selection_sha256']==c.base.sha(args.out/'tune_selection.json')
    rows=c.panel.read_json(args.out/'results.json');assert len(rows)==4
    for row in rows:
        activate(row['arm']);ctx,fit,keys,episode=load();model=make(123460)
        path=args.out/row['model_path'];assert c.base.sha(path)==row['checkpoint_sha256']
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'])
        for split,pred in recipe.predict(model,ctx,keys).items():
            assert c.base.sha(path.parent/f'{split}.npz')==row['prediction_sha256'][split]
            for k,value in c.load(path.parent/f'{split}.npz').items():np.testing.assert_array_equal(pred[k],value)
        del model,ctx,fit,keys,episode;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'runner_verification.json',dict(verified=True,checkpoints_replayed=4,prediction_replay_max_error=0.,
        fresh_graph_on_off_initialization_exact=True,source_hashes_unchanged=True,reused_both_exact=True,
        matched_current_recipe=True,original_A_recipe=False,baseline_pointer_changed=False))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('run','verify'))
    p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    stage.t.s.a.b.guard();c.base.seed_all(123460);stage.d.PRESERVE_QUERY_CORE=True
    c.a.frozen.representations=stage.representations;torch.backends.mha.set_fastpath_enabled(False)
    globals()[args.phase](args)


if __name__=='__main__':main()
