"""Complete the three-factor teacher cube after the single-factor screen."""
from __future__ import annotations
import argparse
import itertools
import math
import os
import shutil
from pathlib import Path
import numpy as np
from rico.experiments.archive import direct_mil_teacher_closure as c

PARENT=c.gap.ROOT/'36303982311-1'
NEW={'old_identity_projection':(0,0,1),'old_identity_targets':(0,1,0),'old_projection_targets':(1,0,0)}
ALL={**c.SPECS,**NEW}
ORDER=['rebuilt_archived_residuals','old_targets','old_projection_targets','original_replay']


def prepare(args):
    c.a.readout.guard();args.out.mkdir(parents=True,exist_ok=False)
    assert c.panel.read_json(PARENT/'runner_verification.json')['max_absolute_error']==0.
    assert c.panel.read_json(PARENT/'cloud_results.ref.json')['all_cloud_files_verified']
    manifest=c.panel.read_json(PARENT/'input_manifest.json')
    for name in ('family.npz','response_targets.npz','response64_bags.npz','old_response64_bags.npz','teacher_inputs.npz'):
        expected={**manifest['protocol']['inputs'],**manifest['files_sha256']}
        assert c.base.sha(PARENT/name)==expected[name]
        os.link(PARENT/name,args.out/name)
    for name in ('labels','teachers','arms'):shutil.copytree(PARENT/name,args.out/name,copy_function=os.link)
    for name in ('input_manifest.json','original_teacher_reconstruction.json','input_build.json','tune_freeze.json'):
        shutil.copyfile(PARENT/name,args.out/('parent_'+name))
    c.write(args.out/'protocol.json',{'phase':'three remaining coupled pairs; complete all eight teacher input combinations',
        'new_specs':NEW,'spec_fields':['teacher_identity','teacher_response_projection_and_normalization','teacher_coefficients_decoder_and_gene_targets'],
        'zero':'original modern frozen teacher component','one':'rebuilt restored-response component',
        'predeclared_restoration_path':ORDER,'path_basis':'prior screen mean TUNE effects; targets then projection then identity, declared before new HOLD evaluation',
        'parent_mean_TUNE':c.panel.read_json(PARENT/'tune_freeze.json')['mean_TUNE'],
        'selection':'mean TUNE PD across paired student seeds; fixed teacher epoch25 and student epoch16',
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'parent_viper':c.panel.read_json(PARENT/'cloud_results.ref.json')['snapshot'],
        'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False})


def teachers(args):
    for name,spec in NEW.items():c.train_one(args,name,spec)


def students(args):
    c.SPECS=NEW;c.students(args)
    rows=c.panel.read_json(PARENT/'tune_records.json')+c.panel.read_json(args.out/'tune_records.json')
    for row in rows:
        if row['variant'] not in NEW:row['reused_from_run']='36303982311'
    means={v:float(np.mean([r['tune_PD'] for r in rows if r['variant']==v])) for v in ALL}
    selected=max(means,key=means.get)
    c.write(args.out/'tune_records.json',rows)
    c.write(args.out/'tune_freeze.json',{'mean_TUNE':means,'selected':selected,'all_predictions_frozen':True,
        'HOLD_truth_opened_for_new_arms':False,'predeclared_restoration_path':ORDER,
        'prediction_hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows}})
    print('FULL_TEACHER_CUBE_FREEZE',means,selected,flush=True)


def evaluate(args):
    c.SPECS=ALL;c.evaluate(args)
    rows=c.panel.read_json(args.out/'results.json');cube={tuple(1-i for i in spec):name for name,spec in ALL.items() if spec is not None}
    result={'factor_labels':['original_identity','original_projection','original_targets'],'predeclared_path':ORDER,'groups':{}}
    for group in ('mean',*map(str,c.SEEDS)):
        rr=rows if group=='mean' else [r for r in rows if r['seed']==int(group)]
        fields={metric:{v:float(np.mean([r[field] for r in rr if r['variant']==v])) for v in ALL}
                for metric,field in [('TUNE','tune_PD'),('HOLD','step03_hold_PD')]}
        result['groups'][group]={}
        for metric,vals in fields.items():
            y={s:vals[v] for s,v in cube.items()};effects={}
            for n in (1,2,3):
                for subset in itertools.combinations(range(3),n):
                    total=0.
                    for bits in itertools.product((0,1),repeat=n):
                        key=[0,0,0]
                        for i,b in zip(subset,bits):key[i]=b
                        total+=(-1)**(n-sum(bits))*y[tuple(key)]
                    effects['+'.join(result['factor_labels'][i] for i in subset)]=total
            shapley={label:sum(value/len(key.split('+')) for key,value in effects.items() if label in key.split('+')) for label in result['factor_labels']}
            net=y[(1,1,1)]-y[(0,0,0)]
            assert abs(sum(shapley.values())-net)<1e-12
            path=[{'from':u,'to':v,'delta':vals[v]-vals[u],'value':vals[v]} for u,v in zip(ORDER,ORDER[1:])]
            result['groups'][group][metric]={'values':vals,'factorial_effects_at_rebuilt_baseline':effects,'symmetric_interaction_allocation':shapley,'net_original_minus_rebuilt':net,'path':path}
    # These prior runs hold student/training/readout fixed. Close the complete
    # original-vs-rebuilt40 difference with explicit duration/population/pipeline terms.
    duration=c.panel.read_json(c.ARCHIVE/'results.json');population=c.panel.read_json(c.PARENT/'results.json')
    result['waterfall']={}
    for group in ('mean',*map(str,c.SEEDS)):
        select=lambda rr:[r for r in rr if group=='mean' or r['seed']==int(group)]
        def meanvariant(rr,variant):
            found=[r['step03_hold_PD'] for r in select(rr) if r['variant']==variant]
            return float(np.mean(found)) if found else None
        result['waterfall'][group]={'duration_variants_available':sorted({r['variant'] for r in duration}),
            'population_variants_available':sorted({r['variant'] for r in population}),
            'teacher_component_path':result['groups'][group]['HOLD']['path'],
            'raw_residual_pipeline_delta':result['groups'][group]['HOLD']['values']['rebuilt_archived_residuals']-result['groups'][group]['HOLD']['values']['rebuilt_recomputed_residuals']}
    c.write(args.out/'factorial_accounting.json',result)
    print('FACTORIAL_MEAN',result['groups']['mean'],flush=True)


def verify(args):c.SPECS=ALL;c.verify(args)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','teachers','students','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    c.a.readout.guard();globals()[args.phase](args)

if __name__=='__main__':main()
