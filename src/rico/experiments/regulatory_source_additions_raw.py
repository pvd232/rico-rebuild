"""Explicit recipe binding for broader Joung source extraction.

The shared v1 runner supplies unchanged ridge, training, scoring and publication.
The only source-builder substitution is the versioned raw-axis implementation.
Both implementations, both plans and this binding enter every code receipt.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from rico.experiments import regulatory_source_additions as runner
from rico.experiments import regulatory_source_features_raw as raw_features

PARENT = runner.base.EXP/'regulatory_source_additions/36114330167'
ORIGINAL_PLAN = runner.PLAN
runner.PLAN = Path('experiments/grn_recovery/source_addition_raw_axis_plan.v2.yaml')
runner.features = raw_features
original_code = runner.code


def code():
    return {**original_code(),str(Path(__file__)):runner.base.sha(Path(__file__)),
            str(Path(raw_features.shared.__file__)):runner.base.sha(Path(raw_features.shared.__file__)),
            str(ORIGINAL_PLAN):runner.base.sha(ORIGINAL_PLAN)}

runner.code = code


def check_controls(out,models=False):
    controls = [c for c in runner.CONFIGS if c['joung_penalty'] is None]
    records=[]
    for cfg in controls:
        name=cfg['name']
        with np.load(out/(name+'_family64.npz')) as a,np.load(PARENT/(name+'_family64.npz')) as b:
            if a.files!=b.files:raise ValueError('control identity fields changed')
            for key in a.files:np.testing.assert_array_equal(a[key],b[key])
        if models:
            for seed in runner.SEEDS:
                local=out/str(seed);parent=PARENT/str(seed)
                a=torch.load(local/(name+'.pt'),map_location='cpu',weights_only=False)
                b=torch.load(parent/(name+'.pt'),map_location='cpu',weights_only=False)
                if a['policy']!=b['policy']:raise ValueError('Joung-off TUNE policy changed')
                for key in a['state_dict']:torch.testing.assert_close(a['state_dict'][key],b['state_dict'][key],rtol=0,atol=0)
                with np.load(local/(name+'_prediction.npz')) as aa,np.load(parent/(name+'_prediction.npz')) as bb:
                    for key in aa.files:np.testing.assert_array_equal(aa[key],bb[key])
                records.append({'name':name,'seed':seed,'parent_checkpoint_sha256':runner.base.sha(parent/(name+'.pt'))})
    return {'status':'verified','identity_controls_exact':len(controls),'model_controls_exact':len(records),
            'records':records,'parent_run':36114330167,'new_source':'raw/X','no_model_or_penalty_change':True}


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('prepare','train','predict','score','verify','publish'))
    p.add_argument('--output',required=True,type=Path);a=p.parse_args();out=a.output
    if a.phase=='prepare':
        out.mkdir(parents=True,exist_ok=True)
        if not (out/'prepared.json').exists():
            expected='dd277a6c0d85c1b2eb90ceb80bb8963feee37907c5cf69ea180b670a44a40368'
            if runner.base.sha(PARENT/'summary.json')!=expected:raise ValueError('parent result changed')
            runner.base.save_json(out/'parent_comparison.ref.json',{'run_id':36114330167,'summary_sha256':expected,
                'cloud':runner.read(PARENT/'cloud_snapshot.ref.json'),'source_matrix_scope_run':36115417800,
                'reason':'recover broader measured gene axis; keep prior processed-X results and all modeling settings'})
            shutil.copy2(runner.base.EXP/'joung_matrix_scope/36115417800/matrix_scope.json',out/'source_matrix_scope.json')
        runner.prepare(out)
        print('RAW_AXIS_PRETRAIN_CONTROLS',json.dumps(check_controls(out)),flush=True)
    elif a.phase=='verify':
        runner.verify(out);checks=check_controls(out,models=True)
        runner.base.save_json(out/'raw_axis_control_verification.json',checks)
        receipt=runner.read(out/'verified_receipt.json')
        receipt.update({'parent_Joung_off_controls_exact':12,'source_matrix':'raw/X',
                        'raw_axis_control_receipt_sha256':runner.base.sha(out/'raw_axis_control_verification.json')})
        runner.base.save_json(out/'verified_receipt.json',receipt)
        print('RAW_AXIS_CONTROLS_VERIFIED',json.dumps(checks),flush=True)
    elif a.phase=='publish':
        if runner.read(out/'raw_axis_control_verification.json')['model_controls_exact']!=12:
            raise ValueError('parent controls not verified')
        runner.publish(out)
    else:
        getattr(runner,a.phase)(out)

if __name__=='__main__':main()
