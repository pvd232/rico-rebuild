"""Validate the requested donor-withholding plus calibrated-ridge recipe."""
from pathlib import Path
import argparse,json,shutil
from rico.experiments import direct_mil_varpro_episodic as exp

RIDGE=.01
CODE=['src/rico/experiments/direct_mil_donor_ridge_combined.py',
      '.github/workflows/direct-mil-donor-ridge-combined.yml',
      'reports/direct_mil_donor_ridge_combined_protocol_2026-09-28.md']

def run(out):
    exp.RIDGE=RIDGE
    exp.run(out,('combined',),exp.TEACHERS)
    reference=Path('reports/varpro_episodic_20260928')
    old_manifest=json.loads((reference/'model_manifest.json').read_text())
    old_results=json.loads((reference/'results.json').read_text())
    fresh=json.loads((out/'results.json').read_text())
    matches={}
    for seed in exp.TEACHERS:
        name=f'teachers/d128/{seed}/keys.npy'
        matches[name]=exp.sha(out/name)==old_manifest['files_sha256'][name]
    for name in ('fit_inputs.pt','inference_context.pt','graph_tensors.pt','evaluation_arrays.npz'):
        matches[name]=exp.sha(out/name)==old_manifest['files_sha256'][name]
    assert all(matches.values()),matches
    pairs=[]
    for row in fresh['rows']:
        old=next(r for r in old_results['rows'] if r['variant']=='episodic' and all(r[k]==row[k] for k in ('teacher_seed','student_seed','student_epoch')))
        pairs.append(dict(config=row['config'],teacher_seed=row['teacher_seed'],student_seed=row['student_seed'],epoch=row['student_epoch'],
            hold=row['hold_PD'],tune=row['tune_PD'],donor_only_hold=old['hold_PD'],donor_only_tune=old['tune_PD'],
            hold_delta=row['hold_PD']-old['hold_PD'],tune_delta=row['tune_PD']-old['tune_PD']))
    audit=dict(reference_run=36403626930,matched_teacher_keys_and_inputs=matches,reference_after_training_only=True,pairs=pairs,
        calibration='reports/donor_confirm_20260928/ridge_calibration.json',old_model_supervision=False)
    pre=json.loads((out/'preflight.json').read_text());pre['paired_donor_reference']=audit;exp.write(out/'preflight.json',pre)
    protocol=json.loads((out/'protocol.json').read_text());protocol.pop('promise_rule',None);protocol.pop('combination_rule',None)
    protocol.update(user_requested_combination=True,old_screen_gate_overridden_by_user_request=True,
        reference='Previously verified donor-only panel; freshly trained teachers must reproduce exact key hashes',
        hypothesis='Calibrated ridge reconstruction can coexist with retained donor withholding',
        interpretation='Report the combination directly; never infer its score by adding separate effects.')
    exp.write(out/'protocol.json',protocol)
    for name in CODE:
        target=out/'code'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,target)
    manifest=json.loads((out/'model_manifest.json').read_text())
    manifest['files_sha256']={str(p.relative_to(out)):exp.sha(p) for p in out.rglob('*') if p.is_file() and p.name!='model_manifest.json'}
    exp.write(out/'model_manifest.json',manifest)
    exp.emit('COMBINED_PAIRS',[r for r in pairs if r['epoch']==32])

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','verify'));p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    exp.RIDGE=RIDGE
    if a.command=='run':run(a.out)
    else:exp.verify(a.out)

if __name__=='__main__':main()
