"""One fresh conditional source-removal fit with immutable matched reference."""
from pathlib import Path
import fcntl,json,os,subprocess,sys,time,traceback
import numpy as np
from rico.commands.run_architecture_suite import Suite,write,paired
from viper.serialization import parse_yaml_bytes
from viper.retention import evict_cloud_backed_run_files
from viper.references import ResolvedRunRef


def main():
    root=Path.cwd();name='corum_student_isolation_20261004';suite=Suite(root,name);out=suite.report
    lock=(out/'controller.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock.write(str(os.getpid()));lock.flush()
    def status(phase,**kwargs):write(out/'status.json',dict(status=phase,pid=os.getpid(),time=time.time(),source=suite.source,**kwargs))
    if (out/'result.json').exists():raise RuntimeError('Completed receipt exists; do not duplicate fit')
    try:
        gate=json.loads((out/'cuda_gate.json').read_text());assert gate['passed']
        parent=root/'reports/direct_mil_gap/regulatory_priors/architecture_cleanup/rico_family_study_20261003'
        reference=next(r for r in json.loads((parent/'all_arms.json').read_text()) if r['label']=='F64_prepared')
        write(out/'reference.json',reference)
        config=dict(reference['config'],reference_curve=reference['curve'])
        assert config['seed']==123464 and config['minimum_passes']==0 and config['plateau_patience']==3
        write(out/'config.json',config)
        experiment=name+'_student_minus_corum'
        status('training',arm='student_minus_corum')
        command=[sys.executable,'-m','rico.commands.publish_shared_program_benchmark','--root',str(root),
            '--input-dir','inputs/corum_student_removed','--experiment-id',experiment,
            '--config',str(out/'config.json'),'--candidate-only']
        with (out/'run.log').open('w') as log:
            child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in child.stdout:
                log.write(line);log.flush();print(line,end='',flush=True)
            if child.wait():raise RuntimeError(f'VIPER candidate failed: exit {child.returncode}')
        info=json.loads((root/(experiment+'_result.json')).read_text());run=(root/info['candidate']).parent
        train=run/'artifacts/train_shared_program'
        record=json.loads((train/'training_record/training/training.json').read_text());write(out/'training.json',record)
        tune=train/'selection_predictions/training/tune_predictions.npz'
        hold=run/'artifacts/evaluate_response/predictions/evaluation/predictions.npz'
        for split,path in [('tune',tune),('hold',hold)]:
            (out/(split+'_predictions.npz')).write_bytes(path.read_bytes())
        baseline_root=Path('/home/machina/rico-family-study')
        baseline_tune=baseline_root/reference['predictions']
        baseline_hold=baseline_root/reference['predictions'];baseline_hold=baseline_hold.with_name('hold_predictions.npz')
        comparisons={split:paired(base,out/(split+'_predictions.npz')) for split,base in [('tune',baseline_tune),('hold',baseline_hold)]}
        with np.load(hold) as z:
            from rico.commands.run_architecture_suite import pearson_rows
            hold_pd=float(pearson_rows(z['prediction'],z['target']).mean())
        terminal=parse_yaml_bytes((run/'resolved.ref.yaml').read_bytes())
        result=dict(**info,source=suite.source,reference_source=reference['source'],config=config,
            tune=record['selection']['value'],hold=hold_pd,selected_epoch=record['selected_epoch'],
            completed_passes=record['completed_passes'],termination=record['termination'],
            comparisons=comparisons,HOLD_used_for_selection=False,terminal_ref=terminal,
            reference_reused=True,independent_confirmation=False)
        write(out/'result.json',result)
        (out/'RESULTS.md').write_text('# CORUM direct-student removal\n\n'
            f"TUNE PD: {result['tune']:.9f}; diagnostic HOLD PD: {hold_pd:.9f}. "
            f"Selected pass {result['selected_epoch']} of {result['completed_passes']}; {result['termination']}.\n\n"
            f"Matched TUNE change: {comparisons['tune']['delta']:+.9f}; HOLD change: {comparisons['hold']['delta']:+.9f}.\n\n"
            'Reference: independently verified F64_prepared seed123464. Student-only source removal; teacher, graph proxies, existing CORUM process memberships, and control retained. Conditional single-seed evidence. No graph-transfer claim.\n')
        status('preserving_artifacts');suite.publish()
        evicted=evict_cloud_backed_run_files(root,ResolvedRunRef.model_validate(terminal))
        write(out/'eviction.json',evicted.model_dump(mode='json'))
        status('publishing_report',tune=result['tune'],hold=hold_pd);suite.publish()
        files={str(p.relative_to(root)):p for p in out.iterdir() if p.suffix in ('.pt','.md')}
        refs=suite.cloud.resolved_files(suite.destination,files)
        for ref in refs.values():suite.cloud.verify_file(ref)
        write(out/'additional_cloud_refs.json',{k:v.model_dump(mode='json') for k,v in refs.items()})
        subprocess.run(['git','add',str(out/'RESULTS.md'),str(out/'result.json'),str(out/'reference.json'),str(out/'preparation.json'),str(out/'cuda_gate.json')],check=True)
        subprocess.run(['git','commit','-m','Report isolated CORUM student removal and diagnostic HOLD'],check=True)
        subprocess.run(['git','push','origin','HEAD:feat/clean-architecture-suite-20261003'],check=True)
        status('complete',tune=result['tune'],hold=hold_pd);suite.publish()
        print(json.dumps(result,indent=2),flush=True)
    except BaseException:
        status('failed',traceback=traceback.format_exc());raise

if __name__=='__main__':main()
