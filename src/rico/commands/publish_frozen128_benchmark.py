"""Publish fresh 128/32 training and VIPER's independent same-seed confirmation.

Prepared inputs are external in this first pass. The training and evaluation
stages use only declared data paths; no historical predictor is a training input.
"""
import argparse
import json
from pathlib import Path
from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import experiment, input, plan, replicate, run_artifact, stage, variant
from viper.benchmark import benchmark
from viper.metrics import FloatComparator, MetricDependency, measure, max
from viper.outputs import StageOutputs, TrainOutputs, EvalOutputs, output
from viper.references import GitFileRef
from viper.repository import read_source
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env
from rico.stages.frozen128_viper import (
    Frozen128TrainConfig, publish_truth, train_frozen128,
    evaluate_frozen128,
)

from rico.artifact_loaders.path_file import load as load_file
from rico.stages.frozen128_metrics import tune_pd, hold_pd
from rico.artifact_loaders.resume_state import load as load_resume


def execute(root: Path, input_dir: str, experiment_id: str):
    root = root.resolve()
    source = read_source(root)
    environment = LocalEnvSpec(compute=CUDAComputeSpec(model='NVIDIA L4', count=1),
        lockfile=GitFileRef(repository=source.repository, commit=source.commit, path='pyproject.toml'),
        python_env=observe_python_env())
    publish = stage(publish_truth, stage_id='publish_truth',
        inputs={'source': input('source', path=f'{input_dir}/hold_truth.npz', data_role='benchmark')},
        outputs=StageOutputs(truth=output(path='truth/hold.npz', loader=load_file, data_role='benchmark')),
        file_access='declared')
    published = execution.run(plan(experiment=experiment(experiment_id=experiment_id+'_truth',
        variants=(variant('canonical', stages=(publish,), estimator=publish.outputs['truth']),),
        replicates=(replicate(seed=123460),)), source=source, env=environment), repository_root=root)
    assert published.status == 'succeeded', published.status
    truth_ref = StageArtifactRef(stage_id='publish_truth', artifact_name='truth')
    test = run_artifact(published.reference, truth_ref, path=f'{input_dir}/benchmark_test.npz', data_role='benchmark')
    truth = run_artifact(published.reference, truth_ref, path=f'{input_dir}/benchmark_truth.npz', data_role='benchmark')
    inputs = {name: input(name, path=f'{input_dir}/{filename}', data_role=role) for name, filename, role in (
        ('runtime','runtime.pt','training'), ('dependency','dependency.pt','training'),
        ('cell_pool','cell_pool.pt','training'), ('manifest','manifest.json','training'),
        ('tune_truth','tune_truth.npz','validation'))}
    tune = measure(tune_pd)
    training = stage(train_frozen128, stage_id='train_frozen128', config=Frozen128TrainConfig(),
        inputs=inputs, outputs=TrainOutputs(
            model=output(path='training/model.pt', loader=load_file, data_role='validation'),
            resume_state=output(path='training/resume.pt', loader=load_resume, data_role='validation'),
            training_snapshot=output(path='training/snapshot.pt', loader=load_file, data_role='validation'),
            training_record=output(path='training/training.json', loader=load_file, data_role='validation')),
        metrics=(tune,), objective=max(tune), file_access='declared', reuse='never')
    metric = measure(hold_pd, dependencies=(MetricDependency(source='artifact', name='predictions', data_role='benchmark'),), comparator=FloatComparator(mode='exact'))
    evaluation = stage(evaluate_frozen128, stage_id='evaluate_frozen128', eval_id='frozen128_hold',
        inputs={**inputs, 'model':training.outputs['model'], 'test':test, 'scoring_truth':truth},
        split_inputs=('scoring_truth',), outputs=EvalOutputs(predictions=output(
            path='evaluation/predictions.npz', loader=load_file, data_role='benchmark')),
        metrics=(metric,), objective=max(metric), file_access='declared', reuse='never')
    study = experiment(experiment_id=experiment_id,
        variants=(variant('frozen128_shared32', stages=(training,evaluation), estimator=training.outputs['model']),),
        replicates=(replicate(seed=123460),))
    specification = benchmark(benchmark_id=experiment_id, eval_id='frozen128_hold', test=test,
        splits={'scoring_truth':truth}, metrics=(metric,))
    candidate = execution.run(plan(experiment=study, source=source, env=environment,
        benchmark=specification), repository_root=root)
    assert candidate.status == 'succeeded', candidate.status
    confirmation = execution.benchmark(root, candidate.path, root/'benchmarks'/f'{experiment_id}.spec.yaml')
    result = dict(candidate=str(candidate.path.relative_to(root)), confirmation=str(confirmation.path.relative_to(root)),
        status=confirmation.status, scope='Fresh training from prepared external inputs; same-seed confirmation.',
        seed=123460, historical_five_seed_HOLD_mean=0.6208171248624657)
    (root/'viper_frozen128_result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2), flush=True)
    if confirmation.status != 'verified':
        raise RuntimeError('VIPER benchmark parity failed; retain evidence for diagnosis')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--input-dir',default='inputs/frozen128_external')
    p.add_argument('--experiment-id',default='rico_frozen128_external_v1')
    a=p.parse_args();execute(a.root,a.input_dir,a.experiment_id)

if __name__=='__main__':main()
