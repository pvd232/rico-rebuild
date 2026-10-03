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
from viper.metrics import FloatComparator, MetricDependency, measure, max, min
from viper.outputs import StageOutputs, TrainOutputs, EvalOutputs, output
from viper.references import GitFileRef
from viper.repository import read_source
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env
from rico.stages.shared_program import (
    SharedProgramTrainConfig, publish_evaluation_data, train_shared_program,
    evaluate_response, ResponseEvalConfig,
)

from rico.artifact_loaders.path_file import load as load_file
from rico.metrics.pearson_delta import pearson_delta
from rico.metrics.shared_program_objective import shared_program_objective
from rico.artifact_loaders.resume_state import load as load_resume


def execute(root: Path, input_dir: str, experiment_id: str, *, propagation_depth=0, confirm=True, train_config=None):
    if propagation_depth not in (0, 12):
        raise ValueError("Supported process propagation depths are 0 and 12")
    train_config = train_config or SharedProgramTrainConfig(propagation_depth=propagation_depth)
    propagation_depth = train_config.propagation_depth
    train_implementation, eval_implementation = train_shared_program, evaluate_response
    if train_config.initialization == 'terminal_reference':
        from rico.stages.shared_program_terminal_reference import (
            train_terminal_reference, evaluate_terminal_reference,
        )
        train_implementation, eval_implementation = train_terminal_reference, evaluate_terminal_reference
    root = root.resolve()
    source = read_source(root)
    environment = LocalEnvSpec(compute=CUDAComputeSpec(model='NVIDIA L4', count=1),
        lockfile=GitFileRef(repository=source.repository, commit=source.commit, path='pyproject.toml'),
        python_env=observe_python_env())
    publish = stage(publish_evaluation_data, stage_id='publish_evaluation_data',
        inputs={'source': input('source', path=f'{input_dir}/hold_truth.npz', data_role='benchmark')},
        outputs=StageOutputs(truth=output(path='truth/hold.npz', loader=load_file, data_role='benchmark'),
            split=output(path='truth/hold_split.npz', loader=load_file, data_role='benchmark')),
        file_access='declared')
    published = execution.run(plan(experiment=experiment(experiment_id=experiment_id+'_truth',
        variants=(variant('canonical', stages=(publish,), estimator=publish.outputs['truth']),),
        replicates=(replicate(seed=train_config.seed),)), source=source, env=environment), repository_root=root)
    assert published.status == 'succeeded', published.status
    truth_ref = StageArtifactRef(stage_id='publish_evaluation_data', artifact_name='truth')
    test = run_artifact(published.reference, StageArtifactRef(stage_id='publish_evaluation_data', artifact_name='split'), path=f'{input_dir}/benchmark_test.npz', data_role='benchmark')
    truth = run_artifact(published.reference, truth_ref, path=f'{input_dir}/benchmark_truth.npz', data_role='benchmark')
    inputs = {name: input(name, path=f'{input_dir}/{filename}', data_role=role) for name, filename, role in (
        ('response_data','response_data.pt','training'), ('dependency','dependency.pt','training'),
        ('cell_pool','cell_pool.pt','training'), ('manifest','manifest.json','training'),
        ('tune_truth','tune_truth.npz','validation'))}
    loss = measure(shared_program_objective)
    training = stage(train_implementation, stage_id='train_shared_program', config=train_config,
        inputs=inputs, outputs=TrainOutputs(
            model=output(path='training/model.pt', loader=load_file, data_role='validation'),
            resume_state=output(path='training/resume.pt', loader=load_resume, data_role='validation'),
            training_snapshot=output(path='training/snapshot.pt', loader=load_file, data_role='validation'),
            training_record=output(path='training/training.json', loader=load_file, data_role='validation'),
            selection_predictions=output(path='training/tune_predictions.npz', loader=load_file, data_role='validation')),
        metrics=(loss,), objective=min(loss), file_access='declared', reuse='never')
    metric = measure(pearson_delta, dependencies=(MetricDependency(source='artifact', name='predictions', data_role='benchmark'),), comparator=FloatComparator(mode='exact'))
    evaluation = stage(eval_implementation, stage_id='evaluate_response', eval_id='response_hold', config=ResponseEvalConfig(split='hold'),
        inputs={**{k:inputs[k] for k in ('response_data','manifest')}, 'model':training.outputs['model'], 'test':test, 'scoring_truth':truth},
        split_inputs=('scoring_truth',), outputs=EvalOutputs(predictions=output(
            path='evaluation/predictions.npz', loader=load_file, data_role='benchmark')),
        metrics=(metric,), objective=max(metric), file_access='declared', reuse='never')
    study = experiment(experiment_id=experiment_id,
        variants=(variant(experiment_id, stages=(training,evaluation), estimator=training.outputs['model']),),
        replicates=(replicate(seed=train_config.seed),))
    specification = benchmark(benchmark_id=experiment_id, eval_id='response_hold', test=test,
        splits={'scoring_truth':truth}, metrics=(metric,))
    candidate = execution.run(plan(experiment=study, source=source, env=environment,
        benchmark=specification), repository_root=root)
    assert candidate.status == 'succeeded', candidate.status
    confirmation = (execution.benchmark(root, candidate.path, root/'benchmarks'/f'{experiment_id}.spec.yaml')
                    if confirm else None)
    result = dict(candidate=str(candidate.path.relative_to(root)),
        confirmation=str(confirmation.path.relative_to(root)) if confirmation is not None else None,
        status=confirmation.status if confirmation is not None else candidate.status,
        independently_verified=confirmation is not None and confirmation.status == 'verified',
        scope='Fresh training from prepared external inputs.', propagation_depth=propagation_depth,
        seed=train_config.seed, historical_five_seed_HOLD_mean=0.6208171248624657)
    (root/f'{experiment_id}_result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2), flush=True)
    if confirmation is not None and confirmation.status != 'verified':
        raise RuntimeError('VIPER benchmark parity failed; retain evidence for diagnosis')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--input-dir',default='inputs/shared_program_external')
    p.add_argument('--experiment-id',default='rico_shared_program_external_v1')
    p.add_argument('--propagation-depth',type=int,choices=(0,12),default=0)
    p.add_argument('--config',type=Path,help='JSON SharedProgramTrainConfig for one declared ablation')
    p.add_argument('--candidate-only',action='store_true',help='Run one VIPER candidate without independent confirmation')
    a=p.parse_args();execute(a.root,a.input_dir,a.experiment_id,
                            propagation_depth=a.propagation_depth,confirm=not a.candidate_only,
                            train_config=SharedProgramTrainConfig(**json.loads(a.config.read_text())) if a.config else None)

if __name__=='__main__':main()
