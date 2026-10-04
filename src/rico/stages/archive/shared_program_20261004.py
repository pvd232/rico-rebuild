"""VIPER adapters for declared prepared inputs, training, and split evaluation."""
import json
from typing import Literal
import numpy as np
import torch
from viper.config import BuildConfig, TrainConfig, EvalConfig, MetricConfig
from viper.metrics import MetricContext
from rico.metrics.pearson_delta import pearson_delta
from viper.stages import StageContext, build, train, eval
from viper.resume import ResumeState, DataLoaderResumeState, DataLoaderConfiguration, save_resume_state
from viper.randomness import capture_main_process_rng
from rico.domain.shared_program.inputs import read_manifest, load_response_data, load_tensor_input
from rico.domain.shared_program.teacher import ResidentCellPool
from rico.domain.shared_program.architecture import Architecture
from rico.domain.shared_program.training import TrainingRecipe, train as fit_model
from rico.domain.shared_program.model import construct_model
from rico.domain.shared_program.inference import predict_split
from rico.domain.shared_program.serialization import seed_all, file_sha256, save_tensor_file, json_dumps


class SharedProgramTrainConfig(TrainConfig):
    seed: int = 123460
    predictor_passes: int = 32
    teacher_initial_epochs: int = 25
    program_rank: int = 32
    propagation_depth: Literal[0, 12] = 0
    initialization: Literal['response_only'] = 'response_only'
    program_fields: Literal[1,8,33] = 1
    process_fallback: Literal['pooled','evidence_shared'] = 'pooled'
    loading_conditioner: Literal['off','zero','real','shuffled'] = 'off'
    ag_context: Literal['bounded','affine','off'] = 'bounded'
    program_enabled: bool = True
    heterograph_enabled: bool = True
    identity_encoder: Literal['prepared_family64','biological','biological_shuffled'] = 'prepared_family64'
    corum_annotation: Literal['off','real'] = 'off'
    graph_annotation: Literal['off','go','gene_family'] = 'off'
    minimum_passes: int = 0
    plateau_patience: int = 3
    negative_margin: float = .003
    reference_curve: tuple[float, ...] = ()
    selection_metric: Literal['pearson_delta'] = 'pearson_delta'
    selection_split: Literal['tune'] = 'tune'


class ResponseEvalConfig(EvalConfig):
    split: Literal['tune', 'hold'] = 'hold'


@build(config=BuildConfig)
def publish_evaluation_data(context: StageContext[BuildConfig]) -> None:
    with np.load(context.inputs['source'],allow_pickle=False) as truth:
        np.savez_compressed(context.outputs['split'],perts=truth['perts'].astype(str),
                            rows=np.arange(len(truth['perts']),dtype=np.int64))
    context.outputs['truth'].write_bytes(context.inputs['source'].read_bytes())


@train(config=SharedProgramTrainConfig)
def train_shared_program(context: StageContext[SharedProgramTrainConfig]) -> None:
    manifest = read_manifest(context.inputs['manifest'])
    data = load_response_data(context.inputs['response_data'],manifest)
    state = load_tensor_input('dependency',context.inputs['dependency'],manifest)
    pool = ResidentCellPool(**load_tensor_input('cell_pool',context.inputs['cell_pool'],manifest))
    if file_sha256(context.inputs['tune_truth']) != manifest['files']['tune_truth']['sha256']:
        raise ValueError('TUNE truth hash differs from the prepared input manifest')
    with np.load(context.inputs['tune_truth'],allow_pickle=False) as truth:
        np.testing.assert_array_equal(truth['perts'].astype(str),data.perturbations['tune'])
        data.tune_truth = torch.as_tensor(truth['historical'],device='cuda')
    recipe = TrainingRecipe(seed=context.config.seed,predictor_passes=context.config.predictor_passes,
                            teacher_initial_epochs=context.config.teacher_initial_epochs,program_rank=context.config.program_rank,
                            propagation_depth=context.config.propagation_depth,
                            architecture=Architecture(initialization=context.config.initialization,program_fields=context.config.program_fields,
                                process_fallback=context.config.process_fallback,ag_context=context.config.ag_context,
                                loading_conditioner=context.config.loading_conditioner,
                                program_enabled=context.config.program_enabled,heterograph_enabled=context.config.heterograph_enabled,
                                identity_encoder=context.config.identity_encoder,corum_annotation=context.config.corum_annotation,
                                graph_annotation=context.config.graph_annotation),
                            minimum_passes=context.config.minimum_passes,plateau_patience=context.config.plateau_patience,
                            negative_margin=context.config.negative_margin,reference_curve=context.config.reference_curve)
    manifest_hash = file_sha256(context.inputs['manifest'])
    latest_predictions = {}
    def accept(payload):
        save_tensor_file(context.outputs['model'],dict(payload,input_manifest_sha256=manifest_hash))
        np.savez_compressed(context.outputs['selection_predictions'],
            prediction=latest_predictions['value'],target=data.tune_truth.cpu().numpy(),
            perts=np.asarray(data.perturbations['tune']),genes=np.asarray(data.gene_ids),split='tune')
    def score(predictions,targets,epoch):
        latest_predictions['value'] = predictions.cpu().numpy()
        return pearson_delta(MetricContext(config=MetricConfig()),predictions=predictions,targets=targets)
    def progress(row):
        print('SHARED_PROGRAM_EPOCH',json_dumps(row),flush=True)
    biological = (load_tensor_input('biological_inputs',context.inputs['biological_inputs'],manifest)
                  if context.config.identity_encoder != 'prepared_family64' else None)
    report,snapshot = fit_model(data,state,pool,recipe,score=score,accept=accept,
        progress=progress,biological_inputs=biological,measure_objective=lambda batch,epoch,step:
            context.metrics['shared_program_objective'].record(batch=vars(batch),epoch=epoch,step=step))
    save_tensor_file(context.outputs['training_snapshot'],snapshot)
    resume = ResumeState(optimizer_state=dict(predictor=snapshot['optimizer'],gain=snapshot['gain_optimizer'],
        teacher=snapshot['teacher_optimizer'],model=snapshot['model'],teacher_model=snapshot['teacher'],
        dependency=snapshot['dependency']),
        main_process_rng=capture_main_process_rng(context.numpy_generators,capture_legacy_global=True),
        dataloader=DataLoaderResumeState(configuration=DataLoaderConfiguration(workers=0),
            state_dict=dict(completed_epoch=snapshot['completed_epoch'],next_epoch=snapshot['completed_epoch']+1,
                pool_seen=snapshot['pool_seen'],seed=recipe.seed,dropout_schedule_base=343434)))
    save_resume_state(context.outputs['resume_state'],resume)
    report['external_preparation'] = manifest['scope']
    context.outputs['training_record'].write_text(json_dumps(report,indent=2)+'\n')


@eval(config=ResponseEvalConfig)
def evaluate_response(context: StageContext[ResponseEvalConfig]) -> None:
    manifest = read_manifest(context.inputs['manifest'])
    data = load_response_data(context.inputs['response_data'],manifest)
    saved = torch.load(context.inputs['model'],map_location='cuda',weights_only=True)
    if saved['schema_version'] != 3 or saved['input_manifest_sha256'] != file_sha256(context.inputs['manifest']):
        raise ValueError('Model and declared prepared inputs differ')
    seed_all(saved['seed'])
    env = data.environment(saved['dependency'])
    model,_ = construct_model(data,env,saved['seed'],saved['program_rank'],saved['propagation_depth'],Architecture(**saved['architecture']))
    model.load_state_dict(saved['model'],strict=True)
    split = context.config.split
    with np.load(context.inputs['test'],allow_pickle=False) as selection:
        rows = selection['rows']
        if rows.ndim != 1 or rows.dtype.kind not in 'iu' or len(np.unique(rows)) != len(rows):
            raise ValueError('Invalid evaluation row membership')
        if np.any(rows<0) or np.any(rows>=len(data.perturbations[split])):
            raise ValueError('Evaluation rows are outside the declared split')
        perts = np.asarray(data.perturbations[split]).astype(str)[rows]
        np.testing.assert_array_equal(selection['perts'].astype(str),perts)
    prediction = predict_split(model,env,split,torch.as_tensor(rows,device='cuda')).cpu().numpy()
    with np.load(context.inputs['scoring_truth'],allow_pickle=False) as truth:
        np.testing.assert_array_equal(perts,truth['perts'].astype(str))
        target = truth['historical']
        if prediction.shape != target.shape:
            raise ValueError('Prediction and target axes differ')
        for name in ('genes','response_gene_ids'):
            if name in truth:
                np.testing.assert_array_equal(data.gene_ids,truth[name].astype(str))
        np.savez_compressed(context.outputs['predictions'],prediction=prediction,target=target,
                            perts=perts,genes=np.asarray(data.gene_ids).astype(str),split=split)
