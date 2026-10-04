"""Declared MIL evaluation boundary."""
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
from rico.stages.shared_program.config import SharedProgramTrainConfig, ResponseEvalConfig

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
