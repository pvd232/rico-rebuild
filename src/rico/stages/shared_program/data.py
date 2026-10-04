"""Declared MIL data boundary."""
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

@build(config=BuildConfig)
def publish_evaluation_data(context: StageContext[BuildConfig]) -> None:
    with np.load(context.inputs['source'],allow_pickle=False) as truth:
        np.savez_compressed(context.outputs['split'],perts=truth['perts'].astype(str),
                            rows=np.arange(len(truth['perts']),dtype=np.int64))
    context.outputs['truth'].write_bytes(context.inputs['source'].read_bytes())
