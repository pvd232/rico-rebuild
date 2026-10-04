"""Composable Viper artifact graph for the selected alternating MIL architecture."""

from viper.authoring import stage, experiment, variant, replicate
from viper.outputs import StageOutputs, TrainOutputs, EvalOutputs, output
from viper.metrics import measure, min, max, FloatComparator, MetricDependency
from viper.benchmark import benchmark
from rico.artifact_loaders.path_file import load as load_file
from rico.artifact_loaders.resume_state import load as load_resume
from rico.stages.shared_program import (
    ResponseEvalConfig,
    publish_evaluation_data,
    train_shared_program,
    evaluate_response,
)
from rico.stages.shared_program.preparation import (
    annotation_memberships,
    fit_annotation_family,
    canonical_proxy_geometry,
)
from rico.stages.shared_program.teacher import initialize_cell_teacher
from rico.stages.shared_program.config import CellTeacherConfig
from rico.metrics.pearson_delta import pearson_delta
from rico.metrics.shared_program_objective import shared_program_objective
from rico.metrics.reconstruction_mse import reconstruction_mse
from rico.stages.shared_program.response import response_coordinates
from rico.stages.shared_program.control import predict_control_state


def artifact(path, role="training"):
    return output(path=path, loader=load_file, data_role=role)


def declare_evaluation_data(source):
    return stage(
        publish_evaluation_data,
        stage_id="publish_evaluation_data",
        inputs={"source": source},
        outputs=StageOutputs(
            truth=artifact("truth/hold.npz", "benchmark"),
            split=artifact("truth/hold_split.npz", "benchmark"),
        ),
        file_access="declared",
    )


def declare_family_preparation(inputs, annotation_inputs):
    memberships = stage(
        annotation_memberships,
        stage_id="annotation_memberships",
        inputs={
            **annotation_inputs,
            **{k: inputs[k] for k in ("manifest", "response_data")},
        },
        outputs=StageOutputs(annotations=artifact("annotations.pt")),
        file_access="declared",
        reuse="verified",
    )
    family = stage(
        fit_annotation_family,
        stage_id="fit_family64",
        inputs={
            **{
                k: inputs[k]
                for k in (
                    "manifest",
                    "dependency",
                    "response_components",
                    "control_components",
                )
                if k in inputs
            },
            "annotations": memberships.outputs["annotations"],
        },
        outputs=StageOutputs(
            dependency=artifact("dependency.pt", "validation"),
            manifest=artifact("manifest.json", "validation"),
            fit_record=artifact("family_fit.json", "validation"),
        ),
        file_access="declared",
        reuse="verified",
    )
    return (memberships, family), {
        **inputs,
        **{k: family.outputs[k] for k in ("manifest", "dependency")},
    }


def declare_training_pipeline(inputs, config, *, annotation_inputs=None):
    """Build preparation, initial teacher, and coupled predictor/teacher stages."""
    component_inputs = {
        k: inputs[k] for k in ("response_data", "dependency", "manifest")
    }
    response = stage(
        response_coordinates,
        stage_id="response_coordinates",
        inputs=component_inputs,
        outputs=StageOutputs(
            response_components=artifact("response_components.pt", "validation")
        ),
        file_access="declared",
        reuse="verified",
    )
    controls = stage(
        predict_control_state,
        stage_id="predict_control_state",
        inputs=component_inputs,
        outputs=StageOutputs(
            control_components=artifact("control_components.pt", "validation")
        ),
        file_access="declared",
        reuse="verified",
    )
    if config.teacher_initial_epochs != 25:
        raise ValueError("The selected recipe requires 25 initial teacher epochs")
    stages = [response, controls]
    inputs = {
        **inputs,
        "response_components": response.outputs["response_components"],
        "control_components": controls.outputs["control_components"],
    }
    if annotation_inputs is not None:
        fitted, inputs = declare_family_preparation(inputs, annotation_inputs)
        stages.extend(fitted)
    if config.identity_encoder == "prepared_family64":
        geometry = stage(
            canonical_proxy_geometry,
            stage_id="canonical_proxy_geometry",
            inputs={
                k: inputs[k]
                for k in (
                    "response_data",
                    "dependency",
                    "manifest",
                    "response_components",
                )
                if k in inputs
            },
            outputs=StageOutputs(geometry=artifact("proxy_geometry.pt", "validation")),
            file_access="declared",
            reuse="verified",
        )
        teacher_metric = measure(
            reconstruction_mse,
            dependencies=(
                MetricDependency(
                    source="artifact", name="predictions", data_role="validation"
                ),
            ),
            comparator=FloatComparator(mode="exact"),
        )
        teacher = stage(
            initialize_cell_teacher,
            stage_id="initialize_cell_teacher",
            config=CellTeacherConfig(seed=config.seed),
            inputs={
                k: inputs[k]
                for k in (
                    "response_data",
                    "dependency",
                    "cell_pool",
                    "manifest",
                    "response_components",
                    "control_components",
                )
            },
            outputs=TrainOutputs(
                model=artifact("teacher.pt", "validation"),
                resume_state=output(
                    path="teacher_resume.pt", loader=load_resume, data_role="validation"
                ),
                predictions=artifact("teacher_reconstruction.npz", "validation"),
            ),
            metrics=(teacher_metric,),
            objective=min(teacher_metric),
            file_access="declared",
            reuse="verified",
        )
        stages.extend((geometry, teacher))
        inputs = {
            **inputs,
            "teacher": teacher.outputs["model"],
            "proxy_geometry": geometry.outputs["geometry"],
        }
    loss, selection = measure(shared_program_objective), measure(pearson_delta)
    training = stage(
        train_shared_program,
        stage_id="train_shared_program",
        config=config,
        inputs=inputs,
        outputs=TrainOutputs(
            model=artifact("training/model.pt", "validation"),
            resume_state=output(
                path="training/resume.pt", loader=load_resume, data_role="validation"
            ),
            training_snapshot=artifact("training/snapshot.pt", "validation"),
            training_record=artifact("training/training.json", "validation"),
            selection_predictions=artifact(
                "training/tune_predictions.npz", "validation"
            ),
        ),
        metrics=(loss, selection),
        objective=max(selection),
        file_access="declared",
        reuse="never",
    )
    stages.append(training)
    return tuple(stages), training, inputs


def declare_shared_program(
    experiment_id, inputs, test, truth, config, *, annotation_inputs=None
):
    stages, training, prepared = declare_training_pipeline(
        inputs, config, annotation_inputs=annotation_inputs
    )
    metric = measure(
        pearson_delta,
        dependencies=(
            MetricDependency(
                source="artifact", name="predictions", data_role="benchmark"
            ),
        ),
        comparator=FloatComparator(mode="exact"),
    )
    evaluation = stage(
        evaluate_response,
        stage_id="evaluate_response",
        eval_id="response_hold",
        config=ResponseEvalConfig(split="hold"),
        inputs={
            **{k: prepared[k] for k in ("response_data", "manifest")},
            "model": training.outputs["model"],
            "test": test,
            "scoring_truth": truth,
        },
        split_inputs=("scoring_truth",),
        outputs=EvalOutputs(
            predictions=artifact("evaluation/predictions.npz", "benchmark")
        ),
        metrics=(metric,),
        objective=max(metric),
        file_access="declared",
        reuse="never",
    )
    study = experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                experiment_id,
                stages=(*stages, evaluation),
                estimator=training.outputs["model"],
            ),
        ),
        replicates=(replicate(seed=config.seed),),
    )
    specification = benchmark(
        benchmark_id=experiment_id,
        eval_id="response_hold",
        test=test,
        splits={"scoring_truth": truth},
        metrics=(metric,),
    )
    return study, specification
