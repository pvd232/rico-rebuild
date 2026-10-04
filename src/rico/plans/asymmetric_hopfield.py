"""Native component graph for the September 27 asymmetric Hopfield release."""

from viper.authoring import stage, experiment, variant, replicate, input
from viper.outputs import StageOutputs, TrainOutputs, EvalOutputs, output
from viper.metrics import measure, max, FloatComparator, MetricDependency
from viper.benchmark import benchmark
from rico.plans.shared_program import artifact as shared_artifact
from rico.artifact_loaders.resume_state import load as load_resume
from rico.stages.hopfield.config import (
    HopfieldInputsConfig,
    HopfieldFamilyConfig,
    HopfieldTrainConfig,
    HopfieldEvalConfig,
    HopfieldCalibrationConfig,
)
from rico.stages.hopfield.preparation import (
    import_frozen_inputs,
    donor_key_geometry,
    response_teacher,
    loss_calibration,
)
from rico.stages.hopfield.training import train_encoder
from rico.stages.hopfield.inference import (
    donor_memory,
    encode_queries,
    evaluate_hopfield,
)
from rico.metrics.hopfield_objective import (
    hopfield_objective,
    hopfield_selection_pearson,
)
from rico.metrics.pearson_delta import pearson_delta
from rico.stages.hopfield.family import (
    replace_family64,
    FamilyTransferConfig,
    export_mil_family64,
)
from rico.stages.hopfield.family_fit import fit_hopfield_family, FAMILY_SOURCES


def artifact(path, role="validation"):
    # The imported historical bundle contains TUNE truth; keep conservative lineage roles.
    return shared_artifact(path, role)


def family_prior_inputs(directory="inputs/hopfield/family_priors"):
    return {
        **{
            name: input(name, path=f"{directory}/{name}.npz", data_role="training")
            for name in FAMILY_SOURCES
        },
        "catalog": input(
            "catalog", path=f"{directory}/gene_catalog.json", data_role="training"
        ),
        "source_contract": input(
            "source_contract",
            path="configs/hopfield_family_sources.json",
            data_role="training",
        ),
    }


def declare_mil_family_export(sources):
    """Export the canonical MIL Family64 with its validated identity and source contract."""
    if set(sources) != {"catalog", "manifest", "dependency", "annotations"}:
        raise ValueError(
            "MIL export requires catalog, manifest, dependency and annotations"
        )
    return stage(
        export_mil_family64,
        stage_id="export_mil_family64",
        inputs=sources,
        outputs=StageOutputs(family=artifact("family64.pt")),
        file_access="declared",
        reuse="verified",
    )


def declare_hopfield_training(
    source,
    release,
    *,
    preset="expanded",
    config=None,
    family=None,
    catalog=None,
    family_scale=1.0,
    family_sources=None,
    family_config=None,
    historical_family=False,
):
    config = config or HopfieldTrainConfig()
    imported = stage(
        import_frozen_inputs,
        stage_id="hopfield_inputs",
        config=HopfieldInputsConfig(preset=preset),
        inputs={"source": source, "release": release},
        outputs=StageOutputs(
            fit_data=artifact("fit.pt"),
            queries=artifact("queries.pt"),
            validation=artifact("tune.pt", "validation"),
        ),
        file_access="declared",
        reuse="verified",
    )
    fit, queries, validation = (
        imported.outputs[k] for k in ("fit_data", "queries", "validation")
    )
    prefix = (imported,)
    if family is not None and family_sources is not None:
        raise ValueError("Choose one explicit Family64 producer")
    if family is None and family_sources is None and not historical_family:
        raise ValueError(
            "Fresh Family64 source inputs are required; frozen reuse is historical-only"
        )
    if family_sources is not None:
        required = {*FAMILY_SOURCES, "catalog", "source_contract"}
        if set(family_sources) != required:
            raise ValueError(
                "Family64 accepts exactly the three registered sources and their catalog/contract"
            )
        fitted = stage(
            fit_hopfield_family,
            stage_id="fit_hopfield_family",
            config=family_config or HopfieldFamilyConfig(),
            inputs={"fit_data": fit, "queries": queries, **family_sources},
            outputs=StageOutputs(
                fit_data=artifact("fit.pt"),
                queries=artifact("queries.pt"),
                family=artifact("family64.pt"),
                transform=artifact("transform.pt"),
                fit_record=artifact("fit_record.json"),
            ),
            file_access="declared",
            reuse="verified",
        )
        fit, queries = fitted.outputs["fit_data"], fitted.outputs["queries"]
        prefix = (*prefix, fitted)
    if family is not None:
        if catalog is None:
            raise ValueError("A canonical catalog is required for transferred Family64")
        transferred = stage(
            replace_family64,
            stage_id="replace_family64",
            config=FamilyTransferConfig(scale=family_scale),
            inputs={
                "fit_data": fit,
                "queries": queries,
                "family": family,
                "catalog": catalog,
            },
            outputs=StageOutputs(
                fit_data=artifact("fit.pt"),
                queries=artifact("queries.pt"),
                transfer_record=artifact("transfer.json"),
            ),
            file_access="declared",
            reuse="verified",
        )
        fit, queries = transferred.outputs["fit_data"], transferred.outputs["queries"]
        prefix = (*prefix, transferred)
    keys = stage(
        donor_key_geometry,
        stage_id="donor_key_geometry",
        inputs={"fit_data": fit},
        outputs=StageOutputs(keys=artifact("keys.pt")),
        file_access="declared",
        reuse="verified",
    )
    teacher = stage(
        response_teacher,
        stage_id="response_teacher",
        inputs={"fit_data": fit},
        outputs=StageOutputs(teacher=artifact("teacher.pt")),
        file_access="declared",
        reuse="verified",
    )
    calibration = stage(
        loss_calibration,
        stage_id="loss_calibration",
        config=HopfieldCalibrationConfig(
            hidden_dim=config.hidden_dim,
            latent_dim=config.latent_dim,
            training_temperature=config.training_temperature,
        ),
        inputs={
            "fit_data": fit,
            "keys": keys.outputs["keys"],
            "teacher": teacher.outputs["teacher"],
        },
        outputs=StageOutputs(calibration=artifact("calibration.json")),
        file_access="declared",
        reuse="verified",
    )
    objective, selection = (
        measure(hopfield_objective),
        measure(hopfield_selection_pearson),
    )
    training = stage(
        train_encoder,
        stage_id="train_hopfield",
        config=config,
        inputs={
            "fit_data": fit,
            "queries": queries,
            "validation": validation,
            "keys": keys.outputs["keys"],
            "teacher": teacher.outputs["teacher"],
            "calibration": calibration.outputs["calibration"],
        },
        outputs=TrainOutputs(
            model=artifact("model.pt", "validation"),
            resume_state=output(
                path="resume.pt", loader=load_resume, data_role="validation"
            ),
            predictions=artifact("tune_predictions.npz", "validation"),
            selection=artifact("selection.json", "validation"),
        ),
        metrics=(objective, selection),
        objective=max(selection),
        file_access="declared",
        reuse="never",
    )
    memory = stage(
        donor_memory,
        stage_id="donor_memory",
        inputs={
            "model": training.outputs["model"],
            "fit_data": fit,
            "keys": keys.outputs["keys"],
        },
        outputs=StageOutputs(memory=artifact("memory.pt", "validation")),
        file_access="declared",
        reuse="verified",
    )
    encoded = stage(
        encode_queries,
        stage_id="encode_queries",
        inputs={"model": training.outputs["model"], "queries": queries},
        outputs=StageOutputs(encoded_queries=artifact("queries.pt", "validation")),
        file_access="declared",
        reuse="verified",
    )
    return (
        (*prefix, keys, teacher, calibration, training, memory, encoded),
        training,
        memory,
        encoded,
    )


def declare_hopfield(
    experiment_id,
    source,
    release,
    test,
    truth,
    *,
    preset="expanded",
    config=None,
    family_sources=None,
    family_config=None,
    mil_sources=None,
):
    config = config or HopfieldTrainConfig()
    if mil_sources is not None and family_sources is not None:
        raise ValueError("Choose one Family64 source construction")
    exported = (
        declare_mil_family_export(mil_sources) if mil_sources is not None else None
    )
    stages, training, memory, encoded = declare_hopfield_training(
        source,
        release,
        preset=preset,
        config=config,
        family_sources=family_sources,
        family_config=family_config,
        family=exported.outputs["family"] if exported is not None else None,
        catalog=mil_sources["catalog"] if mil_sources is not None else None,
        family_scale=1.0,
    )
    if exported is not None:
        stages = (exported, *stages)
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
        evaluate_hopfield,
        stage_id="evaluate_hopfield",
        eval_id="hopfield_hold",
        config=HopfieldEvalConfig(),
        inputs={
            "model": training.outputs["model"],
            "memory": memory.outputs["memory"],
            "encoded_queries": encoded.outputs["encoded_queries"],
            "test": test,
            "scoring_truth": truth,
        },
        split_inputs=("scoring_truth",),
        outputs=EvalOutputs(predictions=artifact("predictions.npz", "benchmark")),
        metrics=(metric,),
        objective=max(metric),
        file_access="declared",
        reuse="never",
    )
    study = experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                preset,
                stages=(*stages, evaluation),
                estimator=training.outputs["model"],
            ),
        ),
        replicates=(replicate(seed=config.seed),),
    )
    specification = benchmark(
        benchmark_id=experiment_id,
        eval_id="hopfield_hold",
        test=test,
        splits={"scoring_truth": truth},
        metrics=(metric,),
    )
    return study, specification
