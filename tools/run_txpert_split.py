"""Refit the frozen MIL and Hopfield recipes on the released TxPert training genes."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import torch

from rico.config import ResponseProgramBankConfig
from rico.domain.control import ControlPredictorConfig, build_control_prediction
from rico.domain.control_predictor import build_control_components
from rico.domain.control_programs import write_deterministic_npz
from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.hopfield.asymmetric.training import fit_encoder
from rico.domain.mil.config import ModelConfig
from rico.domain.mil.inputs import (
    load_response_data,
    load_tensor_input,
    proxy_geometry,
    read_manifest,
)
from rico.domain.mil.serialization import (
    file_sha256,
    save_tensor_file,
    save_tune_checkpoint,
    seed_all,
)
from rico.domain.mil.source_inputs import assemble_mil_inputs
from rico.domain.mil.teacher import ResidentCellPool
from rico.domain.mil.training import TrainingRecipe, initialize_teacher, train
from rico.domain.response_geometry import build_response_geometry
from rico.metrics.pearson import pearson_delta_torch
from rico.priors.control import fit_control_family
from rico.priors.genept import fit_genept_identity
from rico.priors.mil_identity import fit_interaction_identity
from rico.priors.process_exposures import build_process_exposures
from rico.priors.regulatory_evidence import build_regulatory_evidence
from rico.stages.hopfield.config import (
    HopfieldCalibrationConfig,
    HopfieldEvalConfig,
    HopfieldTrainConfig,
)
from rico.stages.hopfield.family import FamilySelectionConfig, select_family
from rico.stages.hopfield.inference import (
    donor_memory,
    encode_queries,
    evaluate_hopfield,
)
from rico.stages.hopfield.inputs import assemble_inputs
from rico.stages.hopfield.preparation import (
    donor_key_geometry,
    loss_calibration,
    response_teacher,
)
from rico.stages.hopfield.sources import response_dictionary, source_dataset
from rico.stages.hopfield.training import calibration_weights
from rico.stages.mil.config import MILTrainConfig, ResponseEvalConfig
from rico.stages.mil.evaluation import evaluate_response
from rico.stages.priors.family import fit_annotation_coordinates


def write_json(path: Path, value: object) -> None:
    """Save a completed result before beginning the next numerical operation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def invoke(
    function: Callable[[Any], None],
    inputs: Mapping[str, Path],
    outputs: Mapping[str, Path],
    config: object = None,
) -> None:
    """Call the existing numerical stage directly and reuse its completed outputs."""
    if outputs and all(path.is_file() for path in outputs.values()):
        return
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    function(
        SimpleNamespace(
            inputs=inputs, input_file=inputs.__getitem__, outputs=outputs, config=config
        )
    )


def query_partition(
    released: PerturbationSplitOrder, current: PerturbationSplitOrder
) -> tuple[PerturbationSplitOrder, tuple[str, ...]]:
    """Keep omitted genes as unscored queries so the biological graph stays intact."""
    if released.tune != current.tune or released.hold != current.hold:
        raise ValueError("This experiment requires the existing exact TUNE/HOLD genes")
    if not set(released.fit) <= set(current.fit):
        raise ValueError("Released training genes are absent from cached FIT data")
    omitted = tuple(name for name in current.fit if name not in set(released.fit))
    return released.model_copy(update={"hold": released.hold + omitted}), omitted


def restrict_populations(
    source: Path, destination: Path, partitions: PerturbationSplitOrder
) -> None:
    """Select training and validation means and exclude omitted cell responses from FIT."""
    with np.load(source, allow_pickle=False) as archive:
        values = {key: archive[key].copy() for key in archive.files}
    names = values["perturbation_labels"].astype(str).tolist()
    lookup = {name: row for row, name in enumerate(names)}
    rows = [lookup[name] for name in partitions.fit + partitions.tune]
    for key in (
        "perturbation_labels",
        "split_labels",
        "residuals",
        "global_control_truth",
    ):
        if key in values:
            values[key] = values[key][rows]
    values["split_labels"] = np.asarray(
        ["fit"] * len(partitions.fit) + ["tune"] * len(partitions.tune)
    )
    cells = values["residual_cell_perturbation_labels"].astype(str)
    values["residual_cell_split_labels"] = np.where(
        np.isin(cells, partitions.fit), "fit", "context"
    )
    np.savez(destination, **values)


def restrict_control(source: Path, destination: Path, fit: tuple[str, ...]) -> None:
    """Keep cached projections while removing omitted cells from control-predictor fitting."""
    with np.load(source, allow_pickle=False) as archive:
        values = {key: archive[key].copy() for key in archive.files}
    split = values["split_labels"].astype(str)
    labels = values["perturbation_labels"].astype(str)
    split[(split == "fit") & ~np.isin(labels, fit)] = "context"
    values["split_labels"] = split
    np.savez(destination, **values)


def shared_inputs(
    source: dict[str, Any], output: Path, released: PerturbationSplitOrder
) -> dict[str, Path]:
    """Refit each FIT-dependent representation once for both prediction models."""
    current = PerturbationSplitOrder.model_validate_json(
        Path(source["partitions"]).read_bytes()
    )
    queries, omitted = query_partition(released, current)
    partition_path = output / "query_partition.json"
    write_json(partition_path, queries.model_dump(mode="json"))
    write_json(output / "split.json", released.model_dump(mode="json"))
    write_json(output / "context_only.json", list(omitted))
    population = output / "populations.npz"
    if not population.exists():
        restrict_populations(Path(source["population_responses"]), population, released)
    control_state = output / "control_state.npz"
    if not control_state.exists():
        restrict_control(Path(source["control_state"]), control_state, released.fit)
    geometry_path, pool_path = output / "geometry.pt", output / "cell_pool.pt"
    if not (geometry_path.exists() and pool_path.exists()):
        geometry = build_response_geometry(
            population, Path(source["cell_residuals"]), released, device="cuda"
        )
        save_tensor_file(
            geometry_path,
            {
                "state": geometry.state,
                "gene_ids": geometry.gene_ids,
                "perturbations": geometry.perturbations,
            },
        )
        save_tensor_file(
            pool_path,
            {
                "values": geometry.cell_values,
                "offsets": geometry.cell_offsets,
                "farthest": geometry.farthest,
            },
        )
        del geometry
        gc.collect()
        torch.cuda.empty_cache()
    catalog = Path(source["catalog"])
    family_path = output / "family.pt"
    if not family_path.exists():
        family = fit_annotation_coordinates(
            memberships=Path(source["memberships"]),
            annotation_metadata=Path(source["annotation_metadata"]),
            catalog_path=catalog,
            geometry=geometry_path,
            partitions=queries,
            device="cuda",
        )
        save_tensor_file(family_path, family)
    priors = {key: Path(value) for key, value in source["control_priors"].items()}
    control_family = output / "control_family.npz"
    if not control_family.exists():
        arrays, receipt = fit_control_family(
            catalog_path=catalog,
            main_family=family_path,
            geometry=geometry_path,
            partitions=queries,
            priors=priors,
            device="cuda",
        )
        write_deterministic_npz(control_family, **arrays)
        write_json(output / "control_family.json", receipt)
    distribution_path = output / "control_distribution.npz"
    if not distribution_path.exists():
        distribution = build_control_prediction(
            control_state=control_state,
            perturbation_splits=partition_path,
            family=control_family,
            config=ControlPredictorConfig(device="cuda", refit_scope="fit_only"),
        )
        write_deterministic_npz(distribution_path, **distribution.arrays)
        write_json(
            output / "control_distribution.json",
            distribution.metadata.model_dump(mode="json"),
        )
    control = build_control_components(
        family=control_family,
        distribution=distribution_path,
        populations=population,
        partitions=queries,
        device="cuda",
    )
    for name in ("shift", "hopfield_shift"):
        shifts = cast(dict[str, torch.Tensor], control[name])
        control[name] = {
            split: torch.zeros_like(value) for split, value in shifts.items()
        }
    control["correction_method"] = "zero"
    control_path = output / "control.pt"
    save_tensor_file(control_path, control)
    dictionary = output / "dictionary.pt"
    invoke(
        response_dictionary,
        {"partitions": partition_path, "population_responses": population},
        {"dictionary": dictionary},
        ResponseProgramBankConfig(refit_scope="fit_only"),
    )
    return {
        "partitions": partition_path,
        "population_responses": population,
        "response_geometry": geometry_path,
        "cell_pool": pool_path,
        "catalog": catalog,
        "family": family_path,
        "control_components": control_path,
        "dictionary": dictionary,
    }


def hopfield_inputs(
    shared: dict[str, Path],
    output: Path,
    config: HopfieldTrainConfig = HopfieldTrainConfig(),
) -> dict[str, Path]:
    """Assemble response-only donors and Family64 queries using the existing stages."""
    files = {
        name: output / f"{name}.pt"
        for name in ("responses", "queries", "validation", "family", "catalog")
    }
    files["split"] = output / "split.json"
    invoke(source_dataset, shared, files)
    selected = output / "selected_family.pt"
    invoke(select_family, files, {"family": selected}, FamilySelectionConfig())
    files["family"] = selected
    prepared = {"fit_data": output / "fit_data.pt", "queries": output / "queries.pt"}
    invoke(assemble_inputs, files, prepared)
    files.update(prepared)
    return prepare_hopfield_training(files, output, config)


def prepare_hopfield_training(
    files: dict[str, Path], output: Path, config: HopfieldTrainConfig
) -> dict[str, Path]:
    """Fit response keys, the teacher distribution and loss calibration on FIT."""
    for function, key, name, settings in (
        (donor_key_geometry, "keys", "keys.pt", config.keys),
        (response_teacher, "teacher", "teacher.pt", config.teacher),
        (
            loss_calibration,
            "calibration",
            "calibration.json",
            HopfieldCalibrationConfig.from_training(config),
        ),
    ):
        destination = output / name
        invoke(function, files, {key: destination}, settings)
        files[key] = destination
    return files


def train_hopfield(
    files: dict[str, Path], output: Path, config: HopfieldTrainConfig
) -> dict[str, object]:
    """Select on TUNE and score the selected model once on the released HOLD genes."""
    model = output / "model.pt"
    tune_path = output / "tune_predictions.npz"
    selection_path = output / "selection.json"
    if model.exists() and tune_path.exists() and selection_path.exists():
        checkpoint = torch.load(model, map_location="cpu", weights_only=True)
    else:
        data = torch.load(files["fit_data"], map_location="cuda", weights_only=True)
        queries = torch.load(files["queries"], map_location="cuda", weights_only=True)
        validation = torch.load(
            files["validation"], map_location="cuda", weights_only=True
        )
        key = torch.load(files["keys"], map_location="cuda", weights_only=True)["key"]
        reference = torch.load(
            files["teacher"], map_location="cuda", weights_only=True
        )["reference"]
        from_calibration = json.loads(files["calibration"].read_text())
        weights = calibration_weights(from_calibration, config)
        for name, digest in from_calibration["input_sha256"].items():
            if file_sha256(files[name]) != digest:
                raise ValueError(f"Hopfield calibration belongs to different {name}")
        checkpoint, _, prediction, history = fit_encoder(
            data, key, reference, weights, queries, validation["truth"], config
        )
        save_tensor_file(model, checkpoint)
        write_json(
            output / "selection.json",
            {"policy": checkpoint["policy"], "history": history},
        )
        np.savez(
            output / "tune_predictions.npz",
            prediction=prediction.numpy(),
            target=validation["truth"].cpu().numpy(),
        )
    files = {**files, "model": model}
    for function, name in (
        (donor_memory, "memory"),
        (encode_queries, "encoded_queries"),
    ):
        destination = output / f"{name}.pt"
        invoke(function, files, {name: destination})
        files[name] = destination
    hold = output / "hold_predictions.npz"
    invoke(evaluate_hopfield, files, {"predictions": hold}, HopfieldEvalConfig())
    with np.load(hold) as scored:
        hold_score = pearson_delta_torch(scored["prediction"], scored["target"])
    with np.load(tune_path) as scored:
        tune_score = pearson_delta_torch(scored["prediction"], scored["target"])
    return {
        "model": "hopfield",
        "seed": config.seed,
        "TUNE": tune_score,
        "HOLD": hold_score,
        "policy": checkpoint["policy"],
    }


def link_mil_priors(
    baseline: Path, directory: Path, *, include_interactions: bool = True
) -> None:
    """Reuse fitted MIL features, leaving STRING trials to fit their own interaction graph."""
    source = baseline / "artifacts/mil"
    names = ["genept.pt", "process.npz", "regulatory.npz"]
    if include_interactions:
        names.append("interaction_features.pt")
    for name in names:
        prior = source / name
        if name == "interaction_features.pt" and not prior.exists():
            prior = source / "ppi112.pt"
        destination = directory / name
        if not destination.exists():
            os.link(prior, destination)


def mil_inputs(
    source: dict[str, Any], shared: dict[str, Path], output: Path
) -> dict[str, Path]:
    """Refit MIL-only prior transforms while preserving the complete biological graph."""
    partitions = PerturbationSplitOrder.model_validate_json(
        shared["partitions"].read_bytes()
    )
    inputs = shared.copy()
    for name, function, original in (
        ("genept", fit_genept_identity, "genept_archive"),
        ("interaction_features", fit_interaction_identity, "ppi_union"),
    ):
        destination = output / f"{name}.pt"
        if not destination.exists():
            save_tensor_file(
                destination,
                function(
                    Path(source[original]), shared["catalog"], partitions, device="cuda"
                ),
            )
        inputs[name] = destination
    process_sources = {
        name: Path(value) for name, value in source["process_sources"].items()
    }
    process_sources.update(catalog=shared["catalog"], partitions=shared["partitions"])
    inputs["process"] = output / "process.npz"
    if not inputs["process"].exists():
        arrays, metadata = build_process_exposures(process_sources, partitions)
        write_deterministic_npz(inputs["process"], **arrays)
        write_json(output / "process.json", metadata)
    regulatory_sources = {
        name: Path(value) for name, value in source["regulatory_sources"].items()
    }
    regulatory_sources.update(
        catalog=shared["catalog"], partitions=shared["partitions"]
    )
    inputs["regulatory"] = output / "regulatory.npz"
    if not inputs["regulatory"].exists():
        build_regulatory_evidence(
            regulatory_sources, inputs["regulatory"], output / "regulatory.json"
        )
    for name in ("signed_edges", "unsigned_edges", "depmap"):
        inputs[name] = Path(source[name])
    files = {
        name: output / f"{name}.pt"
        for name in ("response_data", "dependency", "cell_pool")
    }
    files.update(
        catalog=output / "catalog.json",
        manifest=output / "manifest.json",
        tune_truth=output / "tune_truth.npz",
    )
    if not all(path.is_file() for path in files.values()):
        assemble_mil_inputs(inputs, files, device="cuda")
    return files


def _report_mil_epoch(row: Mapping[str, object]) -> None:
    """Print the predictor loss and TUNE score for the completed epoch."""
    print("MIL", json.dumps(dict(row)), flush=True)


def train_mil(
    files: dict[str, Path], output: Path, config: MILTrainConfig
) -> dict[str, object]:
    """Train the unchanged alternating teacher/student recipe and save its selected outputs."""
    model_path = output / "model.pt"
    if not (output / "training.json").exists():
        manifest = read_manifest(files["manifest"])
        data = load_response_data(files["response_data"], manifest)
        state = load_tensor_input("dependency", files["dependency"], manifest)
        cells = load_tensor_input("cell_pool", files["cell_pool"], manifest)
        pool = ResidentCellPool.from_payload(cells)
        with np.load(files["tune_truth"]) as truth:
            data.tune_truth = torch.as_tensor(truth["historical"], device="cuda")
        data.prepared_proxy_geometry = proxy_geometry(
            data.episodes, data.split_rows, state
        )
        architecture = ModelConfig(
            **{
                name: getattr(config, name)
                for name in (
                    "initialization",
                    "program_fields",
                    "process_fallback",
                    "ag_context",
                    "loading_conditioner",
                    "program_enabled",
                    "heterograph_enabled",
                    "identity_encoder",
                    "corum_annotation",
                    "graph_annotation",
                )
            }
        )
        recipe = TrainingRecipe(
            **{
                name: getattr(config, name)
                for name in (
                    "seed",
                    "predictor_passes",
                    "teacher_initial_epochs",
                    "program_rank",
                    "propagation_depth",
                    "minimum_passes",
                    "plateau_patience",
                    "negative_margin",
                    "reference_curve",
                )
            },
            architecture=architecture,
        )
        seed_all(config.seed)
        teacher = initialize_teacher(data, state, pool, recipe)
        save_tensor_file(output / "teacher.pt", teacher)
        save_selected = partial(
            save_tune_checkpoint,
            model_path=model_path,
            predictions_path=output / "tune_predictions.npz",
            manifest_sha256=file_sha256(files["manifest"]),
        )
        report, snapshot = train(
            data,
            state,
            pool,
            recipe,
            accept=save_selected,
            progress=_report_mil_epoch,
            teacher_checkpoint=teacher,
        )
        save_tensor_file(output / "training_snapshot.pt", snapshot)
        write_json(output / "training.json", report)
    hold_path = output / "hold_predictions.npz"
    invoke(
        evaluate_response,
        {**files, "model": model_path},
        {"predictions": hold_path},
        ResponseEvalConfig(),
    )
    with np.load(hold_path) as scored:
        hold_score = pearson_delta_torch(scored["prediction"], scored["target"])
    with np.load(output / "tune_predictions.npz") as scored:
        tune_score = pearson_delta_torch(scored["prediction"], scored["target"])
    return {"model": "mil", "seed": config.seed, "TUNE": tune_score, "HOLD": hold_score}


def main() -> None:
    """Reuse local source bytes and keep the published model pointers untouched."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("all", "mil", "hopfield"), default="all")
    args = parser.parse_args()
    source = json.loads(args.sources.read_text())
    released = PerturbationSplitOrder.model_validate_json(args.split.read_bytes())
    if tuple(len(getattr(released, name)) for name in ("fit", "tune", "hold")) != (
        733,
        82,
        272,
    ):
        raise ValueError("Released TxPert split must contain 733/82/272 genes")
    args.output.mkdir(parents=True, exist_ok=True)
    shared_path = args.output / "shared_inputs.json"
    if shared_path.exists():
        shared = {
            name: Path(value)
            for name, value in json.loads(shared_path.read_text()).items()
        }
    else:
        tick = time.monotonic()
        shared_directory = args.output / "artifacts/shared"
        shared_directory.mkdir(parents=True, exist_ok=True)
        shared = shared_inputs(source, shared_directory, released)
        write_json(shared_path, {name: str(value) for name, value in shared.items()})
        print("SHARED_DONE", time.monotonic() - tick, flush=True)
    results_path = args.output / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    test, truth = Path(source["benchmark_split"]), Path(source["benchmark_truth"])
    if args.model in ("all", "hopfield"):
        directory = args.output / "artifacts/hopfield"
        directory.mkdir(parents=True, exist_ok=True)
        files = hopfield_inputs(
            shared,
            directory,
            HopfieldTrainConfig.model_validate(source["hopfield_config"]),
        )
        files.update(test=test, scoring_truth=truth)
        for seed in (123457, 123458, 123459):
            if any(
                row["model"] == "hopfield" and row["seed"] == seed for row in results
            ):
                continue
            destination = directory / str(seed)
            destination.mkdir(exist_ok=True)
            config = HopfieldTrainConfig.model_validate(
                {**source["hopfield_config"], "seed": seed}
            )
            tick = time.monotonic()
            result = train_hopfield(files, destination, config)
            result["seconds"] = time.monotonic() - tick
            results.append(result)
            write_json(results_path, results)
            print("RESULT", json.dumps(result), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    if args.model in ("all", "mil") and not any(
        row["model"] == "mil" for row in results
    ):
        directory = args.output / "artifacts/mil"
        directory.mkdir(parents=True, exist_ok=True)
        files = mil_inputs(source, shared, directory)
        files.update(test=test, scoring_truth=truth)
        config = MILTrainConfig.model_validate(source["mil_config"])
        tick = time.monotonic()
        result = train_mil(files, directory, config)
        result["seconds"] = time.monotonic() - tick
        results.append(result)
        write_json(results_path, results)
        print("RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
