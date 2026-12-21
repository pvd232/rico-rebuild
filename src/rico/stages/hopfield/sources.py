"""Build Hopfield inputs from the shared original-cell response measurements."""

from __future__ import annotations

import json
import shutil

import numpy as np
import torch
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.config import ResponseProgramBankConfig
from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.hopfield.dataset import fit_hopfield_dictionary
from rico.domain.mil.serialization import (
    file_sha256,
    load_tensor_file,
    save_tensor_file,
)
from rico.files import open_binary


@build(config=ResponseProgramBankConfig)
def response_dictionary(context: StageContext[ResponseProgramBankConfig]) -> None:
    """Fit the signed response dictionary on FIT perturbation means."""
    partitions = PerturbationSplitOrder.model_validate_json(
        context.input_file("partitions").read_bytes()
    )
    fitted = fit_hopfield_dictionary(
        context.input_file("population_responses"),
        partitions,
        context.config,
        device="cuda",
    )
    save_tensor_file(
        context.outputs["dictionary"],
        fitted,
    )


@build(config=BuildConfig)
def source_dataset(context: StageContext[BuildConfig]) -> None:
    """Separate observed FIT values, query priors and TUNE selection truth."""
    partitions = PerturbationSplitOrder.model_validate_json(
        context.input_file("partitions").read_bytes()
    )
    dictionary = load_tensor_file(context.input_file("dictionary"), device="cpu")
    control = (
        load_tensor_file(context.input_file("control_components"), device="cpu")
        if "control_components" in context.inputs
        else None
    )
    if dictionary["perturbations"] != list(partitions.fit) or dictionary[
        "population_sha256"
    ] != file_sha256(context.input_file("population_responses")):
        raise ValueError("Hopfield dictionary belongs to another response population")
    if control is not None and control["perturbations"] != {
        split: list(getattr(partitions, split)) for split in ("fit", "tune", "hold")
    }:
        raise ValueError("Hopfield control perturbation identities differ")
    with (
        open_binary(context.input_file("population_responses")) as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
        if archive["perturbation_labels"].astype(str).tolist() != list(
            partitions.fit + partitions.tune
        ):
            raise ValueError("Hopfield population rows differ from FIT and TUNE order")
        if archive["response_gene_ids"].astype(str).tolist() != dictionary["gene_ids"]:
            raise ValueError("Hopfield dictionary gene identities differ")
        values = torch.from_numpy(archive["residuals"][: len(partitions.fit)].copy())
        truth = torch.from_numpy(archive["global_control_truth"].copy())
    genes = len(dictionary["gene_ids"])
    if truth.shape != (len(partitions.fit + partitions.tune), genes):
        raise ValueError("Hopfield scoring truth dimensions differ")
    # A zero correction requires only the split sizes and expression width.
    # MIL still consumes the control predictor even with zero correction.
    shifts = (
        control["hopfield_shift"]
        if control is not None
        else {
            split: values.new_zeros((len(getattr(partitions, split)), genes))
            for split in ("fit", "tune", "hold")
        }
    )
    for split in ("fit", "tune", "hold"):
        shift = shifts[split]
        if (
            shift.shape != (len(getattr(partitions, split)), genes)
            or not torch.isfinite(shift).all()
        ):
            raise ValueError("Hopfield shift dimensions or values differ")
    save_tensor_file(
        context.outputs["responses"],
        {
            "coefficient_fit": dictionary["coefficient_fit"],
            "decoder": dictionary["decoder"],
            "matched_fit": values,
            "values": values.clone(),
            "truth_fit": truth[: len(partitions.fit)],
            "shift_fit": shifts["fit"],
        },
    )
    save_tensor_file(
        context.outputs["queries"],
        {
            "ids_fit": list(partitions.fit),
            "ids_tune": list(partitions.tune),
            "ids_hold": list(partitions.hold),
            "gene_ids": dictionary["gene_ids"],
            "shift_tune": shifts["tune"],
            "shift_hold": shifts["hold"],
        },
    )
    save_tensor_file(
        context.outputs["validation"],
        {
            "ids": list(partitions.tune),
            "truth": truth[len(partitions.fit) :],
        },
    )
    context.outputs["split"].write_text(
        json.dumps(
            {
                "partitions": {
                    name: list(getattr(partitions, name))
                    for name in ("fit", "tune", "hold")
                },
                "supervised_partition": "fit",
            },
            indent=2,
        )
        + "\n"
    )
    for name in ("family", "catalog"):
        with (
            open_binary(context.input_file(name)) as source,
            context.outputs[name].open("wb") as output,
        ):
            shutil.copyfileobj(source, output)
