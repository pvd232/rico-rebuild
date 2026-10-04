"""Portable MIL Family64 export and explicit Hopfield identity replacement."""

import json
import torch
from pydantic import Field
from viper.config import BuildConfig
from viper.stages import StageContext, build
from rico.identifiers import load_gene_catalog
from rico.hashing import sha256_bytes
from rico.serialization import canonical_model_json_bytes
from rico.priors.family64_transfer import align_family64
from rico.domain.shared_program.inputs import read_manifest, load_tensor_input
from rico.domain.shared_program.serialization import (
    file_sha256,
    tensor_sha256,
    save_tensor_file,
)


class FamilyTransferConfig(BuildConfig):
    scale: float = Field(default=1.0, gt=0, allow_inf_nan=False)


@build(config=BuildConfig)
def export_mil_family64(context: StageContext[BuildConfig]) -> None:
    manifest = read_manifest(context.inputs["manifest"])
    state = load_tensor_input(
        "dependency", context.inputs["dependency"], manifest, device="cpu"
    )
    annotation = torch.load(
        context.inputs["annotations"], map_location="cpu", weights_only=True
    )
    receipt = state["modern_family_receipt"]
    if (
        receipt["corum_in_main_design"]
        or receipt["hash_features"]
        or receipt["per_gene_truncation"]
        or not receipt["main"]["fit_only"]
        or receipt["features"] != 6757
        or receipt["HOLD_targets_read"]
    ):
        raise ValueError("Expected the current FIT-only modern MIL Family64")
    catalog = load_gene_catalog(context.inputs["catalog"])
    legacy_canonical_digest = sha256_bytes(canonical_model_json_bytes(catalog))
    if receipt["catalog_sha256"] != legacy_canonical_digest:
        raise ValueError("MIL canonical catalog differs")
    if annotation["catalog_sha256"] != file_sha256(context.inputs["catalog"]):
        raise ValueError("Annotation catalog bytes differ")
    if len(annotation["columns"]) != 6757:
        raise ValueError("Annotation vocabulary differs")
    family = state["family"]
    if not all(
        torch.equal(family, state[k]) for k in ("student_family", "proxy_family")
    ):
        raise ValueError("MIL Family64 consumers differ")
    ids = annotation["hgnc_ids"]
    rows = annotation["fit_rows"].tolist()
    if len(rows) != len(set(rows)) or any(i < 0 or i >= len(ids) for i in rows):
        raise ValueError("Invalid family fitting rows")
    save_tensor_file(
        context.outputs["family"],
        dict(
            family=family,
            hgnc_ids=ids,
            fit_hgnc_ids=[ids[i] for i in rows],
            catalog_file_sha256=annotation["catalog_sha256"],
            legacy_catalog_canonical_sha256=legacy_canonical_digest,
            family_tensor_sha256=tensor_sha256(family),
            legacy_source_receipt=receipt,
            dependency_file_sha256=file_sha256(context.inputs["dependency"]),
            annotations_file_sha256=file_sha256(context.inputs["annotations"]),
        ),
    )


@build(config=FamilyTransferConfig)
def replace_family64(context: StageContext[FamilyTransferConfig]) -> None:
    data = torch.load(context.inputs["fit_data"], map_location="cpu", weights_only=True)
    queries = torch.load(
        context.inputs["queries"], map_location="cpu", weights_only=True
    )
    family = torch.load(context.inputs["family"], map_location="cpu", weights_only=True)
    if file_sha256(context.inputs["catalog"]) != family["catalog_file_sha256"]:
        raise ValueError("Family64 catalog changed")
    catalog = load_gene_catalog(context.inputs["catalog"])
    values, canonical = align_family64(
        family,
        {s: queries["ids_" + s] for s in ("fit", "tune", "hold")},
        catalog,
        scale=context.config.scale,
    )
    data["family_fit"] = values["fit"]
    for split in ("tune", "hold"):
        queries["family_" + split] = values[split]
    save_tensor_file(context.outputs["fit_data"], data)
    save_tensor_file(context.outputs["queries"], queries)
    context.outputs["transfer_record"].write_text(
        json.dumps(
            dict(
                scale=context.config.scale,
                source_family_tensor_sha256=family["family_tensor_sha256"],
                family_artifact_file_sha256=file_sha256(context.inputs["family"]),
                catalog_file_sha256=file_sha256(context.inputs["catalog"]),
                source_dependency_file_sha256=family["dependency_file_sha256"],
                fit_membership_exact=True,
                canonical_ids=canonical,
                shapes={s: list(v.shape) for s, v in values.items()},
                family_tensor_sha256={s: tensor_sha256(v) for s, v in values.items()},
                retained_components=[
                    "donor keys",
                    "response teacher",
                    "control shifts",
                    "donor values",
                ],
            ),
            indent=2,
        )
        + "\n"
    )
