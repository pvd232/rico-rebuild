"""Build Hopfield Family64 from its three declared external prior sources."""

import json
import numpy as np
import torch
from rico.stages.hopfield.config import HopfieldFamilyConfig
from viper.stages import StageContext, embed
from rico.identifiers import load_gene_catalog
from rico.priors.hopfield_family import fit_response_family
from rico.domain.shared_program.serialization import (
    file_sha256,
    tensor_sha256,
    save_tensor_file,
)

FAMILY_SOURCES = ("gene_family", "ppi_spectral", "corum")


@embed(config=HopfieldFamilyConfig)
def fit_hopfield_family(context: StageContext[HopfieldFamilyConfig]) -> None:
    data = torch.load(context.inputs["fit_data"], map_location="cpu", weights_only=True)
    queries = torch.load(
        context.inputs["queries"], map_location="cpu", weights_only=True
    )
    contract = json.loads(context.inputs["source_contract"].read_text())
    if set(contract["sources"]) != set(FAMILY_SOURCES):
        raise ValueError(
            "Hopfield Family64 requires exactly gene_family, ppi_spectral, and corum"
        )
    if file_sha256(context.inputs["catalog"]) != contract["catalog_file_sha256"]:
        raise ValueError("Canonical catalog file changed")
    catalog = load_gene_catalog(context.inputs["catalog"])
    labels = {
        label.casefold(): g.hgnc_id
        for g in catalog.genes
        for label in (g.symbol, *g.aliases)
    }
    canonical = {
        s: [labels[name.casefold()] for name in queries["ids_" + s]]
        for s in ("fit", "tune", "hold")
    }
    ids = sum(canonical.values(), [])
    if len(ids) != len(set(ids)):
        raise ValueError("Overlapping or repeated query identities")
    blocks = {}
    hashes = {}
    for name in FAMILY_SOURCES:
        path = context.inputs[name]
        hashes[name] = file_sha256(path)
        if hashes[name] != contract["sources"][name]["file_sha256"]:
            raise ValueError("Prior source changed: " + name)
        with np.load(path, allow_pickle=False) as z:
            row_ids = z["hgnc_ids"].astype(str).tolist()
            if len(row_ids) != len(set(row_ids)) or z["E"].shape[0] != len(row_ids):
                raise ValueError("Invalid prior identity axis")
            lookup = {h: i for i, h in enumerate(row_ids)}
            blocks[name] = np.asarray(z["E"], np.float32)[[lookup[h] for h in ids]]
            if blocks[name].shape[1] != contract["sources"][name]["width"]:
                raise ValueError("Prior width changed")
    counts = tuple(len(canonical[s]) for s in ("fit", "tune", "hold"))
    family, transform = fit_response_family(
        blocks,
        data["coefficient_fit"].numpy(),
        counts,
        {"gene_family": 1.0, "ppi_spectral": 0.125, "corum": 1.0},
        ridge_scale=context.config.ridge_scale,
        output_scale=context.config.output_multiplier,
    )
    nf, nt, _ = counts
    data["family_fit"] = torch.from_numpy(family[:nf])
    queries["family_tune"] = torch.from_numpy(family[nf : nf + nt])
    queries["family_hold"] = torch.from_numpy(family[nf + nt :])
    save_tensor_file(context.outputs["fit_data"], data)
    save_tensor_file(context.outputs["queries"], queries)
    save_tensor_file(context.outputs["transform"], transform)
    save_tensor_file(
        context.outputs["family"],
        dict(
            family=torch.from_numpy(family),
            hgnc_ids=ids,
            fit_hgnc_ids=canonical["fit"],
            catalog_file_sha256=contract["catalog_file_sha256"],
            source_file_sha256=hashes,
        ),
    )
    context.outputs["fit_record"].write_text(
        json.dumps(
            dict(
                source_names=list(FAMILY_SOURCES),
                source_widths=transform["source_widths"],
                design_shape=[sum(counts), sum(v.shape[1] for v in blocks.values())],
                family_shape=list(family.shape),
                supervised_fit_rows=nf,
                fit_only=True,
                output_multiplier=context.config.output_multiplier,
                ridge_scale=context.config.ridge_scale,
                source_file_sha256=hashes,
                family_tensor_sha256=tensor_sha256(torch.from_numpy(family)),
                control_shifts="preserved",
                refitted=["source_scaling", "ridge_coefficients", "output_scaling"],
            ),
            indent=2,
        )
        + "\n"
    )
