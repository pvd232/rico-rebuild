"""Restore the nine common UniProt keywords in the Hopfield query design.

The frozen input bundle supplies the original membership matrix, gene catalog,
accession assignments, UniProt TSVs and split order. The shared response
dependency supplies only the FIT Family64 regression target. The matched
reconstruction and the intervention call the same ridge solver on the L4.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.mil.serialization import save_tensor_file
from rico.domain.response_geometry import fit_projection
from rico.priors.supervised_family import fit_grouped


def _design(path: Path, ids: list[str]) -> tuple[np.ndarray, list[str]]:
    """Align membership rows and append all omitted keywords in lexical order."""
    with ZipFile(path) as bundle:
        split = json.loads(bundle.read("splits.json"))["partitions"]
        if ids != split["fit"] + split["tune"] + split["hold"]:
            raise ValueError("Prepared query order differs from the frozen split")
        genes = json.loads(bundle.read("gene_catalog.json"))["genes"]
        labels = {
            name.casefold(): gene["hgnc_id"]
            for gene in genes
            for name in (gene["symbol"], *gene["aliases"])
        }
        canonical = [labels[name.casefold()] for name in ids]
        with np.load(io.BytesIO(bundle.read("memberships.npz"))) as source:
            rows = {key: i for i, key in enumerate(source["hgnc_ids"].tolist())}
            if len(set(canonical)) != 2057 or set(canonical) != set(rows):
                raise ValueError("Expected one annotation row per perturbation")
            design = source["matrix"][[rows[key] for key in canonical]]
            columns = set(source["columns"].tolist())
        extra = _missing_keywords(bundle, canonical, columns)
    names = sorted(extra)
    if design.shape != (2057, 6757) or len(names) != 9:
        raise ValueError("Unexpected annotation vocabulary")
    return np.column_stack([design, *(extra[key] for key in names)]), names


def _missing_keywords(
    bundle: ZipFile, canonical: list[str], columns: set[str]
) -> dict[str, np.ndarray]:
    """Take the union over a gene's accessions, counting each keyword once."""
    keywords = {}
    for i in range(33):
        stream = io.StringIO(bundle.read(f"chunk_{i:03}.tsv").decode())
        for row in csv.DictReader(stream, delimiter="\t"):
            keywords[row["Entry"]] = {
                "KW:" + term.strip()
                for term in row["Keywords"].split(";")
                if term.strip()
            }
    requests = json.loads(bundle.read("uniprot_feature_requests.json"))
    by_gene = {
        item["hgnc_id"]: set().union(
            *(keywords.get(key, set()) for key in item["accessions"])
        )
        for item in requests["gene_accessions"]
    }
    terms = [by_gene.get(gene, set()) for gene in canonical]
    return {
        name: np.asarray([name in group for group in terms], dtype=np.float32)
        for name in set().union(*terms) - columns
    }


class FamilyConfig(BuildConfig):
    """Set the absolute ridge penalty and number of supervised FIT coordinates."""

    penalty: int = 100000
    width: int = 64


@build(config=FamilyConfig)
def restore_keywords(context: StageContext[FamilyConfig]) -> None:
    """Reproduce the reference coordinates before replacing the three query blocks."""

    def read(name: str) -> dict:
        return torch.load(context.inputs[name], map_location="cuda", weights_only=True)

    fit, queries = read("fit_data"), read("queries")
    ids = [name for part in ("fit", "tune", "hold") for name in queries["ids_" + part]]
    design, names = _design(context.inputs["annotations"], ids)
    state = read("dependency")
    target = state["family_target"]
    penalty, width = context.config.penalty, context.config.width
    if penalty <= 0 or width not in (64, 128):
        raise ValueError("Expected positive penalty and 64 or 128 FIT coordinates")
    rows = torch.arange(1703, device="cuda")

    def project(columns: int, response: torch.Tensor, ridge: int) -> torch.Tensor:
        """Fit on the first 1,703 rows and apply the same map to all queries."""
        return fit_grouped(
            {"modern_annotations": design[:, :columns].copy()},
            rows,
            response,
            # fit_grouped takes a multiplier of the historical penalty.
            {"modern_annotations": ridge / 100000.0},
        )[0]

    original = torch.cat(
        (fit["family_fit"], queries["family_tune"], queries["family_hold"])
    )
    if not torch.equal(project(6757, target, 100000), original):
        raise ValueError("The baseline Family64 reconstruction differs")
    family = project(6766, target, penalty)
    if width == 128:
        # Extend the same centered FIT SVD. Preserve every old coordinate
        # exactly, including signs, scaling and floating-point rounding.
        extended, frame = fit_projection(state["memory"], 128, center=True, whiten=True)
        # Compare the transform itself. Re-multiplying the same factors
        # with a different cuBLAS workspace can change float32 rounding.
        frozen = state["family_frame"]
        if not torch.equal(frame["mean"], frozen["mean"]) or not torch.equal(
            frame["projection"][:, :64], frozen["projection"]
        ):
            raise ValueError("Family128 changed the original FIT projection")
        torch.testing.assert_close(extended[:, :64], target)
        family = torch.cat(
            (family, project(6766, extended[:, 64:].contiguous(), penalty)), dim=1
        )
    if not torch.isfinite(family).all():
        raise ValueError("Nonfinite query descriptors")
    blocks = family.split((1703, 82, 272))
    fit["family_fit"], queries["family_tune"], queries["family_hold"] = (
        block.clone() for block in blocks
    )
    save_tensor_file(context.outputs["fit_data"], fit)
    save_tensor_file(context.outputs["queries"], queries)
    context.outputs["comparison"].write_text(
        json.dumps(
            dict(
                added=names,
                width=width,
                penalty=penalty,
                baseline_exact=True,
                distinct_before=len(torch.unique(original, dim=0)),
                distinct_after=len(torch.unique(family, dim=0)),
                distinct_hold=len(torch.unique(blocks[2], dim=0)),
            ),
            indent=2,
        )
        + "\n"
    )
