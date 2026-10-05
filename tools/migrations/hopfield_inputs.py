"""Convert authenticated historical bundles into current model input artifacts.

Run once with python -m tools.migrations.hopfield_inputs. The model plan consumes
the resulting files through declared Viper inputs; it never imports this tool.
"""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from rico.domain.mil.inputs import load_tensor_input, read_manifest
from rico.domain.mil.serialization import (
    file_sha256,
    save_tensor_file,
    tensor_sha256,
)
from rico.hashing import sha256_bytes
from rico.identifiers import load_gene_catalog
from rico.serialization import canonical_model_json_bytes


def export_mil_family64(context: SimpleNamespace) -> None:
    manifest = read_manifest(context.inputs["manifest"])
    state = load_tensor_input(
        "dependency", context.inputs["dependency"], manifest, device="cpu"
    )
    annotation = torch.load(
        context.inputs["annotations"], map_location="cpu", weights_only=True
    )
    receipt = json.loads(context.inputs["manifest"].read_text())["modern_family"]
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
    # Historical receipt compatibility is confined to this import boundary.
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
            family_tensor_sha256=tensor_sha256(family),
            dependency_file_sha256=file_sha256(context.inputs["dependency"]),
            annotations_file_sha256=file_sha256(context.inputs["annotations"]),
        ),
    )


def import_frozen_inputs(context: SimpleNamespace) -> None:
    """Authenticate the adopted dataset and separate FIT responses from validation truth."""
    release = json.loads(context.inputs["release"].read_text())
    expected = release["presets"][context.config.preset]["data"]["sha256"]
    if file_sha256(context.inputs["source"]) != expected:
        raise ValueError("Dataset differs from the selected Hopfield preset")
    data = torch.load(context.inputs["source"], map_location="cpu", weights_only=True)
    if any(k in data for k in ("truth_hold", "matched_hold", "coefficient_hold")):
        raise ValueError("HOLD responses entered Hopfield training data")
    fit_names = (
        "family_fit",
        "coefficient_fit",
        "decoder",
        "matched_fit",
        "truth_fit",
        "values",
        "shift_fit",
        "policies",
    )
    fit = {k: data[k] for k in fit_names}
    query_names = (
        "family_tune",
        "family_hold",
        "shift_tune",
        "shift_hold",
        "ids_fit",
        "ids_tune",
        "ids_hold",
        "gene_ids",
    )
    queries = {k: data[k] for k in query_names}
    for split, count in zip(
        ("fit", "tune", "hold"), release["counts"][context.config.preset], strict=True
    ):
        if (
            len(data["ids_" + split]) != count
            or len(set(data["ids_" + split])) != count
        ):
            raise ValueError("Preset perturbation membership differs")
    if any(
        set(data["ids_" + a]) & set(data["ids_" + b])
        for a, b in (("fit", "tune"), ("fit", "hold"), ("tune", "hold"))
    ):
        raise ValueError("Overlapping perturbation splits")
    save_tensor_file(context.outputs["fit_data"], fit)
    save_tensor_file(context.outputs["queries"], queries)
    save_tensor_file(
        context.outputs["validation"],
        dict(truth=data["truth_tune"], ids=data["ids_tune"]),
    )


def prepare(root: Path, destination: Path) -> dict[str, dict[str, str]]:
    root, destination = Path(root).resolve(), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    sources = {
        "source": root / "inputs/hopfield/expanded/data.pt",
        "release": root
        / "configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json",
        "catalog": root / "inputs/modern_annotation_sources/gene_catalog.json",
        "manifest": root / "inputs/mil_current/manifest.json",
        "dependency": root / "inputs/mil_current/dependency.pt",
        "annotations": root
        / "archive/reports/viper_components/mil_gate/annotations.pt",
    }
    outputs = {
        k: destination / f
        for k, f in {
            "fit_data": "responses.pt",
            "queries": "queries.pt",
            "validation": "validation.pt",
            "family": "family64.pt",
        }.items()
    }
    context = SimpleNamespace(
        inputs=sources, outputs=outputs, config=SimpleNamespace(preset="expanded")
    )
    import_frozen_inputs(context)
    export_mil_family64(context)
    responses = torch.load(outputs["fit_data"], weights_only=True)
    queries = torch.load(outputs["queries"], weights_only=True)
    splits = {
        "partitions": {s: queries["ids_" + s] for s in ("fit", "tune", "hold")},
        "supervised_partition": "fit",
    }
    # Discard obsolete query-family fields at the import boundary.
    responses.pop("family_fit")
    for s in ("tune", "hold"):
        queries.pop("family_" + s)
    save_tensor_file(outputs["fit_data"], responses)
    save_tensor_file(outputs["queries"], queries)
    (destination / "splits.json").write_text(json.dumps(splits, indent=2) + "\n")
    (destination / "gene_catalog.json").write_bytes(sources["catalog"].read_bytes())
    truth = root / "inputs/hopfield/expanded/hold_truth.npz"
    os.link(truth, destination / "hold_truth.npz")
    record = {
        "source_file_sha256": {k: file_sha256(v) for k, v in sources.items()},
        "output_file_sha256": {
            p.name: file_sha256(p) for p in destination.iterdir() if p.is_file()
        },
    }
    (destination / "migration.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--destination", type=Path, default=Path("inputs/hopfield/modern_family64")
    )
    args = parser.parse_args()
    prepare(args.root, args.destination)
    print(f"Prepared model inputs: {args.destination}")


if __name__ == "__main__":
    main()
