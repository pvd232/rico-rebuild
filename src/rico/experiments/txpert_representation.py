"""Extract selected 733-FIT RICO query representations without evaluation targets."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build
from viper.storage import workflow

from rico.commands.compute import GPU
from rico.domain.mil.inference import prepare
from rico.domain.mil.inputs import (
    PreparedResponseData,
    load_response_data,
    read_manifest,
)
from rico.domain.mil.learned_identity import (
    identity_view,
    prepare_features,
    published_fit,
)
from rico.domain.mil.model import restore_selected_model
from rico.domain.mil.serialization import file_sha256, load_tensor_file, seed_all
from rico.experiments.p7_published_fit import check_restricted_manifest
from rico.identifiers import load_gene_catalog

SOURCE = {
    "model": (
        "model.pt",
        "d3e5f0bd29ae451283293be35a49ebe6a055e51ede2b2d73195363c70b2e6461",
    ),
    "response_data": (
        "response_data.pt",
        "2cdb502795d9b773f9385cc91d3f531b87de777d0cd51ab2438a867a67fc5b62",
    ),
    "manifest": (
        "manifest.json",
        "ca14c73a3626500fa0348043c66df3b38894abd0cd3b91a483c65d653590834c",
    ),
    "annotations": (
        "annotations.npz",
        "112f962344d880ee80acf1e623aa5c7374a9560956fedda9be207e6536a8ff94",
    ),
    "availability": (
        "availability.npz",
        "ff6c1db3f024c9b7b5b0455f46ad739b3f36781090688a9f796d2a37b6d92ea9",
    ),
    "catalog": (
        "catalog.json",
        "5b7aa2c922f5bb46eceb9dafc02621d0c4170b1f2dc16d0ad5c57a62dd4786c2",
    ),
    "projection": (
        "projection.json",
        "275095c3e97cf77faf8436240c116b9038575bcbae5f49318bcd3ffca6c5337f",
    ),
}
SPLITS = {"fit": 733, "tune": 82, "hold": 272}


def validated_axis(
    data: PreparedResponseData, catalog_path: Path, projection: dict[str, Any]
) -> tuple[list[int], list[str], list[str]]:
    """Require the same exact unique HGNC match used by the prior projection."""
    catalog = load_gene_catalog(catalog_path)
    labels = {
        name.casefold(): g.hgnc_id
        for g in catalog.genes
        for name in (g.symbol, *g.aliases, g.hgnc_id, g.ensembl_gene_id)
        if name
    }
    axis = projection["node_axis"]
    mapped = {
        i: labels[name.casefold()]
        for i, name in enumerate(axis)
        if name.casefold() in labels
    }
    count = Counter(mapped.values())
    nodes, names, splits = [], [], []
    for split, n in SPLITS.items():
        matched = projection["split_indices"][split]
        symbols = [axis[i] for i in matched]
        rows = data.split_rows[split][:n].cpu().numpy()
        ids = data.mechanism_graph["hgnc_ids"][rows].astype(str).tolist()
        if len(matched) != n or symbols != data.perturbations[split][:n]:
            raise ValueError("Exact published perturbation order differs")
        if (
            any(count[mapped[i]] != 1 for i in matched)
            or [mapped[i] for i in matched] != ids
        ):
            raise ValueError("HGNC mapping differs from restricted bank")
        nodes.extend(matched)
        names.extend(symbols)
        splits.extend([split] * n)
    if len(set(nodes)) != 1087:
        raise ValueError("Published perturbations overlap")
    return nodes, names, splits


@torch.no_grad()
def _extract(context: StageContext[BuildConfig]) -> None:  # noqa: C901
    """Replay the exact selected graph and suppress only graph-input injection."""
    files = {name: context.input_file(name) for name in SOURCE}
    for name, (_, digest) in SOURCE.items():
        if file_sha256(files[name]) != digest:
            raise ValueError("Restricted lineage input differs: " + name)
    manifest = read_manifest(files["manifest"])
    check_restricted_manifest(manifest)
    data = load_response_data(files["response_data"], manifest)
    if not published_fit(data) or data.tune_truth is not None:
        raise ValueError("Expected restricted FIT-only query inputs")
    saved = load_tensor_file(files["model"], device="cuda")
    if (
        saved["schema_version"] != 3
        or saved["input_manifest_sha256"] != SOURCE["manifest"][1]
        or saved["seed"] != 123465
        or saved["epoch"] != 11
        or saved["architecture"]["identity_encoder"] != "learned_g"
        or not saved["architecture"]["heterograph_enabled"]
    ):
        raise ValueError("Unexpected selected model lineage")
    ep = data.episodes
    if (
        int((ep.row >= 0).sum()) != 733
        or not torch.equal(
            ep.row[ep.roots["fit"]], torch.arange(733, device=ep.row.device)
        )
        or saved["dependency"]["graph_values"].shape[0] != 733
        or saved["dependency"]["keys"].shape != (733, 128)
    ):
        raise ValueError("Graph donor observations are not restricted FIT")
    nodes, names, splits = validated_axis(
        data, files["catalog"], json.loads(files["projection"].read_bytes())
    )
    seed_all(saved["seed"])
    features = prepare_features(data, files["annotations"], files["availability"])
    # Recompute the original authenticated FIT-standardized annotation
    # features; the selected checkpoint's learned projection is not refitted.
    if saved["dependency"]["family"].shape == features["teacher"].shape:
        torch.testing.assert_close(
            saved["dependency"]["family"], features["teacher"], rtol=1e-4, atol=1e-5
        )
    model, env = restore_selected_model(data, saved, features)
    model.eval()
    if (
        model.response_width != 128
        or model.core.active[0]
        or env.targets.keys() != {"fit"}
    ):
        raise ValueError("Encoder width, PPI route or label scope differs")
    view = identity_view(model.learned_identity, env)
    on, off = [], []
    with model.core.reuse_evidence():
        for split, n in SPLITS.items():
            for rows in torch.arange(n, device=env.keys.device).split(128):
                identity = view.features[split][rows]
                graph = view.graph(
                    prepare(env.episodes, env.episodes.roots[split][rows])
                )
                on.append(model.query(identity, graph).cpu())
                # Mathematically exact zero injection: same learned input
                # features and student MLP, no graph-input term.
                off.append(model.core.student(identity).cpu())
    a, b = torch.cat(on), torch.cat(off)
    if (
        a.shape != (1087, 128)
        or b.shape != a.shape
        or not torch.isfinite(a).all()
        or not torch.isfinite(b).all()
    ):
        raise ValueError("Representation axes or finiteness differ")
    torch.testing.assert_close(a.norm(dim=1), torch.ones(len(a)), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(b.norm(dim=1), torch.ones(len(b)), rtol=1e-5, atol=1e-6)
    diff = (a - b).norm(dim=1)
    if not bool((diff > 1e-7).any()):
        raise ValueError("Graph injection has no effect")
    np.savez_compressed(
        context.outputs["representations"],
        node_indices=np.asarray(nodes),
        perts=np.asarray(names),
        splits=np.asarray(splits),
        graph_on=a.numpy(),
        graph_off=b.numpy(),
    )
    audit = {
        "source_training_run": "01MAM3XKBMD35ZYGKJWY4FB79T",
        "source_preparation_run": "01MAM3EHP31QKVKZVRFNC6900K",
        "source_score_run": "01MAM49X1F65451261HVQK985R",
        "source_sha256": {k: v[1] for k, v in SOURCE.items()},
        "selected_epoch": saved["epoch"],
        "seed": saved["seed"],
        "fit_graph_observations": 733,
        "query_width": 128,
        "split_counts": SPLITS,
        "context_only": 970,
        "tune_hold_targets_loaded": False,
        "graph_off": "same selected student, exact graph-input term removed",
        "graph_on_off_l2_mean": float(diff.mean()),
        "graph_on_off_l2_max": float(diff.max()),
        "representations_sha256": file_sha256(context.outputs["representations"]),
    }
    context.outputs["audit"].write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n"
    )


@build(config=BuildConfig)
def extract(context: StageContext[BuildConfig]) -> None:
    _extract(context)


def run(root: Path, location: Path) -> Path:
    declaration = stage(
        extract,
        stage_id="extract_txpert_rico_representation",
        inputs={
            name: input(
                name, path=(location / filename).as_posix(), data_role=DataRole.TRAIN
            )
            for name, (filename, _) in SOURCE.items()
        },
        outputs={
            "representations": output(
                relative_path="representations.npz", data_role=DataRole.TRAIN
            ),
            "audit": output(relative_path="audit.json", data_role=DataRole.TRAIN),
        },
        file_access="declared",
        reuse="verified",
    )
    with workflow(root, destination="local"):
        result = execution.run(
            plan(
                stage=declaration,
                output="representations",
                framework="torch",
                compute=GPU,
                seed=123465,
            ),
            root=root,
        )
        if (
            result.status != "succeeded"
            or api.verify_run(run=result.path).status != "ok"
        ):
            raise RuntimeError("Native representation extraction failed")
        return result.path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--location", type=Path, required=True)
    args = parser.parse_args()
    print(run(Path.cwd(), args.location), flush=True)


if __name__ == "__main__":
    main()
