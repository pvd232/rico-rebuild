"""Matched native Viper experiments transferring current MIL Family64 to Hopfield."""

import json
from pathlib import Path

import numpy as np
import torch
from rico.domain.hopfield.selected.retrieval import calibrated_weights
from rico.domain.shared_program.serialization import file_sha256
from viper import execution
from viper.authoring import experiment, input, plan, replicate, stage, variant
from viper.outputs import StageOutputs
from viper.references import GitFileRef
from viper.repository import read_source
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.eval.metrics import pearson_delta_torch
from rico.plans.asymmetric_hopfield import artifact, declare_hopfield_training
from rico.stages.hopfield.family import export_mil_family64

root = Path.cwd()
source = read_source(root)
out = root / "archive/reports/hopfield_mil_family64"
out.mkdir(parents=True, exist_ok=True)
environment = LocalEnvSpec(
    compute=CUDAComputeSpec(model="NVIDIA L4", count=1),
    lockfile=GitFileRef(
        repository=source.repository, commit=source.commit, path="pyproject.toml"
    ),
    python_env=observe_python_env(),
)
release = json.loads(
    Path("configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json").read_text()
)
assert (
    file_sha256("inputs/hopfield/expanded/checkpoint.pt")
    == release["presets"]["expanded"]["models"][0]["checkpoint"]["sha256"]
)
baseline = torch.load(
    "inputs/hopfield/expanded/checkpoint.pt", weights_only=True, map_location="cpu"
)
with np.load("inputs/hopfield/expanded/predictions.npz") as old:
    baseline_predictions = {k: old[k].copy() for k in old.files}
results = dict(source=source.commit, baseline_policy=baseline["policy"], arms={})
for scale in (1.0, 1.4):
    arm = "mil_exact" if scale == 1.0 else "mil_hopfield_scale"
    exported = stage(
        export_mil_family64,
        stage_id="export_mil_family64",
        inputs={
            "catalog": input(
                "catalog",
                path="inputs/modern_annotation_sources/gene_catalog.json",
                data_role="training",
            ),
            "manifest": input(
                "manifest",
                path="inputs/mil_current/manifest.json",
                data_role="training",
            ),
            "dependency": input(
                "dependency",
                path="inputs/mil_current/dependency.pt",
                data_role="validation",
            ),
            "annotations": input(
                "annotations",
                path="archive/reports/viper_components/mil_gate/annotations.pt",
                data_role="training",
            ),
        },
        outputs=StageOutputs(family=artifact("family64.pt")),
        file_access="declared",
        reuse="verified",
    )
    stages, trained, memory, encoded = declare_hopfield_training(
        input(
            "source", path="inputs/hopfield/expanded/data.pt", data_role="validation"
        ),
        input(
            "release",
            path="configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json",
            data_role="training",
        ),
        family=exported.outputs["family"],
        catalog=input(
            "catalog",
            path="inputs/modern_annotation_sources/gene_catalog.json",
            data_role="training",
        ),
        family_scale=scale,
    )
    study = experiment(
        experiment_id="hopfield_" + arm + "_" + source.commit[:8],
        variants=(
            variant(
                "expanded",
                stages=(exported, *stages),
                estimator=trained.outputs["model"],
            ),
        ),
        replicates=(replicate(seed=123457),),
    )
    result = execution.run(
        plan(experiment=study, source=source, env=environment), repository_root=root
    )
    if result.status != "succeeded":
        raise RuntimeError("Native Family64 experiment failed")
    run = result.path.parent
    checkpoint = torch.load(
        run / "archive/exports/train_hopfield/model/model.pt",
        weights_only=True,
        map_location="cpu",
    )
    bank = torch.load(
        run / "archive/exports/donor_memory/memory/memory.pt",
        weights_only=True,
        map_location="cuda",
    )
    queries = torch.load(
        run / "archive/exports/encode_queries/encoded_queries/queries.pt",
        weights_only=True,
        map_location="cuda",
    )
    # HOLD truth is opened only after training and TUNE selection have completed.
    with torch.no_grad():
        sim = queries["embeddings"]["hold"] @ bank["embedding"].T
        prediction = (
            (
                calibrated_weights(sim, bank["policy"]) @ bank["values"]
                + queries["shifts"]["hold"]
            )
            .cpu()
            .numpy()
        )
    with np.load("inputs/hopfield/expanded/hold_truth.npz") as truth:
        np.testing.assert_array_equal(
            truth["perts"].astype(str), queries["ids"]["hold"]
        )
        np.testing.assert_array_equal(truth["genes"].astype(str), queries["gene_ids"])
        target = truth["historical"].copy()
    with np.load(
        run / "archive/exports/train_hopfield/predictions/tune_predictions.npz"
    ) as tune:
        tune_pd = pearson_delta_torch(tune["prediction"], tune["target"], device="cpu")
        baseline_tune = pearson_delta_torch(
            baseline_predictions["tune"], tune["target"], device="cpu"
        )
    baseline_hold = pearson_delta_torch(
        baseline_predictions["hold"], target, device="cpu"
    )
    hold_pd = pearson_delta_torch(prediction, target, device="cpu")
    scores = dict(
        scale=scale,
        tune_pearson_delta=tune_pd,
        hold_pearson_delta=hold_pd,
        tune_delta=tune_pd - baseline_tune,
        hold_delta=hold_pd - baseline_hold,
        policy=checkpoint["policy"],
        run=str(result.path.relative_to(root)),
        checkpoint_sha256=file_sha256(
            run / "archive/exports/train_hopfield/model/model.pt"
        ),
        transfer=json.loads(
            (
                run / "archive/exports/replace_family64/transfer_record/transfer.json"
            ).read_text()
        ),
    )
    np.savez_compressed(
        out / (arm + "_hold.npz"),
        prediction=prediction,
        target=target,
        perts=np.asarray(queries["ids"]["hold"]),
        genes=np.asarray(queries["gene_ids"]),
    )
    results["baseline"] = dict(
        tune_pearson_delta=baseline_tune, hold_pearson_delta=baseline_hold
    )
    results["arms"][arm] = scores
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(
        "FAMILY_TRANSFER_RESULT",
        arm,
        json.dumps({k: v for k, v in scores.items() if k != "transfer"}),
        flush=True,
    )
    del bank, queries, sim
    torch.cuda.empty_cache()
