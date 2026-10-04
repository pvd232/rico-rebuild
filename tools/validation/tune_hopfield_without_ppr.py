"""Small predeclared TUNE-only search for the PPR-free Hopfield family fit."""

import json
from pathlib import Path
import numpy as np
from viper import execution
from viper.authoring import input, plan, experiment, variant, replicate
from viper.references import GitFileRef
from viper.repository import read_source
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env
from rico.plans.asymmetric_hopfield import (
    declare_hopfield_training,
    family_prior_inputs,
)
from rico.stages.hopfield.config import HopfieldFamilyConfig
from rico.eval.metrics import pearson_delta_torch
from rico.commands.publish_hopfield_benchmark import execute


def main():
    root = Path.cwd()
    source = read_source(root)
    out = root / "reports/hopfield_without_ppr/tuning.json"
    baseline = json.loads((out.parent / "results.json").read_text())
    env = LocalEnvSpec(
        compute=CUDAComputeSpec(model="NVIDIA L4", count=1),
        lockfile=GitFileRef(
            repository=source.repository, commit=source.commit, path="pyproject.toml"
        ),
        python_env=observe_python_env(),
    )
    # Declare all candidates before reading any of their validation scores.
    candidates = [
        ("ridge_quarter", 25000.0, 1.4),
        ("ridge_fourfold", 400000.0, 1.4),
        ("scale_one", 100000.0, 1.0),
        ("scale_two", 100000.0, 2.0),
    ]
    receipt = dict(
        source_commit=source.commit,
        seed=123457,
        selection="maximum TUNE Pearson delta",
        candidates=candidates,
        arms={
            "reference": dict(
                ridge_scale=100000.0,
                output_multiplier=1.4,
                tune_pearson_delta=baseline["scores"]["tune"],
                run=baseline["run"],
            )
        },
    )
    out.write_text(json.dumps(receipt, indent=2) + "\n")
    for name, ridge, scale in candidates:
        stages, trained, _, _ = declare_hopfield_training(
            input(
                "source",
                path="inputs/hopfield/expanded/data.pt",
                data_role="validation",
            ),
            input(
                "release",
                path="configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json",
                data_role="training",
            ),
            family_sources=family_prior_inputs(),
            family_config=HopfieldFamilyConfig(
                ridge_scale=ridge, output_multiplier=scale
            ),
        )
        study = experiment(
            experiment_id="hopfield_no_ppr_tune_" + name + "_" + source.commit[:8],
            variants=(
                variant("expanded", stages=stages, estimator=trained.outputs["model"]),
            ),
            replicates=(replicate(seed=123457),),
        )
        result = execution.run(
            plan(experiment=study, source=source, env=env), repository_root=root
        )
        if result.status != "succeeded":
            raise RuntimeError("TUNE candidate failed: " + name)
        with np.load(
            result.path.parent
            / "artifacts/train_hopfield/predictions/tune_predictions.npz"
        ) as z:
            score = float(
                pearson_delta_torch(z["prediction"], z["target"], device="cpu")
            )
        receipt["arms"][name] = dict(
            ridge_scale=ridge,
            output_multiplier=scale,
            tune_pearson_delta=score,
            run=str(result.path.relative_to(root)),
        )
        out.write_text(json.dumps(receipt, indent=2) + "\n")
        print("TUNE_RESULT", name, score, flush=True)
    selected = max(
        receipt["arms"], key=lambda name: receipt["arms"][name]["tune_pearson_delta"]
    )
    receipt["selected"] = selected
    out.write_text(json.dumps(receipt, indent=2) + "\n")
    print("TUNE_SELECTED", selected, flush=True)
    if selected == "reference":
        receipt["selected_hold_pearson_delta"] = baseline["scores"]["hold"]
        receipt["evaluation_run"] = baseline["run"]
    else:
        cfg = receipt["arms"][selected]
        # Selection is persisted before the selected configuration receives HOLD evaluation.
        result = execute(
            root,
            "inputs/hopfield/expanded",
            "hopfield_no_ppr_selected_" + source.commit[:8],
            confirm=False,
            family_config=HopfieldFamilyConfig(
                ridge_scale=cfg["ridge_scale"],
                output_multiplier=cfg["output_multiplier"],
            ),
        )
        run = Path(result["candidate"]).parent
        with np.load(
            run / "artifacts/train_hopfield/predictions/tune_predictions.npz"
        ) as z:
            replay = float(
                pearson_delta_torch(z["prediction"], z["target"], device="cpu")
            )
        if replay != cfg["tune_pearson_delta"]:
            raise RuntimeError("Selected-run TUNE reproduction changed")
        with np.load(
            run / "artifacts/evaluate_hopfield/predictions/predictions.npz"
        ) as z:
            receipt["selected_hold_pearson_delta"] = float(
                pearson_delta_torch(z["prediction"], z["target"], device="cpu")
            )
        receipt["evaluation_run"] = str(Path(result["candidate"]).relative_to(root))
    out.write_text(json.dumps(receipt, indent=2) + "\n")
    print("SELECTED_HOLD", receipt["selected_hold_pearson_delta"], flush=True)


if __name__ == "__main__":
    main()
