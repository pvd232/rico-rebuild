"""Execute the full selected Hopfield training DAG and compare its frozen result."""

import json
from pathlib import Path

import numpy as np
import torch
from rico.domain.shared_program.serialization import file_sha256
from viper import execution
from viper.authoring import experiment, input, plan, replicate, variant
from viper.references import GitFileRef
from viper.repository import read_source
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.plans.asymmetric_hopfield import declare_hopfield_training

root = Path.cwd()
source = read_source(root)
config = json.loads(
    (
        root / "configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json"
    ).read_text()
)
preset = config["presets"]["expanded"]
assert (
    file_sha256(root / "inputs/hopfield/expanded/checkpoint.pt")
    == preset["models"][0]["checkpoint"]["sha256"]
)
stages, training, memory, queries = declare_hopfield_training(
    input("source", path="inputs/hopfield/expanded/data.pt", data_role="validation"),
    input(
        "release",
        path="configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json",
        data_role="training",
    ),
    historical_family=True,
)
study = experiment(
    experiment_id="hopfield_component_gate_" + source.commit[:8],
    variants=(variant("expanded", stages=stages, estimator=training.outputs["model"]),),
    replicates=(replicate(seed=123457),),
)
env = LocalEnvSpec(
    compute=CUDAComputeSpec(model="NVIDIA L4", count=1),
    lockfile=GitFileRef(
        repository=source.repository, commit=source.commit, path="pyproject.toml"
    ),
    python_env=observe_python_env(),
)
result = execution.run(
    plan(experiment=study, source=source, env=env), repository_root=root
)
print("NATIVE_RESULT", result.status, result.path, flush=True)
if result.status != "succeeded":
    raise RuntimeError("Native component run failed")
run = result.path.parent
new = torch.load(
    run / "archive/exports/train_hopfield/model/model.pt",
    map_location="cpu",
    weights_only=True,
)
old = torch.load(
    "inputs/hopfield/expanded/checkpoint.pt", map_location="cpu", weights_only=True
)
equal = {k: torch.equal(v, old["state_dict"][k]) for k, v in new["state_dict"].items()}
with (
    np.load(
        run / "archive/exports/train_hopfield/predictions/tune_predictions.npz"
    ) as z,
    np.load("inputs/hopfield/expanded/predictions.npz") as expected,
):
    error = float(np.max(np.abs(z["prediction"] - expected["tune"])))
receipt = dict(
    source=source.commit,
    run=str(result.path),
    status=result.status,
    state_dict_exact=all(equal.values()),
    parameters=equal,
    policy=new["policy"],
    reference_policy=old["policy"],
    tune_prediction_max_error=error,
)
out = root / "archive/reports/viper_components"
out.mkdir(exist_ok=True, parents=True)
(out / "hopfield_gate.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("HOPFIELD_PARITY", json.dumps(receipt), flush=True)
assert all(equal.values()) and error == 0 and new["policy"] == old["policy"]
