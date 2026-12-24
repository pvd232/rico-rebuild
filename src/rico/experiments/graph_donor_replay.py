"""Inference-only donor interrogation in the exact archived G checkpoint runtime.

This adapter runs with each checkpoint's retained arm and lib on PYTHONPATH,
not the current RICO training implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from torch import nn

SEEDS = (123464, 123465, 123466)
CHECKPOINTS = {
    123464: "4b386d8e47c23c055b30f51daf16e0e89e94b601cccefa4644d96172d98b37bc",
    123465: "ba901b1522379b3c242b5571ff671fd5bae4c419ced049de6747ff7c838cc337",
    123466: "a46244f7813f39208614f3d734707b1f673c8b9a4832ff0721c7be54bb43bab5",
}
MANIFEST = "de578cdfbd51cb9ea2860b8adf49b2183ebe3797bb49a3368f79d6366b91d45d"
PRIOR = "112f962344d880ee80acf1e623aa5c7374a9560956fedda9be207e6536a8ff94"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def module(name: str) -> ModuleType:
    """Load the original checkpoint's own implementation, not reconstructed code."""
    return importlib.import_module(name)


def verify_source(root: Path, seed: int) -> Path:
    folder = root / f"b_{seed}"
    if digest(folder / "model.pt") != CHECKPOINTS[seed]:
        raise ValueError("Frozen checkpoint identity differs")
    bank = root / "work/sensitivity/independent"
    if (
        digest(bank / "manifest.json") != MANIFEST
        or digest(root / "work/priors.npz") != PRIOR
    ):
        raise ValueError("Frozen bank or prior differs")
    return bank


def verify_replay(folder: Path, result: dict[str, np.ndarray]) -> float:
    with np.load(folder / "epoch16.npz", allow_pickle=False) as saved:
        # The original GPU inference weights and frozen graph-zero outputs
        # provide an independent parity witness, not a newly selected model.
        np.testing.assert_allclose(
            result["on_prediction"], saved["adjusted"], rtol=2e-4, atol=2e-4
        )
        np.testing.assert_allclose(
            result["zero_prediction"], saved["zero"], rtol=2e-4, atol=2e-4
        )
        tv = np.abs(result["on_weights"] - saved["weights"]).sum(1) / 2
        if float(tv.max()) > 2e-3:
            raise ValueError("Retrieved donor weights differ from frozen G")
    return float(tv.max())


@torch.no_grad()
def replay(root: Path, seed: int, target: Path) -> None:
    bank = verify_source(root, seed)
    folder = root / f"b_{seed}"
    raw_fit = module("arm.raw_fit")
    model_code = module("rico.domain.mil.model")
    inf = module("rico.domain.mil.inference")
    inputs = module("rico.domain.mil.inputs")
    if inf.__file__ is None or not Path(inf.__file__).resolve().is_relative_to(
        folder / "lib"
    ):
        raise ValueError("Wrong archived inference runtime")
    relation = module("rico.domain.regulatory_response_graph").RELATIONS.index(
        "region_to_gene"
    )
    adjust = module("arm.weights").adjust
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    data = inputs.load_response_data(
        bank / "response_data.pt", inputs.read_manifest(bank / "manifest.json")
    )
    ck = torch.load(folder / "model.pt", map_location=device, weights_only=True)
    if ck["seed"] != seed or ck["epoch"] != 16 or data.identity.shape != (2057, 112):
        raise ValueError("Unexpected source architecture")
    st = ck["dependency"]
    if any(torch.count_nonzero(v) for v in st["shift"].values()):
        raise ValueError("Unexpected source shift")
    data.identity = torch.cat((st["family"], data.identity), 1)
    env = data.environment(st)
    arch = model_code.ModelConfig(**ck["architecture"])
    core = model_code.RegulatoryGraphEncoder(
        model_code.QueryBackbone(368, device=device),
        env.episodes,
        seed,
        "regulatory",
        64,
        0.05,
        cis_gate="learned",
    )
    model = model_code.PriorWeightedDonorRetrieval(core)
    model_code.configure_context(core, arch.ag_context)
    core.active[0] = False
    model.shared_decoder = model_code.FixedBasisDecoder(
        st["basis"], arch.program_fields
    )
    model.activity = model_code.ProcessProgramEncoder(
        env.mechanism_graph,
        st["basis"],
        ck["program_rank"],
        depth=ck["propagation_depth"],
        fields=arch.program_fields,
        fallback=arch.process_fallback,
    )
    x = raw_fit.annotation_matrix(root / "work/priors.npz")
    inactive = x[:1703].abs().amax(0) == 0
    if int(inactive.sum()) != 403:
        raise ValueError("Annotation support changed")
    x[:, inactive] = 0
    x = (x / 6766**0.5).float().to(device)
    model.register_buffer("step_x", x, persistent=False)
    model.dynamic_proxy = True
    for name in ("step_weight", "step_head"):
        model.register_parameter(
            name, nn.Parameter(torch.empty_like(ck["model"][name]))
        )
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    if (
        model.core.active[0]
        or not all(model.core.active[1:])
        or inf.TEMPERATURE_MULTIPLIER != 0.975
    ):
        raise ValueError("Graph/temperature route differs")
    with np.load(root / "arm/noise.npz", allow_pickle=False) as noise:
        np.testing.assert_array_equal(noise["perts"], data.perturbations["fit"])
        direct = torch.as_tensor(noise["weight"], device=device)
    fit = raw_fit.features(model, env, "fit")
    identity = raw_fit.features(model, env, "tune")
    roots = env.episodes.roots["tune"]
    graph = inf.prepare(env.episodes, roots)
    activity = model.activity(
        torch.arange(len(roots), device=device) + env.offsets["tune"]
    )
    model.log_temperature.add_(float(np.log(0.975)))
    result = {
        "ids": np.asarray(data.perturbations["tune"]),
        "fit_ids": np.asarray(data.perturbations["fit"]),
    }

    # The dynamic root imputation is TUNE-query prior similarity over the
    # exact FIT donor set; it is not the learned final retrieval distribution.
    # The retained step_layers.reweight uses a literal top-17 ranking
    # followed by the first 16 eligible donors and temperature 0.18. TUNE
    # roots have no FIT row, so none of the 17 candidates is self.
    if bool((env.episodes.row[roots] >= 0).any()):
        raise ValueError("TUNE root is a FIT donor")
    pv, pi = core.step_similarity[roots].topk(17, dim=1)
    result["root_proxy_donor_indices"] = pi[:, :16].cpu().numpy()
    result["root_proxy_weights"] = (pv[:, :16] / 0.18).softmax(1).cpu().numpy()

    def predict(name: str) -> None:
        q = model.query(identity, graph)
        coef, weights = model.retrieve(
            q, identity, fit, env.keys, env.context["memory"]
        )
        base = torch.cat(
            [
                model.shared_decoder(c, b)
                for c, b in zip(coef.split(24), activity.split(24), strict=True)
            ]
        )
        adjusted = adjust(weights, direct, "reliability")
        full = inf.recover(base, adjusted, env.context["residual_bank"])
        for field, tensor in (
            ("weights", weights),
            ("adjusted_weights", adjusted),
            ("prediction", full),
            ("base", base),
            ("query", q),
        ):
            result[name + "_" + field] = tensor.detach().cpu().numpy()

    with model.core.reuse_evidence():
        predict("on")
        w = model.core.graph_input.weight.clone()
        try:
            model.core.graph_input.weight.zero_()
            predict("zero")
        finally:
            model.core.graph_input.weight.copy_(w)
        try:
            core.active[relation] = False
            predict("region_off")
        finally:
            core.active[relation] = True
    tv = verify_replay(folder, result)
    result["checkpoint_sha256"] = np.asarray(CHECKPOINTS[seed])
    result["manifest_sha256"] = np.asarray(MANIFEST)
    np.savez_compressed(target, **result)
    print(
        json.dumps(
            dict(
                seed=seed,
                checkpoint=CHECKPOINTS[seed],
                max_full_weight_tv_drift=tv,
                output_sha256=digest(target),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay(args.root.resolve(), args.seed, args.output.resolve())
