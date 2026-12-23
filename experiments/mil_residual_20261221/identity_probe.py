"""Post hoc interventions at inference on previously fitted models.

The two checkpoint families run in different processes with their own
libraries. Scores involving supervised features are diagnostics only.
"""

import json
import sys
from pathlib import Path
from typing import cast
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from rico.domain.mil import inference
from rico.domain.mil.config import ModelConfig
from rico.domain.mil.inputs import load_response_data, proxy_geometry, read_manifest
from rico.domain.mil.model import construct_model

from . import final_fit, raw_fit, step_layers
from .score_joint import SEEDS, digest, pearson
from .step_init import FIT, annotations
from .trial.off_basis import recover
from .weights import adjust

PRIOR = Path("work/priors.npz")
DEST = Path("raw/probe")
ALPHAS = (0, 25, 50, 75, 100)


def diagonal(target: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
    """Contribution of each centered FIT label, holding the learned scale fixed."""
    x = annotations(PRIOR)[:FIT]
    k = x @ x.T
    k /= torch.linalg.eigvalsh(k)[-1]
    h = 2 * k - k @ k
    y = target.double() - target.double().mean(0)
    raw = h @ y
    scale = raw.std(0, unbiased=False)
    start = (raw - raw.mean(0)) / scale
    torch.testing.assert_close(start.float(), initial[:FIT], atol=3e-5, rtol=3e-5)
    return (h.diagonal()[:, None] * y / scale).float()


def checkpoint(tag: str, seed: int) -> dict:
    folder = Path("final" if tag == "base" else "raw") / f"{tag}_{seed}"
    assert digest(folder / "model.pt") == (folder / "model.sha").read_text().split()[0]
    return torch.load(folder / "model.pt", map_location="cuda", weights_only=True)


def read_targets(perturbations: dict) -> tuple[dict, dict]:
    scores = {}
    targets = {}
    for split in ("tune", "hold"):
        truth = np.load(
            "work/M/tune_truth.npz" if split == "tune" else "work/M/benchmark_truth.npz"
        )
        rows = (
            np.arange(82)
            if split == "tune"
            else np.load("work/M/benchmark_split.npz")["rows"]
        )
        np.testing.assert_array_equal(
            np.asarray(perturbations[split])[rows], truth["perts"]
        )
        scores[split] = {"perts": truth["perts"]}
        targets[split] = (torch.as_tensor(rows, device="cuda"), truth["historical"])
    return scores, targets


@torch.no_grad()
def run(tag: str) -> None:
    assert tag in ("base", "graph64")
    src = Path("raw/work/sensitivity/independent")
    data = load_response_data(
        src / "response_data.pt", read_manifest(src / "manifest.json")
    )
    ppi = data.identity
    direct = torch.tensor(np.load("graph/noise.npz")["weight"], device="cuda")
    scores, targets = read_targets(data.perturbations)
    for seed in SEEDS:
        ref = checkpoint("base", seed)["dependency"]
        ck = checkpoint(tag, seed)
        state = ck["dependency"]
        data.identity = torch.cat((state["family"], ppi), dim=1)
        data.prepared_proxy_geometry = proxy_geometry(
            data.episodes, data.split_rows, state
        )
        env = data.environment(state)
        model, _ = construct_model(
            data,
            env,
            seed,
            ck["program_rank"],
            ck["propagation_depth"],
            ModelConfig(**ck["architecture"]),
        )
        if tag == "base":
            final_fit.attach(model, state["family_target"], str(PRIOR), tag)
        else:
            raw_fit.attach(
                cast("raw_fit.AnnotationModel", model), seed, str(PRIOR), tag
            )
        model.load_state_dict(ck["model"], strict=True)

        def evaluate(name: str) -> None:
            for split, (rows, truth) in targets.items():

                def reliability(
                    pred: torch.Tensor, weights: torch.Tensor, bank: torch.Tensor
                ) -> torch.Tensor:
                    return recover(pred, adjust(weights, direct, "reliability"), bank)

                with patch.object(inference, "recover", reliability):
                    pred = (
                        inference.predict_split(model, env, split, rows).cpu().numpy()
                    )
                score = pearson(pred, truth)
                if name == "original":
                    path = (
                        f"final/paired/{split}.npz"
                        if tag == "base"
                        else f"raw/paired/graph64_{split}.npz"
                    )
                    np.testing.assert_allclose(
                        score, np.load(path)[f"{tag}_{seed}"], rtol=1e-5, atol=1e-6
                    )
                scores[split][f"{name}_{seed}"] = score

        evaluate("original")
        if tag == "base":
            d = diagonal(ref["family_target"], ref["family"])
            full = step_layers.identity(model)
            for level in ALPHAS[1:]:
                changed = full.clone()
                changed[:FIT] -= (level / 100) * d
                with patch.object(step_layers, "identity", return_value=changed):
                    evaluate(f"subtract{level}")
        else:
            sim = getattr(model.core, "step_similarity")
            supervised = proxy_geometry(env.episodes, data.split_rows, ref)[
                "similarity"
            ]
            native = env.keys
            source = ref["keys"]
            u, _, vh = torch.linalg.svd(
                source.double().T @ native.double(), full_matrices=False
            )
            aligned = source @ (u @ vh).float()
            with patch.object(model, "dynamic_proxy", False):
                for level in ALPHAS[1:]:
                    fraction = level / 100
                    with patch.object(
                        model.core,
                        "step_similarity",
                        torch.lerp(sim, supervised, fraction),
                    ):
                        evaluate(f"proxy{level}")
                    with (
                        patch.object(model.core, "step_similarity", sim),
                        patch.object(
                            env,
                            "keys",
                            F.normalize(torch.lerp(native, aligned, fraction), dim=1),
                        ),
                    ):
                        evaluate(f"keys{level}")
        print(tag, seed, "verified")
    save(tag, scores)


def save(tag: str, scores: dict) -> None:
    for split, values in scores.items():
        np.savez_compressed(DEST / f"{tag}_{split}.npz", **values)
        print(
            split,
            json.dumps(
                {
                    k: float(np.mean([values[f"{k}_{s}"] for s in SEEDS]))
                    for k in sorted(
                        {key.split("_")[0] for key in values if key != "perts"}
                    )
                }
            ),
        )


if __name__ == "__main__":
    run(sys.argv[1])
