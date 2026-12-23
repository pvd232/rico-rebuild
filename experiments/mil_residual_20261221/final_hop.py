"""Fit Hopfield with two-step identities at each prior model's fixed epoch and policy.

Both identities are frozen. Measured responses still supply the donor bank
and the prediction loss. The alternative identity uses only FIT control
fractions to estimate the map from annotations.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rico.domain.hopfield.asymmetric.retrieval import calibrated_weights
from rico.domain.hopfield.asymmetric.training import calibrate_loss, similarity
from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.loss.hopfield.objective import loss_terms, weighted_loss
from rico.stages.hopfield.config import HopfieldTrainConfig

from .final_fit import CONTROL_SHA, fractions
from .hop_pair import ARMS, SEEDS, inputs, load
from .score_joint import digest, pearson, read
from .step_init import check_prior, initialize, normalize
from .weights import adjust

ROOT = Path("final/hop")
SRC = Path("work/sensitivity/R1_100")


def identity(arm: str) -> torch.Tensor:
    prior = Path("work/priors.npz")
    check_prior(prior)
    target = (
        load(SRC / "dependency.pt")["family_target"]
        if arm == "response"
        else fractions(Path("final/control_fit.npy"))
    )
    x, w = initialize(prior, target)
    absent = x[:1703].abs().amax(0) == 0
    assert int(absent.sum()) == 403 and not w[absent].count_nonzero()
    return normalize(x @ w).detach()


def run(arm: str, seed: int) -> None:
    name = f"{arm}_{seed}"
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=False)
    source = Path("hop") / name
    old = read(source / "selection.json")
    assert digest(source / "model.pt") == old["model"]
    policy = {k: old["policy"][k] for k in ("epoch", "topk", "regime")}
    fit, q, key, teacher = inputs(arm)
    values = identity(arm)
    fit["family_fit"], q["family_tune"], q["family_hold"] = values.split(
        [1703, 82, 272]
    )
    cfg = HopfieldTrainConfig(seed=seed, training_temperature=0.075)
    weights, norms = calibrate_loss(fit, key, teacher, cfg)
    configure_reproducible_torch(seed, key.device, fast_cuda=False)
    model = HopfieldEncoder(192, cfg.hidden_dim, cfg.latent_dim).to(key.device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        fused=True,
    )
    history = []
    for _ in range(policy["epoch"]):
        opt.zero_grad(set_to_none=True)
        sim = similarity(model, fit["family_fit"], key)
        loss = weighted_loss(
            loss_terms(
                sim,
                teacher,
                fit["values"],
                fit["matched_fit"],
                cfg.training_temperature,
            ),
            weights,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        assert torch.isfinite(loss)
        opt.step()
        history.append(float(loss.detach()))
    torch.save(
        dict(
            model=model.state_dict(),
            identity=values,
            policy=policy,
            seed=seed,
            config=cfg.model_dump(mode="json"),
        ),
        out / "model.pt",
    )
    model.load_state_dict(load(out / "model.pt")["model"], strict=True)
    model.eval()
    record = dict(
        name=name,
        policy=policy,
        prior=digest(Path("work/priors.npz")),
        fractions=CONTROL_SHA,
        source=old["model"],
        driver=digest(Path(__file__)),
        model=digest(out / "model.pt"),
        weights=weights.model_dump(),
        norms=norms,
        history=history,
    )
    with torch.no_grad():
        v = fit["values"]
        rms = v.std(1, unbiased=False)
        factor = rms.median() / rms.clamp_min(1e-8)
        for split in ("tune", "hold"):
            rows = (
                np.arange(82)
                if split == "tune"
                else np.load("work/M/benchmark_split.npz")["rows"]
            )
            truth = np.load(
                "work/M/tune_truth.npz"
                if split == "tune"
                else "work/M/benchmark_truth.npz"
            )
            np.testing.assert_array_equal(
                np.asarray(q["ids_" + split])[rows], truth["perts"]
            )
            dist = calibrated_weights(
                similarity(model, q["family_" + split], key), policy
            )
            prediction = adjust(dist, factor, "sqrt_rms") @ v + q["shift_" + split]
            result = pearson(prediction[rows].cpu().numpy(), truth["historical"])
            np.savez(out / f"{split}.npz", perts=truth["perts"], score=result)
            record[split] = float(result.mean())
    (out / "run.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    print(name, record["tune"], record["hold"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS)
    for arm in ARMS:
        run(arm, parser.parse_args().seed)
