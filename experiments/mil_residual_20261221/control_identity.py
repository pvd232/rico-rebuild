"""Replace the supervision of the perturbation identity with control-state fractions.

The cluster data come from perturbation-labelled cells projected onto a
control-program bank. The ridge targets are FIT cluster fractions. TUNE
fractions choose a checkpoint of the auxiliary cluster predictor only.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rico.domain.ctrl19_holdout import Ctrl19HoldoutConfig, _fit_distribution_mlp
from rico.domain.mil.serialization import seed_all
from rico.priors.control import CONTROL_PRIOR_PENALTIES
from rico.priors.supervised_family import fit_grouped

from .score_joint import digest, read

SPLITS = ("fit", "tune", "hold")


def coordinates(
    blocks: dict[str, np.ndarray], target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Compute separate annotation and auxiliary maps with the same target."""
    rows = torch.arange(1703, device="cuda")
    assert target.shape == (1703, 64) and blocks["modern_annotations"].shape == (
        2057,
        6766,
    )
    main, _, m = fit_grouped(
        {"modern_annotations": blocks["modern_annotations"]},
        rows,
        target,
        {"modern_annotations": 1.0},
    )
    aux, _, a = fit_grouped(blocks, rows, target, CONTROL_PRIOR_PENALTIES)
    return main.cpu(), (aux * 1.4).cpu(), dict(main=m, auxiliary=a)


def prepare(workspace: Path) -> None:
    seed_all(123464)
    src = workspace / "sensitivity/R1_100"
    manifest = read(src / "manifest.json")
    files = {k: Path("work") / k for k in ("targets_R.npz", "priors.npz")}
    # The target archive has no row names. Verify its exact source and
    # independently reproduce both historical maps before replacing them.
    for k, path in files.items():
        assert digest(path) == manifest["source_sha256"][k]
    for name in ("response_data", "dependency"):
        assert digest(src / (name + ".pt")) == manifest["files"][name]["sha256"]
    state = torch.load(src / "dependency.pt", map_location="cpu", weights_only=True)
    raw = torch.load(
        src / "response_data.pt", mmap=True, map_location="cpu", weights_only=True
    )["data"]
    perts = raw["perturbations"]
    assert len(set(sum((perts[k] for k in SPLITS), []))) == 2057
    assert [len(perts[k]) for k in SPLITS] == [1703, 82, 272]
    assert torch.equal(
        torch.cat([raw["split_rows"][k] for k in SPLITS]), torch.arange(2057)
    )
    assert all(v.count_nonzero() == 0 for v in state["shift"].values())
    blocks = dict(np.load(files["priors.npz"]))
    original, aux, _ = coordinates(blocks, state["family_target"].cuda())
    for key in ["family", "student_family", "proxy_family"]:
        torch.testing.assert_close(original, state[key])
    torch.testing.assert_close(aux, state["control_family"])
    torch.save(dict(family=state["family"]), "response.pt")
    targets = np.load(files["targets_R.npz"])
    y = torch.from_numpy(targets["fit"]).cuda()
    assert y.shape == (1703, 64) and torch.isfinite(y).all() and (y >= 0).all()
    torch.testing.assert_close(
        y.sum(1), torch.ones(1703, device="cuda"), atol=2e-5, rtol=0
    )
    main, aux, report = coordinates(blocks, y)
    features = {
        s: v.numpy() for s, v in zip(SPLITS, aux.split([1703, 82, 272]), strict=True)
    }
    probs, weights, epoch, kl = _fit_distribution_mlp(
        features,
        targets["fit"],
        targets["tune"],
        Ctrl19HoldoutConfig(device="cuda", refit_scope="fit_only"),
    )
    mu = probs["fit"].mean(0)
    sd = probs["fit"].std(0).clip(min=1e-6)
    control = {k: torch.from_numpy((v - mu) / sd) for k, v in probs.items()}
    assert all(torch.isfinite(v).all() for v in [main, aux, *control.values()])
    update = dict(
        family=main,
        student_family=main.clone(),
        proxy_family=main.clone(),
        family_target=y.cpu(),
        control_family=aux,
        control=control,
        control_model={k: torch.from_numpy(v) for k, v in weights.items()},
        manifest=digest(src / "manifest.json"),
        perturbations=perts,
    )
    torch.save(update, "control.pt")
    report.update(
        files={k: digest(v) for k, v in files.items()},
        manifest=update["manifest"],
        control=digest(Path("control.pt")),
        response=digest(Path("response.pt")),
        epoch=epoch,
        tune_kl=float(kl),
        target_rank=int(
            torch.linalg.matrix_rank(y.double() - y.double().mean(0), atol=1e-4)
        ),
        query_rank=int(torch.linalg.matrix_rank(main[:1703])),
        distinct_rows=len(torch.unique(main, dim=0)),
    )
    Path("identity.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    prepare(parser.parse_args().workspace)
