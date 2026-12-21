"""MIL with an identity estimated from FIT annotation features alone.

The old library names the leading identity block 'family'. In this run that
slot is created from annotations on each worker after loading stripped data.
No outcome tensor is an argument to the identity initializer.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rico.domain.mil.inputs import PreparedResponseData, ResponseEnvironment
    from rico.domain.mil.retrieval import PriorWeightedDonorRetrieval

    class AnnotationModel(PriorWeightedDonorRetrieval):
        """Attributes installed by attach, including optional rank factors."""

        step_weight: nn.Parameter
        step_x: Tensor
        origin: Tensor
        right: nn.Parameter
        step_head: nn.Parameter
        dynamic_proxy: bool


import torch
from torch import Tensor, nn

from . import final_fit, step_layers
from .raw_prepare import BLOCKED
from .step_init import FIT, check_prior, normalize
from .step_init import annotations as annotation_matrix
from .train import digest
from .trial.build import substitute

ARMS = (
    "learn64",
    "fixed64",
    "random64",
    "rank64",
    "graph64",
    "learn128",
    "fixed128",
    "learn256",
    "fixed256",
    "rank256",
)
FROZEN = tuple(a for a in ARMS if a.startswith("fixed"))
DYNAMIC = ("graph64",)
SEEDS = (123464, 123465, 123466)


def width(arm: str) -> int:
    assert arm in ARMS
    return next(k for k in (64, 128, 256) if arm.endswith(str(k)))


@torch.no_grad()
def initialize(path: Path, arm: str, seed: int) -> tuple[Tensor, Tensor]:
    """FIT-only SVD or an independent random projection in the same units."""
    x = annotation_matrix(path)
    fit = x[:FIT]
    inactive = fit.abs().amax(0) == 0
    assert int(inactive.sum()) == 403
    x[:, inactive] = 0
    k = width(arm)
    if arm == "random64":
        gen = torch.Generator(device=x.device).manual_seed(seed + 881)
        v = torch.randn(x.shape[1], k, device=x.device, dtype=x.dtype, generator=gen)
    else:
        vals, u = torch.linalg.eigh(fit @ fit.T)
        assert vals[-k] > 0 and vals[-k - 1] < vals[-k]
        v = (fit.T @ u[:, -k:].flip(1)) / vals[-k:].flip(0).sqrt()
        # Resolve the sign ambiguity by the largest absolute loading.
        v *= v.gather(0, v.abs().argmax(0, keepdim=True)).sign()
        torch.testing.assert_close(
            v.T @ v, torch.eye(k, device=x.device, dtype=x.dtype), atol=1e-7, rtol=1e-7
        )
    v[inactive] = 0
    scale = (fit @ v).std(0, unbiased=False)
    assert (scale > 0).all()
    return (x / x.shape[1] ** 0.5).float(), (v * x.shape[1] ** 0.5 / scale).float()


def install(
    data: PreparedResponseData, state: dict, path: Path, arm: str, seed: int
) -> None:
    """Supply fixed teacher covariates and initial proxies before any training."""
    assert not BLOCKED.intersection(state)
    assert data.identity.shape == (2057, 112)
    assert not data.episodes.similarity.count_nonzero()
    assert torch.equal(
        torch.cat([data.split_rows[k] for k in ("fit", "tune", "hold")]),
        torch.arange(2057, device="cuda"),
    )
    x, w = initialize(path, arm, seed)
    start = normalize(x @ w)
    state.update(
        family=start,
        student_family=start,
        proxy_family=start,
        control={"fit": start[:FIT, :0]},
    )
    data.identity = torch.cat((start, data.identity), dim=1)


def attach(
    model: AnnotationModel,
    seed: int,
    path: str,
    arm: str,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Train all loadings, a low-rank change, or only downstream weights."""
    x, w = initialize(Path(path), arm, seed)
    inactive = x[:FIT].abs().amax(0) == 0
    model.register_buffer("step_x", x, persistent=False)
    model.register_buffer("inactive_rows", inactive, persistent=False)
    params: list[nn.Parameter] = []
    if arm.startswith("rank"):
        model.register_buffer("origin", w, persistent=False)
        gen = torch.Generator(device=w.device).manual_seed(seed + 371)
        q = torch.linalg.qr(
            torch.randn(w.shape[1], 8, generator=gen, device=w.device)
        ).Q
        model.register_parameter("right", nn.Parameter(q.T.contiguous()))
        params.append(model.right)
        w = w.new_zeros(len(w), 8)
    model.register_parameter(
        "step_weight", nn.Parameter(w, requires_grad=arm not in FROZEN)
    )
    if arm in DYNAMIC:
        model.dynamic_proxy = True
    if arm not in FROZEN:
        model.step_weight.register_hook(lambda g: g.masked_fill(inactive[:, None], 0))
        params.append(model.step_weight)
    model.register_parameter("step_head", nn.Parameter(w.new_zeros(128, 5000)))
    params.append(model.step_head)
    if optimizer is not None:
        optimizer.add_param_group(dict(params=params, multiplier=1.0, weight_decay=0.0))


def identity(model: AnnotationModel) -> Tensor:
    w = model.step_weight
    if hasattr(model, "origin"):
        w = model.origin + w @ model.right
    return normalize(model.step_x @ w)


def features(model: AnnotationModel, env: ResponseEnvironment, split: str) -> Tensor:
    """Use the same trainable loading for query and donor annotations."""
    if getattr(model, "dynamic_proxy", False):
        return step_layers.features(model, env, split)
    lo, hi = {"fit": (0, 1703), "tune": (1703, 1785), "hold": (1785, 2057)}[split]
    z = identity(model)[lo:hi]
    return torch.cat((z, env.context["student_features"][split][:, z.shape[1] :]), 1)


def prepare(arm: str, folder: Path, source: Path) -> dict[str, str]:
    """Adapt only biological feature widths. Graph messages remain 64-wide."""
    hashes = final_fit.prepare("frozen" if arm in FROZEN else "base", folder, source)
    lib = folder / "lib"
    mil = lib / "rico/domain/mil"
    runner = lib / "tune_mil.py"
    src = runner.read_text()
    begin = src.index("        from arm.step_init import SPLITS")
    end = src.index("        pool = ResidentCellPool(", begin)
    runner.write_text(
        src[:begin]
        + """        from arm.raw_fit import install
        from arm.mask_fit import SCALE
        seed_all(config.seed)
        install(data,state,files["priors"],os.environ["MIL_ARM"],config.seed)
        data.gene_mse_scale=data.gene_mse_scale.new_tensor(SCALE)
"""
        + src[end:]
    )
    t = mil / "training.py"
    substitute(t, "from arm.final_fit import attach", "from arm.raw_fit import attach")
    substitute(t, 'attach(model,state["family_target"],', "attach(model,recipe.seed,")
    for name in ("training", "inference"):
        substitute(
            mil / (name + ".py"),
            "from arm import step_layers as steps",
            "from arm import raw_fit as steps",
        )
    # Only the dynamic 64-wide graph reuses steps.features from the former run.
    # Cached proxy similarities for every arm are built from the new inputs.
    k = width(arm)
    if k != 64:
        edits = {
            "training": ["width = 64"],
            "inputs": [
                "self.identity[rows, 64:]",
                "self.identity[self.split_rows[s], 64:]",
                "ep.gene_count, 64)",
            ],
            "retrieval": [".expand(64)", "self.identity_width - 64"],
            "model": ["weight[:, 64:]"],
            "teacher": ["PrivilegedTeacher(64, 128)", "expanded.weight[:, :64]"],
        }
        for name, anchors in edits.items():
            for anchor in anchors:
                substitute(mil / (name + ".py"), anchor, anchor.replace("64", str(k)))
    for p in (
        runner,
        t,
        mil / "inference.py",
        mil / "inputs.py",
        mil / "model.py",
        mil / "retrieval.py",
        mil / "teacher.py",
        Path(__file__),
    ):
        compile(p.read_text(), str(p), "exec")
        hashes[p.stem] = digest(p)
    assert "family_target" not in runner.read_text() + t.read_text()
    return hashes


def main() -> None:
    workspace, output, seed_text, arm = sys.argv[1:]
    seed = int(seed_text)
    assert seed in SEEDS and arm in ARMS
    folder = Path(output).resolve()
    if folder.exists():
        raise FileExistsError(folder)
    parent = Path(workspace).resolve()
    src = parent / "sensitivity/independent"
    cfg = json.loads(Path(__file__).with_name("mil_config.json").read_text())
    cfg["seed"] = seed
    inputs = {
        k: src / (k + ".pt") for k in ("response_data", "dependency", "cell_pool")
    }
    inputs.update(
        manifest=src / "manifest.json",
        tune_truth=parent / "M/tune_truth.npz",
        priors=parent / "priors.npz",
    )
    prior = check_prior(inputs["priors"])
    manifest = json.loads(inputs["manifest"].read_text())
    assert prior == manifest["source_sha256"]["priors.npz"]
    assert digest(inputs["tune_truth"]) == manifest["files"]["tune_truth"]["sha256"]
    patches = prepare(arm, folder, parent / "sensitivity/lib")
    os.environ.update(MIL_ARM=arm, MIL_PRIORS=str(inputs["priors"]))
    spec = dict(
        arm=arm,
        seed=seed,
        config=cfg,
        files={k: str(v) for k, v in inputs.items()},
        patches=patches,
        driver=digest(Path(__file__)),
        manifest=digest(inputs["manifest"]),
        prior=prior,
        identity_width=width(arm),
        response_identity=False,
    )
    (folder / "spec.json").write_text(json.dumps(spec, indent=2))
    (folder / "config.json").write_text(json.dumps(cfg, indent=2))
    script = folder / "lib/fit_raw.py"
    script.write_text("""from pathlib import Path
import json
from tune_mil import train_mil,MILTrainConfig
folder=Path(__file__).resolve().parents[1]
spec=json.loads((folder/"spec.json").read_text())
report=train_mil({k:Path(v) for k,v in spec["files"].items()},folder,MILTrainConfig.model_validate(spec["config"]))
assert report['selection']['rule']=='fixed_epoch_9' and not report['HOLD_outcome_access']
""")
    subprocess.run([sys.executable, str(script)], cwd=script.parent, check=True)


if __name__ == "__main__":
    main()
