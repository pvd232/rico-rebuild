"""Per-gene rescaling of the frozen dual model's three student inputs."""

from pathlib import Path

import torch
from torch import Tensor


def fuse(x: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
    """Return student features and multipliers. Empty PPI rows stay zero."""
    anno, string, physical = x.split((256, 112, 112), dim=1)
    norms = torch.stack([a.norm(dim=1) for a in (string, physical)], dim=1)
    present = norms > 0
    # The existing SVD256 block anchors the two relative log odds.
    anchor = torch.ones_like(norms[:, :1])
    inputs = torch.cat((anno, norms.log1p(), present.to(x.dtype), anchor), dim=1)
    logits = torch.cat((torch.zeros_like(anchor), inputs @ weight), dim=1)
    available = torch.cat((anchor.bool(), present), dim=1)
    probabilities = logits.masked_fill(~available, -torch.inf).softmax(1)
    mass = probabilities * available.sum(1, keepdim=True)
    # Guard the derivative at zero on excluded channels.
    gain = mass.masked_fill(~available, 1).sqrt().masked_fill(~available, 0)
    parts = [a * gain[:, i : i + 1] for i, a in enumerate((anno, string, physical))]
    return torch.cat(parts, dim=1), gain


def change(path: Path, old: str, new: str) -> None:
    src = path.read_text()
    if src.count(old) != 1:
        raise ValueError((str(path), old))
    revised = src.replace(old, new)
    compile(revised, str(path), "exec")
    path.write_text(revised)


def install() -> None:
    """Patch the private gate copy after applying the pinned dual graph."""
    raw = Path("arm/raw_fit.py")
    change(
        raw,
        "    params.append(model.step_head)",
        """    params.append(model.step_head)
    model.register_parameter("fusion_weight", nn.Parameter(w.new_zeros(261, 2)))
    params.append(model.fusion_weight)""",
    )
    change(
        raw,
        "        return step_layers.features(model, env, split)",
        """        from arm.fusion import fuse
        x = step_layers.features(model, env, split)
        out, gain = fuse(x, model.fusion_weight)
        if not torch.is_grad_enabled():
            setattr(model, "gain_" + split, gain.detach())
        return out""",
    )
    change(
        Path("work/sensitivity/lib/rico/domain/mil/training.py"),
        "            for name,g in [('source_ratio',",
        """            grad = model.fusion_weight.grad
            assert grad is not None and torch.isfinite(grad).all() and (grad[:256].norm(dim=0)>0).all()
            print("GATE_GRAD",grad.norm(dim=0).tolist())
            for name,g in [('source_ratio',""",
    )
    change(
        Path("arm/predict.py"),
        '    np.savez(folder/"predictions.npz",**outputs)',
        """    for part in ("fit","tune","hold"):
        gains = getattr(model,"gain_" + part)
        assert torch.isfinite(gains).all()
        outputs["gain_" + part] = gains.cpu().numpy()
    outputs["gate_weight"] = model.fusion_weight.detach().cpu().numpy()
    np.savez(folder/"predictions.npz",**outputs)""",
    )


if __name__ == "__main__":
    install()
