"""Prepare isolated 16-epoch runs and measure masked FIT donor reconstruction.

Run this file with a fresh destination named arm. The previous experiments
remain unchanged. Both training and checkpoint replay use the generated copy.
"""

import shutil
import sys
from pathlib import Path

import torch
from torch import Tensor

REFERENCES = ("base", "control")
CANDIDATES = ("learn256", "graph256", "mask256")


def proxy_loss(
    similarity: Tensor, roots: Tensor, values: Tensor, rows: Tensor, hidden: Tensor
) -> Tensor:
    """Reconstruct the FIT query's 64 graph values with its 16 eligible donors.

    Reuse the graph's actual cosine scores, temperature and training mask.
    A query's value is a detached training target. All hidden rows including
    that query are excluded before ranking. Normalize by FIT signal power so
    predicting zero costs one on average over the FIT population.
    """
    assert values.shape == (1703, 64) and roots.shape == hidden.shape == (1703,)
    scores = similarity[roots[rows]].masked_fill(hidden[None], -torch.inf)
    logits, ids = scores.topk(16, dim=1)
    safe = hidden[rows].all() & torch.isfinite(logits).all() & ~hidden[ids].any()
    torch.ops.aten._assert_async.msg(safe, "Bad FIT donor mask")
    target = values.detach().float()
    estimate = ((logits / 0.18).softmax(-1)[..., None] * target[ids]).sum(1)
    return (estimate - target[rows]).square().mean() / target.square().mean().clamp_min(
        1e-12
    )


def prepare(out: Path) -> None:
    """Reuse the audited training and scoring code, checking each edit once."""
    src = Path(__file__).resolve().parent
    out.mkdir(parents=True)
    for pat in ("*.py", "trial/*.py", "mil_config.json"):
        for p in src.glob(pat):
            dest = out / p.relative_to(src)
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(p, dest)

    def change(module: str, before: str, after: str) -> None:
        file = out / (module + ".py")
        text = file.read_text()
        if text.count(before) != 1:
            raise ValueError((module, before))
        file.write_text(text.replace(before, after))

    # Only the annotation axis grows. Message values stay 64-dimensional.
    change("step_layers", "(ep.gene_count, 64)", "(ep.gene_count, f.shape[1])")
    change("step_layers", "[split][:, 64:]", "[split][:, f.shape[1]:]")
    change("raw_fit", '    "learn256",', '    "learn256", "graph256", "mask256",')
    change(
        "raw_fit",
        'DYNAMIC = ("graph64",)',
        'DYNAMIC = ("graph64", "graph256", "mask256")',
    )
    # The cutoff changes, while learning rates continue on the same 32-pass horizon.
    for token in ("epoch == 9", "epoch==9", "fixed_epoch_9"):
        change("final_fit", token, token.replace("9", "16"))
    change("raw_fit", "fixed_epoch_9", "fixed_epoch_16")
    change(
        "raw_fit",
        "    for p in (\n        runner,",
        '''    if arm == "mask256":
        substitute(t,"        total.backward()", """        from arm.wide import proxy_loss
        loss_proxy = proxy_loss(model.core.step_similarity,env.episodes.roots["fit"],
                                env.episodes.values,rows,hidden)
        total = total + 0.1 * loss_proxy
        parts = {**parts, "masked_proxy": loss_proxy}
        total.backward()""")
        hashes["wide"] = digest(Path(__file__).with_name("wide.py"))
    for p in (
        runner,''',
    )
    for name in ("raw_score", "final_score"):
        change(name, 'selected_epoch"] == 9', 'selected_epoch"] == 16')
        change(name, "fixed_epoch_9", "fixed_epoch_16")
        change(
            name,
            'ROOT = Path("raw")' if name == "raw_score" else 'ROOT = Path("final")',
            'ROOT = Path("wide")',
        )
    change(
        "raw_score",
        'SRC = ROOT / "work/sensitivity/independent"',
        'SRC = Path("raw/work/sensitivity/independent")',
    )
    change(
        "raw_score",
        'baseline["history"], strict=True',
        'baseline["history"], strict=False',
    )
    for file in out.rglob("*.py"):
        compile(file.read_text(), str(file), "exec")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
