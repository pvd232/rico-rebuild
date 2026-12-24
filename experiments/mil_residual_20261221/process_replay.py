"""Test a bounded process logit inside the trained MIL graph.

Run as arm.process_replay in the generated wide scoring package. Import the
saved mask256 library first. Run from the same workspace as the wide replay.
The ordinary replay verifies the saved TUNE predictions before each intervention.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from rico.domain.mil.programs import ProcessProgramEncoder

from . import raw_score
from .trial.build import substitute


def process_scores(
    roots: dict[str, Tensor], count: int, device: torch.device
) -> Tensor:
    """Assign prior-only membership features to perturbation roots, zero elsewhere."""
    data = torch.load(
        "raw/work/sensitivity/independent/response_data.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )["data"]
    graph = {k: np.asarray(v) for k, v in data["mechanism_graph"].items()}
    activity = ProcessProgramEncoder(graph, torch.zeros(5000, 128))
    rows = torch.cat([data["split_rows"][s] for s in ("fit", "tune", "hold")])
    assert torch.equal(rows, torch.arange(2057))
    p = torch.cat([activity.activities(q) for q in rows.split(64)]).to(device)
    ids = torch.cat([roots[k] for k in ("fit", "tune", "hold")])
    assert len(ids.unique()) == len(p)
    return p.new_zeros(count, 1703).index_copy_(0, ids, p @ p[:1703].T)


def run() -> None:
    """Generate a private copy of the scorer that adds just one sensitivity test."""
    dest = Path("wide/process_replay")
    dest.mkdir(exist_ok=False)
    (dest / "libs").symlink_to(
        Path("wide/paired/libs").resolve(), target_is_directory=True
    )
    source = Path(raw_score.__file__)
    file = source.with_name("process_scorer.py")
    file.write_text(source.read_text())
    substitute(file, 'OUT = ROOT / "paired"', 'OUT = ROOT / "process_replay"')
    substitute(
        file,
        '            sim = getattr(model.core, "step_similarity")',
        """            from arm.process_replay import process_scores
            from arm import step_layers
            ep=env.episodes
            similarity=process_scores(ep.roots,ep.gene_count,ep.values.device)
            original=step_layers.reweight
            calls=[]
            def rerank(ep,pack,roots,hidden,logits,indices):
                assert hidden is None
                extra=similarity.gather(1,indices)
                calls.append(extra.abs().max())
                return original(ep,pack,roots,hidden,logits + 0.18*extra,indices)
            with patch.object(step_layers,"reweight",rerank):
                sensitivity("bounded")
            assert calls and torch.stack(calls).max()>0
            sim = getattr(model.core, "step_similarity")""",
    )
    scorer = import_module("arm.process_scorer")
    scorer.replay("mask256")


if __name__ == "__main__":
    run()
