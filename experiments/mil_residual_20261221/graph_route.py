"""Test whether the graph alone can deliver annotations to the MIL student.

Use graph64's full architecture, teacher and stochastic streams. Remove the
annotation coordinates and their noise from the direct student path while
leaving the protein interaction block intact. Both query and retrieval see
the same zeros. Similarity gradients still reach the annotation projection.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

from . import raw_fit
from .train import digest
from .trial.build import substitute

BASE = raw_fit.prepare
PATH = Path("raw/route")


def prepare(arm: str, folder: Path, source: Path) -> dict[str, str]:
    assert arm == "graph64"
    hashes = BASE(arm, folder, source)
    mil = folder / "lib/rico/domain/mil"
    # Compute similarities first, with the original mask and shared projection.
    for name in ("training", "inference"):
        p = mil / (name + ".py")
        src = p.read_text()
        count = 1 if name == "training" else 2
        assert src.count("steps.features(") == count
        src = src.replace("steps.features(", "graph_features(")
        p.write_text(
            src
            + """

def graph_features(model,env,split):
    values=steps.features(model,env,split)
    return torch.cat((torch.zeros_like(values[:,:64]), values[:,64:]),1)
"""
        )
        if name == "training":
            substitute(p, "noise_std * 0.6", "noise_std * 0.0")
        compile(p.read_text(), str(p), "exec")
        hashes[name] = digest(p)
    hashes["graph_route"] = digest(Path(__file__))
    return hashes


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        folder = PATH / "paired/libs/graph64"
        hashes = prepare("graph64", folder, Path("work/sensitivity/lib"))
        (folder / "patches.json").write_text(json.dumps(hashes))
    elif sys.argv[1] == "score":
        from . import raw_score

        with (
            patch.object(raw_score, "ROOT", PATH),
            patch.object(raw_score, "OUT", PATH / "paired"),
        ):
            raw_score.replay("graph64")
    else:
        with patch.object(raw_fit, "prepare", prepare):
            raw_fit.main()
