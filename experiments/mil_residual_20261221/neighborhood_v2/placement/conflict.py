"""Measure a block-local veto on logged gradients at the original pilot weights."""

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any


def measure(row: dict[str, Any]) -> dict[str, Any]:
    blocks = row["blocks"]
    decision = row["branches"]["post"]
    assert all(d["post"] > 0 and d["ref"] > 0 for d in blocks.values())
    excluded = [k for k, d in blocks.items() if d["ref_post"] < -0.5]
    assert {"conflict " + k for k in excluded} == set(decision["veto"])
    ref2 = sum(d["ref"] ** 2 for d in blocks.values())
    g2 = sum(d["post"] ** 2 for d in blocks.values())
    live = sum(d["post"] ** 2 for k, d in blocks.items() if k not in excluded)
    dot = sum(d["ref"] * d["post"] * d["ref_post"] for d in blocks.values())
    c = decision["before"]
    assert all(d["post"] * c <= 0.250001 * d["ref"] for d in blocks.values())
    return dict(
        step=row["step"],
        excluded=excluded,
        cos=dot / math.sqrt(ref2 * g2),
        retained_squared_fraction=live / g2,
        original=decision["weight"] * math.sqrt(g2 / ref2),
        local=c * math.sqrt(live / ref2),
        would_reach_both_layers=not set(excluded).intersection(
            ["layers.0", "layers.1"]
        ),
        ref_fraction_veto=sum(blocks[k]["ref"] ** 2 for k in excluded) / ref2,
    )


def summarize(path: Path) -> dict[str, Any]:
    steps = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [measure(x) for x in steps[56:70]]
    assert [r["step"] for r in rows] == list(range(57, 71))
    vetoed = [r for r in rows if r["excluded"]]
    if not vetoed:
        raise ValueError("No vetoes to audit")
    out = dict(
        n=len(rows),
        vetoed=len(vetoed),
        positive_pooled_cosines=sum(x["cos"] > 0 for x in vetoed),
        median_pooled_cosine=statistics.median(x["cos"] for x in vetoed),
        median_retained_energy=statistics.median(
            x["retained_squared_fraction"] for x in vetoed
        ),
        both_layers=sum(x["would_reach_both_layers"] for x in rows),
        original_mean=statistics.mean(x["original"] for x in rows),
        local_mean=statistics.mean(x["local"] for x in rows),
        local_steps=sum(x["local"] > 0 for x in rows),
    )
    return dict(summary=out, by_step=rows)


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, allow_nan=False))
