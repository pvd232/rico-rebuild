"""Compile the pinned observations to exact integer certificates for Lean."""

import hashlib
import json
from fractions import Fraction as F
from math import isqrt, lcm
from pathlib import Path
from typing import Any

PIN = "84403dbbcda811f2ca679fa2f0e392df978f6c5cccafc4a1b1c84c7f40d63e6e"
SCALE = 10**24
PREC = 10**9
POLICIES = ("global", "local", "binary", "continuous")
NAMES = (
    "W",
    "body",
    "query_projection",
    "graph_input",
    "text_projection",
    "layers.0",
    "context.0",
    "layers.1",
    "context.1",
    "region_encoder",
    "occupancy_encoder",
    "cis_encoder",
)


def scaled(x: F) -> int:
    q = x * SCALE
    if int(q) != q:
        raise ValueError("lossy decimal conversion")
    return int(q)


def bounds(r: list[F], g: list[F], c: F, w: list[F]) -> int:
    squared = sum(((x * c * y) ** 2 for x, y in zip(g, w, strict=True)), F(0)) / sum(
        (x * x for x in r), F(0)
    )
    return isqrt(int(squared * PREC * PREC))


def batch(row: dict[str, Any]) -> tuple[str, list[int], dict[str, Any]]:
    b = row["blocks"]
    step = row["step"]
    if tuple(b) != NAMES or row["hidden_retrieval_max"] != 0 or row["roots"] != 1703:
        raise ValueError("incorrect coverage")
    r, g, z = [[F(q[k]) for q in b.values()] for k in ("ref", "post", "ref_post")]
    post = row["branches"]["post"]
    c = F(post["before"])
    limit = min(
        [F(1)] + [x / (4 * (y + F(1, 10**12))) for x, y in zip(r, g, strict=True)]
    ) * min(F(1), F(step - 44, 14))
    if abs(c - limit) > F(1, 10**14) * limit:
        raise ValueError("pre-veto coefficient differs from original budget")
    reject = [i for i, v in enumerate(z) if v < F(-1, 2)]
    if post["veto"] != ["conflict " + NAMES[i] for i in reject] or post["weight"] != (
        0 if reject else c
    ):
        raise ValueError("legacy decision mismatch")
    w = [
        min(F(1), x / (-8 * y * c * v)) if v < 0 else F(1)
        for x, y, v in zip(r, g, z, strict=True)
    ]
    den = lcm(*(x.denominator for x in w))
    keep = (
        [F(not reject)] * 12,
        [F(i not in reject) for i in range(12)],
        [F(x == 1) for x in w],
        w,
    )
    lo = [bounds(r, g, c, mask) for mask in keep]
    blocks = [
        f"⟨{scaled(x)},{scaled(y)},{str(v < 0).lower()},{scaled(abs(v))},{int(t * den)}⟩"
        for x, y, v, t in zip(r, g, z, w, strict=True)
    ]
    lean = f"⟨{step},{scaled(c)},{den},[{','.join(blocks)}],{lo},{str(bool(reject)).lower()}⟩"
    cut = {k: str(x) for k, x in zip(NAMES, w, strict=True) if x < 1}
    return (
        lean,
        lo + [int(bool(reject)), len(reject), len(cut), int(not cut)],
        dict(step=step, weights=cut, floors=lo),
    )


def render(
    raw: bytes, source: str
) -> tuple[str, dict[str, list[int]], list[dict[str, Any]]]:
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("unexpected pilot")
    rows = [json.loads(x, parse_float=F) for x in raw.splitlines()]
    if [r["step"] for r in rows] != list(range(1, 71)):
        raise ValueError("incorrect step order")
    results = [batch(r) for r in rows[44:]]
    lines = [
        source,
        "open Cert",
        "set_option maxHeartbeats 4000000",
        "set_option maxRecDepth 8192",
    ]
    for i, (data, _, _) in enumerate(results, 45):
        lines.extend(
            [
                f"def b{i} : Batch := {data}",
                f"theorem valid{i} : valid b{i} = true := by decide +kernel",
            ]
        )
    totals = {}
    for name, start in (("epoch5", 57), ("all26", 45)):
        xs = ",".join(f"b{i}" for i in range(start, 71))
        values = [
            sum(x) for x in zip(*(q[1] for q in results[start - 45 :]), strict=True)
        ]
        totals[name] = values
        lines.extend(
            [
                f"theorem {name} : total [{xs}] = {values} := by decide +kernel",
                f"#print axioms {name}",
            ]
        )
    return "\n".join(lines) + "\n", totals, [r[2] for r in results]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    text, summaries, detail = render(
        (root / "C-steps.jsonl").read_bytes(),
        (root / "lean/Certificate.lean").read_text(),
    )
    (root / "lean/Instances.lean").write_text(text)
    print(summaries)
    print(
        [
            (x["step"], {k: round(float(F(v)), 5) for k, v in x["weights"].items()})
            for x in detail[12:]
        ]
    )
