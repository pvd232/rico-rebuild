"""Accept paired TUNE claims only after lineage, gate and Lean replay."""

import hashlib
import io
import json
import tarfile
import tempfile
from fractions import Fraction as F
from pathlib import Path
from typing import Any

from viper.config import BuildConfig
from viper.ontology import Result
from viper.stages import StageContext, build

from confirm.donors import donors
from confirm.metrics import (
    attenuation_rate,
    clock_agreement,
    donor_summary,
    gradient_slack,
    mean_pearson,
    norm_bound,
    paired_change,
    suppression_rate,
    winning_fraction,
)
from confirm.pearson import SCALE
from confirm.validation import (
    FILES,
    counters,
    digest,
    gates,
    lineage,
    require,
    score,
    trace,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "do.sh",
    "lean/Neighborhood.lean",
    "lean/Pearson.lean",
    "lean/Trace.lean",
    "lean/Donor.lean",
    "lean/Route.lean",
    "lean/Optimizer.lean",
    "lean/lakefile.toml",
    "lean/lean-toolchain",
    "lean/lake-manifest.json",
    *(
        f"confirm/{m}.py"
        for m in (
            "__init__",
            "metrics",
            "donors",
            "pearson",
            "validation",
            "assessment",
            "checkpoint",
            "readout",
            "run",
        )
    ),
)
DATA = (
    "tune.npz",
    "continuous.sha",
    "worker.json",
    "prior.npz",
    "probe.py",
    "probe.sh",
    "probe.sha",
    "probe_U.npz",
    "probe_P.npz",
    "probe_C.npz",
    "donor.sha",
    "donor_U.npz",
    "donor_C.npz",
    *(
        f"{k}/{n}"
        for k in ("U", "C")
        for n in (*FILES, "receipt.sha", "checkpoint.json")
    ),
)


def bind(raw: bytes, temp: Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        names = list(SOURCES) + ["inputs/" + n for n in DATA]
        require(archive.getnames() == names, "unexpected files")
        for name in names:
            f = archive.extractfile(name)
            if f is None:
                raise ValueError(name)
            data = f.read()
            if name in SOURCES:
                require(data == (ROOT / name).read_bytes(), name)
            else:
                dst = temp / name.removeprefix("inputs/")
                dst.parent.mkdir(exist_ok=True, parents=True)
                dst.write_bytes(data)


def evaluate(
    context: StageContext[BuildConfig],
    counts: dict[str, Any],
    u: list[int],
    c: list[int],
) -> dict[str, Any]:
    results: dict[str, Any] = {}

    def record(name: str, m: Result, expected: F) -> None:
        require(m.status == "certified" and m.exact("value") == expected, name)
        results[name] = dict(exact=str(expected), digest=m.ref.digest)

    mu = context.evaluate(mean_pearson, sum(u), 82 * SCALE, require_certified=True)
    mc = context.evaluate(mean_pearson, sum(c), 82 * SCALE, require_certified=True)
    record("U", mu, F(sum(u), 82 * SCALE))
    record("C", mc, F(sum(c), 82 * SCALE))
    delta = context.evaluate(
        paired_change, mc.field("value"), mu.field("value"), require_certified=True
    )
    record("C_minus_U", delta, F(sum(c) - sum(u), 82 * SCALE))
    wins = sum(b > a for a, b in zip(u, c, strict=True))
    record(
        "wins",
        context.evaluate(winning_fraction, wins, 82, require_certified=True),
        F(wins, 82),
    )
    for name, n, den in (
        ("attenuated", counts["attenuated"], 2340),
        ("epoch5_blocks", counts["epoch5_blocks"], 182),
        ("epoch5_partial", counts["epoch5_partial"], 14),
    ):
        record(
            name,
            context.evaluate(attenuation_rate, n, den, require_certified=True),
            F(n, den),
        )
    n = counts["epoch5_veto"]
    record(
        "epoch5_veto",
        context.evaluate(suppression_rate, n, 14, require_certified=True),
        F(n, 14),
    )
    peak = F(counts["max_ratio"])
    record(
        "minimum_normalized_slack",
        context.evaluate(gradient_slack, 1, peak, 0, require_certified=True),
        1 - 4 * peak,
    )
    for key, n in (("floors", 180), ("epoch5_floors", 14)):
        for side, v in (("lower", counts[key]), ("upper", counts[key] + n)):
            den = n * 10**9
            record(
                key + "_" + side,
                context.evaluate(norm_bound, v, den, require_certified=True),
                F(v, den),
            )
    record(
        "optimizer_counters",
        context.evaluate(
            clock_agreement,
            counts["clocks"],
            406,
            require_certified=True,
        ),
        F(1),
    )
    for name, (num, den) in counts["donor"].items():
        record(
            name,
            context.evaluate(donor_summary, num, den, require_certified=True),
            F(num, den),
        )
    return results


@build(config=BuildConfig)
def assess(context: StageContext[BuildConfig]) -> None:
    src = context.input_file("archive")
    raw = src.read_bytes()
    with tempfile.TemporaryDirectory() as d:
        root = Path(d).resolve()
        bind(raw, root)
        worker = json.loads((root / "worker.json").read_bytes())
        require(
            worker["seed"] == 123464
            and worker["source"] == "22775c38676961fc88e0d76cca2ace92f4ef5b61"
            and worker["hold_outcome_access"] is False,
            "worker",
        )
        lineage_hashes = lineage(root)
        gates(root)
        counts = trace(root, root / "coefficients.txt")
        u, c = [score(root, arm, root) for arm in ("U", "C")]
        counts["clocks"] = counters(root, lineage_hashes)
        counts["donor"] = donors(root)
        diff = [b - a for a, b in zip(u, c, strict=True)]
        counts["donor"]["mean_absolute_change"] = [sum(map(abs, diff)), 82 * SCALE]
        counts["donor"]["paired_mean_variance"] = [
            82 * sum(d * d for d in diff) - sum(diff) ** 2,
            82**2 * 81 * SCALE**2,
        ]
        result = evaluate(context, counts, u, c)
        bind(raw, root)
        summary = dict(
            archive=hashlib.sha256(raw).hexdigest(),
            worker=worker,
            endpoint="epoch 16 adjusted TUNE",
            checkers={k: digest(ROOT / k) for k in SOURCES if k.endswith(".lean")},
            hashes=lineage_hashes,
            coefficients=digest(root / "Coefficients.lean"),
            counts=counts,
            metrics=result,
            queries={"U": u, "C": c},
            scale=SCALE,
        )
        context.outputs["summary"].write_text(json.dumps(summary, indent=2) + "\n")
        context.outputs["evidence"].write_bytes(raw)
        context.outputs["proof"].write_bytes((root / "Coefficients.lean").read_bytes())
