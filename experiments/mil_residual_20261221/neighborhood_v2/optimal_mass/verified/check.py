"""Replay both Lean projects and expose only observations bound to the input archive."""

import hashlib
import io
import json
import os
import subprocess
import tarfile
from fractions import Fraction
from pathlib import Path
from typing import Any

from viper.config import BuildConfig
from viper.stages import StageContext, build

from verified.measure import bounded_rate
from verified.replay import POLICIES, PREC, render

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "C-steps.jsonl",
    "verified/__init__.py",
    "verified/check.py",
    "verified/measure.py",
    "verified/replay.py",
    "verified/readout.py",
    "verified/run.py",
    "lean/Certificate.lean",
    "lean/Instances.lean",
    "lean/Mass.lean",
    "theory/GradientMass.lean",
    *(
        f"{d}/{f}"
        for d in ("lean", "theory")
        for f in ("lean-toolchain", "lake-manifest.json", "lakefile.toml")
    ),
)


def validate(data: bytes) -> None:
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        if tar.getnames() != list(FILES):
            raise ValueError("Unexpected inputs")
        for name in FILES:
            file = tar.extractfile(name)
            if file is None or file.read() != (ROOT / name).read_bytes():
                raise ValueError(name)


def verify(project: str, source: str, proofs: list[str]) -> str:
    path = ROOT / project
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("LEAN_PATH", "LEAN_SRC_PATH", "ELAN_TOOLCHAIN")
    }
    env["ELAN_TOOLCHAIN"] = (path / "lean-toolchain").read_text().strip()

    def run(*args: str) -> str:
        out = subprocess.run(
            args, cwd=path, env=env, text=True, capture_output=True, timeout=420
        )
        if out.returncode:
            raise RuntimeError((out.stdout + out.stderr)[-1600:])
        return out.stdout

    version = run("lean", "--version")
    result = run("lake", "env", "lean", "-DwarningAsError=true", source)
    for key in proofs:
        matches = [
            line
            for line in result.splitlines()
            if line.startswith("'" + key + "' depends on axioms: [")
        ]
        if len(matches) != 1 or not set(
            matches[0].split("[")[1][:-1].split(", ")
        ).issubset({"propext", "Classical.choice", "Quot.sound"}):
            raise ValueError((key, result))
    return version + result


def measures(
    context: StageContext[BuildConfig], values: list[int], n: int
) -> dict[str, Any]:
    results = {}

    def record(name: str, x: int, y: int) -> None:
        m = context.evaluate(bounded_rate, x, y)
        actual = m.exact("value")
        if actual != Fraction(x, y):
            raise ValueError("metric mismatch")
        results[name] = dict(exact=str(actual), digest=m.ref.digest)

    for key, units in zip(POLICIES, values[:4], strict=True):
        record(key + "_lower", units, n * PREC)
        record(key + "_upper", (units + n), n * PREC)
    record("global_veto_rate", values[4], n)
    record("local_veto_rate", values[5], 12 * n)
    record("attenuated_block_rate", values[6], 12 * n)
    record("full_offer_batch_rate", values[7], n)
    return results


@build(config=BuildConfig)
def audit(context: StageContext[BuildConfig]) -> None:
    data = context.input_file("archive").read_bytes()
    validate(data)
    text, totals, detail = render(
        (ROOT / "C-steps.jsonl").read_bytes(),
        (ROOT / "lean/Certificate.lean").read_text(),
    )
    if text != (ROOT / "lean/Instances.lean").read_text():
        raise ValueError("Certificate differs from observations")
    theory = verify(
        "theory",
        "GradientMass.lean",
        [
            "GradientMass." + name
            for name in (
                "safe_iff",
                "best_safe",
                "best_capped",
                "base_bound",
                "cutoff_sufficient",
                "at_least_half",
                "binary_optimal",
                "optimal_sum",
            )
        ],
    )
    cert = verify("lean", "Instances.lean", ["epoch5", "all26"])
    validate(data)
    metrics = {
        k: measures(context, totals[k], n) for k, n in (("epoch5", 14), ("all26", 26))
    }
    summary = dict(
        archive=hashlib.sha256(data).hexdigest(),
        theory=theory,
        certificate=cert,
        totals=totals,
        metrics=metrics,
        steps=detail,
    )
    context.outputs["source"].write_bytes(data)
    context.outputs["summary"].write_text(json.dumps(summary, indent=2) + "\n")
