"""Replay the C budget, paired schedule and Pearson witnesses over frozen inputs."""

import hashlib
import json
import math
import os
import struct
import subprocess
from fractions import Fraction as F
from pathlib import Path
from typing import Any

import numpy as np

from confirm.pearson import SCALE, scores

LEAN = Path(__file__).resolve().parents[1] / "lean"
NAMES = (
    "head",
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
FILES = (
    "training.json",
    "init.json",
    "spec.json",
    "epochs.jsonl",
    "steps.jsonl",
    "predictions.npz",
)
TUNE = "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d"
BASELINE = "c898852a0d710ebfea4ca25072aa0809806fb4c245346a01977e0574773a14ef"
SOURCE = "f037203166784eeb141fa212a056dcb3038f75bf16d49d68fbf2e707cd0c8160"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lean(module: str, *args: Path | str) -> str:
    command = [
        "lake",
        "env",
        "lean",
        "-DwarningAsError=true",
        "--run",
        module + ".lean",
        *map(str, args),
    ]
    env = {
        k: v for k, v in os.environ.items() if k not in {"LEAN_PATH", "LEAN_SRC_PATH"}
    }
    env["ELAN_TOOLCHAIN"] = (LEAN / "lean-toolchain").read_text().strip()
    out = subprocess.run(
        command, cwd=LEAN, text=True, env=env, capture_output=True, timeout=480
    )
    if out.returncode:
        raise RuntimeError(module + " " + (out.stdout + out.stderr)[-900:])
    return out.stdout.strip()


def bits(x: float) -> int:
    encoded = struct.pack(">f", x)
    require(
        math.isfinite(x) and struct.unpack(">f", encoded)[0] == x and x >= 0, "binary32"
    )
    return struct.unpack(">I", encoded)[0]


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def manifest(path: Path) -> dict[str, str]:
    rows = [line.split("  ", 1) for line in path.read_text().splitlines()]
    entries = {k: v for v, k in rows}
    require(len(rows) == len(entries), "duplicate receipt")
    return entries


def lineage(root: Path) -> dict[str, Any]:
    require(
        digest(root / "U/receipt.sha") == BASELINE
        and digest(root / "continuous.sha") == SOURCE,
        "source",
    )
    source = manifest(root / "continuous.sha")
    meta: dict[str, Any] = {}
    for arm in ("U", "C"):
        base = root / arm
        hashes = manifest(base / "receipt.sha")
        for name in FILES:
            require(digest(base / name) == hashes[name], arm + "/" + name)
        tr = json.loads((base / "training.json").read_bytes())
        require(
            tr["deterministic_algorithms"]
            and not tr["HOLD_outcome_access"]
            and tr["seed"] == 123464
            and tr["selection"]["rule"] == "fixed_epoch_16",
            "training",
        )
        require(
            tr["completed_passes"] == tr["selected_epoch"] == len(tr["history"]) == 16
            and len(tr["teacher_history"]) == 41,
            "checkpoint",
        )
        spec = json.loads((base / "spec.json").read_bytes())
        meta[arm] = dict(spec=spec, training=tr, hashes=hashes)
    for k in (
        "seed",
        "prior",
        "config",
        "driver",
        "arm",
        "factor",
        "identity_width",
        "manifest",
    ):
        require(meta["U"]["spec"][k] == meta["C"]["spec"][k], k)
    for k in (
        "teacher_initial_sha256",
        "teacher_history",
        "initialization",
        "basis_sha256",
    ):
        require(meta["U"]["training"][k] == meta["C"]["training"][k], k)
    for k in ("hooks", "integrate", "continuous", "neighbors", "visible"):
        require(meta["C"]["spec"]["patches"][k] == source[f"placement/{k}.py"], k)
    for k in ("init.json", "initial.pt", "target.pt"):
        require(meta["U"]["hashes"][k] == meta["C"]["hashes"][k], k)
    for a, b in zip(
        meta["U"]["training"]["history"], meta["C"]["training"]["history"], strict=True
    ):
        require(
            all(
                a[k] == b[k]
                for k in ("epoch", "learning_rate_multiplier", "stream_sha256")
            ),
            "streams",
        )
    return {arm: entry["hashes"] for arm, entry in meta.items()}


def block_row(
    i: int, j: int, d: dict[str, Any], branch: dict[str, Any], key: str
) -> tuple[str, bool, F]:
    offer = F(branch["before"])
    r, g, z, w = d["ref"], d["post"], d["ref_post"], branch["weights"][key]
    rr, aa, ra = map(F, branch["moments"][key])
    tol = F(100001, 100000)
    require(
        rr > 0 and aa >= 0 and 16 * aa <= tol * rr and -8 * ra <= tol * rr,
        "delivered budget",
    )
    require(
        abs(float(rr) ** 0.5 - r) <= 1e-5 * r
        and abs(float(aa) ** 0.5 - w * g) <= 1e-5 * w * g,
        "delivery norms",
    )
    require(abs(float(ra) - r * g * z * w) <= 1e-5 * r * g * w, "delivery dot")
    require(
        F(w) <= offer and 4 * F(w) * F(g) <= F(r) and -8 * F(w) * F(g) * F(z) <= F(r),
        "coefficient",
    )
    reduced = 4 * offer * F(g) > F(r) or -8 * offer * F(g) * F(z) > F(r)
    data = (
        i,
        j,
        bits(r),
        bits(g),
        int(z < 0),
        bits(abs(z)),
        offer.numerator,
        offer.denominator,
        bits(w),
    )
    return " ".join(map(str, data)), reduced, F(w) * F(g) / F(r)


def certify_coefficients(lines: list[str], path: Path) -> None:
    """Translate numeric inputs to closed Lean terms without relying on the text parser."""
    source = (LEAN / "Route.lean").read_text().split("def main (args", 1)[0]
    require(
        len(lines) % 13 == 0
        and all(
            all(s.isascii() and s.isdecimal() for s in row.split(" ")) for row in lines
        ),
        "numeric input",
    )
    output = [source, "set_option maxHeartbeats 4000000"]
    for i in range(0, len(lines), 13):
        terms = [f"(Route.numeric {j} {lines[j]}).isSome" for j in range(i, i + 13)]
        output.append(
            f"theorem step{i // 13 + 45} : ({' && '.join(terms)}) = true := by decide +kernel"
        )
    path.write_text("\n".join(output) + "\n")
    env = dict(os.environ, ELAN_TOOLCHAIN=(LEAN / "lean-toolchain").read_text().strip())
    result = subprocess.run(
        ["lean", "-DwarningAsError=true", str(path)],
        cwd=LEAN,
        env=env,
        text=True,
        capture_output=True,
        timeout=420,
    )
    if result.returncode:
        raise RuntimeError(
            "coefficient proof failed " + (result.stdout + result.stderr)[:800]
        )


def route(rows: list[dict[str, Any]], dest: Path) -> dict[str, Any]:
    lines = []
    floors = []
    cut = fifth = zero = full = partial = 0
    largest = F(0)
    for i, row in enumerate(rows[44:], 45):
        v = row["visible"]
        require(
            v["donors"] == 1362
            and v["masked_max"] == 0
            and 0 < v["min_support"] <= 96
            and 0 < v["mass"] <= 1.000001
            and 0 < v["retained"] <= 96 * row["n"]
            and row["blocks"]["head"]["post"] > 0,
            "mask or head",
        )
        branch = row["branches"]["post"]
        stats = row["blocks"]
        require(
            row["step"] == i and row["roots"] == row["n"] and tuple(stats) == NAMES,
            "block order",
        )
        require(
            branch["policy"] == "continuous"
            and branch["delivered"]
            == sum(d["reached"]["post"] for d in stats.values()),
            "gradient coverage",
        )
        require(
            branch["weight"] == max(branch["weights"].values())
            and set(branch["weights"]) == set(branch["moments"]) == set(stats),
            "coverage",
        )
        limit = min(
            [1.0] + [0.25 * d["ref"] / (d["post"] + 1e-12) for d in stats.values()]
        )
        require(branch["before"] == limit * min(1.0, (i - 44) / 14), "ramp and cap")
        reduced = []
        for j, (key, d) in enumerate(stats.items()):
            line, flag, ratio = block_row(i, j, d, branch, key)
            largest = max(largest, ratio)
            lines.append(line)
            zero += int(branch["weights"][key] == 0)
            if flag:
                reduced.append(key)
        require(branch["reduced"] == reduced, "reductions")
        num = sum(
            ((F(branch["weights"][k]) * F(d["post"])) ** 2 for k, d in stats.items()),
            F(0),
        )
        denom = sum((F(d["ref"]) ** 2 for d in stats.values()), F(0))
        floors.append(math.isqrt(int(10**18 * num / denom)))
        cut += len(reduced)
        if 57 <= i <= 70:
            fifth += len(reduced)
            full += int(branch["weight"] == 0)
            partial += int(bool(reduced) and branch["weight"] > 0)
    dest.write_text("\n".join(lines) + "\n")
    certify_coefficients(lines, dest.with_name("Coefficients.lean"))
    path = dest.with_name("floors.txt")
    path.write_text("".join(f"{v}\n" for v in floors))
    all_steps = sum(floors)
    fifth_total = sum(floors[12:26])
    require(
        lean("Route", dest, path) == f"{cut} {fifth} {zero} {all_steps} {fifth_total}",
        "Lean allocation counts",
    )
    return dict(
        attenuated=cut,
        epoch5_blocks=fifth,
        zeros=zero,
        epoch5_veto=full,
        epoch5_partial=partial,
        max_ratio=str(largest),
        floors=all_steps,
        epoch5_floors=fifth_total,
    )


def trace(root: Path, dest: Path) -> dict[str, Any]:
    left, right = root / "U/steps.jsonl", root / "C/steps.jsonl"
    u, c = read_rows(left), read_rows(right)
    require(len(u) == len(c) == 224, "steps")
    for i, (a, b) in enumerate(zip(u, c, strict=True), 1):
        require(
            i == a["step"] == b["step"]
            and all(
                a[k] == b[k]
                for k in ("n", "rows", "hidden", "noise", "rng", "rng_end", "lr")
            ),
            "pair",
        )
        require(
            a["hidden_retrieval_max"] == b["hidden_retrieval_max"] == 0,
            "hidden retrieval",
        )
        require(
            i > 44
            or all(
                a[k] == b[k] for k in ("total", "delta", "losses", "preclip", "clip")
            ),
            "base update",
        )
        require(
            all(
                math.isfinite(z)
                for z in [
                    b["preclip"],
                    b["total"],
                    *b["delta"].values(),
                    *b["losses"].values(),
                ]
            ),
            "nonfinite",
        )
    require(all(u[0][k] == c[0][k] for k in ("gradient", "updated")), "initial update")
    v = json.loads(lean("Trace", "C", left, right))
    require(v["steps"] == 224 and not v["pause"], "Lean pause")
    require(
        v["opposed"] == sum(s["blocks"]["head"]["ref_post"] < 0 for s in c[44:])
        and v["strong"] == sum(s["blocks"]["head"]["ref_post"] < -0.5 for s in c[44:])
        and v["retained"] == sum(s["visible"]["retained"] for s in c[44:]),
        "Lean head and mask trace",
    )
    result = route(c, dest)
    require(v["counts"] == [result["epoch5_veto"]], "Lean veto")
    return result


def gates(root: Path) -> None:
    a, b = [read_rows(root / k / "epochs.jsonl") for k in ("U", "C")]
    require(len(a) == len(b) == 16, "epochs")
    u, c = [read_rows(root / k / "steps.jsonl") for k in ("U", "C")]
    last_clip = last_cos = False
    for i, (left, right) in enumerate(zip(a, b, strict=True)):
        require(
            left["epoch"] == right["epoch"] == i + 1
            and left["keys"] == right["keys"]
            and left["draws"] == right["draws"],
            "teacher draws",
        )
        off = right["unmasked"]["cos"] > 0.98
        excessive = (
            sum(s["clip"] < 1 for s in c[14 * i : 14 * i + 14])
            > 7
            >= sum(s["clip"] < 1 for s in u[14 * i : 14 * i + 14])
        )
        require(
            not ((excessive and last_clip) or (off and last_cos)), "engineering alarm"
        )
        last_clip, last_cos = excessive, off


def score(root: Path, arm: str, folder: Path) -> list[int]:
    require(digest(root / "tune.npz") == TUNE, "TUNE source")
    with np.load(root / arm / "predictions.npz") as p, np.load(root / "tune.npz") as t:
        order = p["tune_names"].tolist()
        names = t["perts"].tolist()
        require(
            len(set(names)) == len(names) == len(order) == 82
            and set(order) == set(names),
            "TUNE alignment",
        )
        x, y = p["tune"][[order.index(g) for g in names]], t["historical"]
    require(
        all(a.shape == (82, 5000) and a.dtype == np.dtype("<f4") for a in (x, y)),
        "TUNE shape",
    )
    raw = np.stack([x, y]).tobytes()
    values = scores(raw)
    binary, witness = folder / (arm + ".bin"), folder / (arm + ".txt")
    binary.write_bytes(raw)
    witness.write_text("".join(f"{v}\n" for v in values))
    require(int(lean("Pearson", binary, witness)) == sum(values), "Pearson witness")
    a, b = x.astype(float), y.astype(float)
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    z = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    np.testing.assert_allclose(z, np.asarray(values) / SCALE, atol=1.01e-12, rtol=0)
    require(
        abs(float(z.mean()) - read_rows(root / arm / "epochs.jsonl")[-1]["adjusted"])
        < 1e-11,
        "checkpoint replay",
    )
    return values


def counters(root: Path, hashes: dict[str, Any]) -> int:
    rows = []
    for arm in ("U", "C"):
        state = json.loads((root / arm / "checkpoint.json").read_bytes())
        require(
            state["checker"] == digest(Path(__file__).with_name("checkpoint.py"))
            and state["receipt"] == digest(root / arm / "receipt.sha"),
            "checkpoint audit",
        )
        require(
            state["states"] == 196
            and state["learning_rates"]
            == read_rows(root / arm / "steps.jsonl")[-1]["lr"],
            "final state",
        )
        for tag, file in (
            ("predictions", "predictions.npz"),
            ("snapshot", "training_snapshot.pt"),
            ("model", "model.pt"),
        ):
            require(state[tag] == hashes[arm][file], tag)
        ordered: list[int] = []
        for key, n in (
            ("optimizer", 175),
            ("gain_optimizer", 1),
            ("teacher_optimizer", 27),
        ):
            group = state["counters"][key]
            require(len(group) == n, key)
            ordered.extend(group)
        rows.append(" ".join(map(str, ordered)))
    path = root / "counters.txt"
    path.write_text("\n".join(rows) + "\n")
    checked = int(lean("Optimizer", path))
    require(checked == 406, "optimizer clocks")
    return checked
