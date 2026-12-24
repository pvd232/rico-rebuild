"""Verify completed cell-budget probes and independent redraws against frozen targets."""

import hashlib
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from viper import api, artifact, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

from score_cells import REFS, SEEDS, compare, unit

BUDGET_RUN = "01MAH946GM5Y6S4GWZ2RH0A07Y"
MODES = ("original", "mean", "gauss")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_rows(
    a: np.lib.npyio.NpzFile,
    previous: set[int],
    n: int,
    cap: int,
    policy: str,
    budget: int,
) -> set[int]:
    selected = set(a["selected"].tolist())
    c = a["counts"]
    if len(selected) != n or not previous < selected:
        raise ValueError("Breadth sets must be nested")
    if len(np.unique(a["rows"])) != c.sum() or len(c) != n:
        raise ValueError("Cell count mismatch")
    if policy == "balanced" and c.sum() != budget:
        raise ValueError("Total budget mismatch")
    if policy == "capped" and c.max() > cap:
        raise ValueError("Cell cap exceeded")
    return selected


def budget_arrays(
    raw: bytes, spec: dict[str, Any]
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    scores = {}
    counts = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as z:

        def get(name: str) -> bytes:
            f = z.extractfile("budget_output/" + name)
            if f is None:
                raise ValueError(name)
            return f.read()

        receipt = json.loads(get("receipt.json"))
        if receipt["code"] != spec["key"] or len(receipt["files"]) != 37:
            raise ValueError("Budget submission or artifact count mismatch")
        for file, sha in receipt["files"].items():
            if digest(get(file)) != sha:
                raise ValueError(file)
        with np.load(io.BytesIO(get("axes.npz"))) as axes:
            names = axes["names"]
            scores["genes"] = axes["genes"]
            scores["tune"] = names[1703:1785]
            scores["hold"] = names[1785:]
        for seed in spec["seeds"]:
            for policy in ("balanced", "capped"):
                previous: set[int] = set()
                for n, cap in spec["grid"]:
                    key = f"{seed}_{n}_{policy}"
                    with np.load(io.BytesIO(get(key + ".npz"))) as a:
                        previous = check_rows(
                            a, previous, n, cap, policy, spec["budget"]
                        )
                        c = a["counts"]
                        counts[key] = [int(c.sum()), int(c.min()), int(c.max())]
                        for model in ("mil", "ridge", "knn"):
                            scores[f"{model}_{policy}_{n}_{seed}"] = a[model]
    return scores, dict(receipt=receipt, counts=counts, dispatch=BUDGET_RUN)


def redraw_arrays(raw: bytes) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    scores: dict[str, np.ndarray] = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        ledger = json.loads(z.read("ledger.json"))
        for name, record in ledger.items():
            data = z.read(name)
            if digest(data) != record["files"]["predictions.npz"]:
                raise ValueError(name)
            with np.load(io.BytesIO(data)) as a:
                for split in ("tune", "hold"):
                    np.testing.assert_array_equal(
                        scores.setdefault(split, a[split + "_names"]),
                        a[split + "_names"],
                    )
                scores[name] = np.concatenate([a["tune"], a["hold"]])
    return scores, dict(fits=ledger)


def describe(values: dict[str, np.ndarray], n: int, budget: bool) -> dict[str, Any]:
    index = np.random.default_rng(1221).integers(0, n, (20000, n))
    summary = {}
    if budget:
        for mode in ("mil", "ridge", "knn"):
            for policy in ("balanced", "capped"):
                x = {
                    size: np.stack(
                        [
                            values[f"{mode}_{policy}_{size}_{s}"]
                            for s in (1223, 1224, 1225)
                        ]
                    )
                    for size in (425, 850, 1700)
                }
                summary[f"{mode}_{policy}"] = dict(
                    means={str(k): v.mean() for k, v in x.items()},
                    broad_minus_deep=compare(x[1700] - x[425], index),
                    broad_minus_middle=compare(x[1700] - x[850], index),
                )
    else:
        for draw in (1224, 1225, "both"):
            draws = (1224, 1225) if draw == "both" else (draw,)
            x = {
                mode: np.stack(
                    [values[f"{d}_{mode}_{s}"] for d in draws for s in SEEDS]
                )
                for mode in MODES
            }
            summary[str(draw)] = dict(
                means={k: v.mean() for k, v in x.items()},
                original_minus_mean=compare(x["original"] - x["mean"], index),
                original_minus_gauss=compare(x["original"] - x["gauss"], index),
                gauss_minus_mean=compare(x["gauss"] - x["mean"], index),
            )
    return summary


@build(config=BuildConfig)
def evaluate(context: StageContext[BuildConfig]) -> None:
    raw = context.input_file("predictions").read_bytes()
    spec = json.loads(context.input_file("spec").read_bytes())
    budget = spec["kind"] == "budget"
    if digest(raw) != spec["sha256"]:
        raise ValueError("Prediction hash mismatch")
    arrays, meta = budget_arrays(raw, spec) if budget else redraw_arrays(raw)
    names = {k: arrays.pop(k) for k in REFS}
    genes = arrays.pop("genes", None)
    result = {}
    values = {}
    for split, sha in REFS.items():
        payload = context.input_file(split).read_bytes()
        if digest(payload) != sha:
            raise ValueError(split)
        with np.load(io.BytesIO(payload)) as a:
            if split == "hold" and genes is not None:
                np.testing.assert_array_equal(a["genes"], genes)
            ids = a["perts"].tolist()
            if set(ids) != set(names[split].tolist()):
                raise ValueError("Axis mismatch")
            truth = unit(a["historical"][[ids.index(i) for i in names[split]]])
        sl = slice(0, 82) if split == "tune" else slice(82, 354)
        corr = {k: (unit(v[sl]) * truth).sum(1) for k, v in arrays.items()}
        result[split] = describe(corr, len(ids), budget)
        values.update({f"{split}_{k}": v.tolist() for k, v in corr.items()})
    context.outputs["report"].write_text(
        json.dumps(dict(scores=result, meta=meta, spec=spec), allow_nan=False)
    )
    context.outputs["correlations"].write_text(
        json.dumps(
            dict(names={k: v.tolist() for k, v in names.items()}, values=values),
            allow_nan=False,
        )
    )


def redraw(path: Path) -> None:
    ledger = {}
    with zipfile.ZipFile(path, "w") as z:
        for parent in sorted(Path("verified").glob("*.json")):
            data = json.loads(
                artifact(
                    parent.stem, "ledger", stage="rico_cell_information"
                ).read_bytes()
            )
            for name, record in data["fits"].items():
                if not record["condition"].startswith(
                    ("run_P_32_1224_", "run_P_32_1225_")
                ):
                    continue
                key = record["condition"][9:-2] + "_" + str(record["seed"])
                if key in ledger:
                    raise ValueError(key)
                ledger[key] = dict(record, parent=parent.stem)
                z.writestr(
                    zipfile.ZipInfo(key),
                    (Path("../artifacts") / name / "predictions.npz").read_bytes(),
                )
        for d in (1224, 1225):
            for s in SEEDS:
                manifests = {
                    ledger[f"{d}_{mode}_{s}"]["input_manifest"] for mode in MODES
                }
                if len(manifests) != 1:
                    raise ValueError(f"Pairing mismatch: {d} {s}")
        z.writestr(zipfile.ZipInfo("ledger.json"), json.dumps(ledger))


def main(kind: str) -> None:
    path = Path(f"inputs/{kind}.bin")
    specfile = path.with_suffix(".json")
    if kind == "budget":
        spec: dict[str, Any] = json.loads(
            artifact(BUDGET_RUN, "submission", stage="budget_dispatch").read_bytes()
        )
    else:
        redraw(path)
        spec = {}
    spec.update(kind=kind, sha256=digest(path.read_bytes()))
    specfile.write_text(json.dumps(spec))
    paths = dict(
        predictions=path,
        spec=specfile,
        tune=Path("inputs/cells_tune.npz"),
        hold=Path("inputs/cells_hold.npz"),
    )
    role = DataRole.BENCHMARK
    job = stage(
        evaluate,
        stage_id=f"score_{kind}",
        inputs=tuple(input(k, path=str(v), data_role=role) for k, v in paths.items()),
        outputs={
            k: output(relative_path=k + ".json", data_role=role)
            for k in ("report", "correlations")
        },
        file_access="declared",
    )
    run = execution.run(plan(stage=job, seed=1221, output="report", framework="numpy"))
    print(api.verify_run(run=run.path).run_id)
    for k in ("report", "correlations"):
        Path(f"../{kind}_{k}.json").write_text(
            json.dumps(json.loads(run.outputs[k].read_bytes()), indent=2)
        )


if __name__ == "__main__":
    main(sys.argv[1])
