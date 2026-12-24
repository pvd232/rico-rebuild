"""Check the collected evidence and record selected reported or derived scalars."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from viper import execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.metrics import metric
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

DIRECTORY = Path("paper/evidence/overnight")


@metric(metric_id="reported_pearson_delta")
def reported_pearson_delta(scores: tuple[tuple[str, float], ...]) -> dict[str, float]:
    """Publish authenticated score-file extracts and deterministic means.

    A recorded or aggregated historical score is not a new model execution
    or independent prediction-level verification.
    """
    return dict(scores)


def _at(value, path):
    for key in path:
        value = value[key]
    return value


def _mean(values, expected=None):
    values = list(values)
    if not values or (expected is not None and len(values) != expected):
        raise ValueError(f"unexpected sample count: {len(values)} != {expected}")
    return math.fsum(float(v) for v in values) / len(values)


def _extract(raw, declaration):
    operation = declaration["operation"]
    if operation == "npz_seed_mean":
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            return _mean(data[declaration["array"]][declaration["index"]], declaration["expected_count"])
    if operation == "csv_mean":
        rows = csv.DictReader(io.StringIO(raw.decode()))
        values = [
            row[declaration["column"]]
            for row in rows
            if all(row[k] in values for k, values in declaration["where"].items())
        ]
        return _mean(values, declaration["expected_count"])
    value = json.loads(raw)
    if operation == "json_value":
        return float(_at(value, declaration["path"]))
    if operation == "json_mean":
        return _mean(_at(value, p) for p in declaration["paths"])
    if operation == "json_rows_mean":
        rows = _at(value, declaration["path"])
        if not isinstance(rows, list):
            raise ValueError("expected rows")
        values = [
            _at(row, declaration["column_path"])
            for row in rows
            if all(str(row[k]) in options for k, options in declaration["where"].items())
        ]
        return _mean(values, declaration["expected_count"])
    raise ValueError(f"unsupported evidence selector {operation}")


@build(config=BuildConfig)
def checkin(context: StageContext[BuildConfig]) -> None:
    """Recompute only declared scalar extractions from the exact archived files."""
    manifest = json.loads(context.input_file("manifest").read_bytes())
    sources = {}
    for i, (name, identity) in enumerate(sorted(manifest["sources"].items())):
        raw = context.input_file(f"s{i}").read_bytes()
        if len(raw) != identity["bytes"] or hashlib.sha256(raw).hexdigest() != identity["sha256"]:
            raise ValueError(f"evidence bytes changed: {name}")
        sources[name] = raw
    scores = {}
    for name, declaration in manifest["claims"].items():
        try:
            value = _extract(sources[declaration["source"]], declaration)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"invalid evidence extraction: {name}") from exc
        if not math.isfinite(value):
            raise ValueError(f"nonfinite evidence value: {name}")
        scores[name] = value
    context.evaluate(reported_pearson_delta, tuple(scores.items()))
    context.outputs["scores"].write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")


def main():
    manifest = json.loads((DIRECTORY/"manifest.json").read_bytes())
    inputs = [input("manifest",path=(DIRECTORY/"manifest.json").as_posix(),data_role=DataRole.TEST)]
    inputs.extend(input(f"s{i}",path=(DIRECTORY/"sources"/name).as_posix(),data_role=DataRole.TEST) for i,name in enumerate(sorted(manifest["sources"])))
    spec = stage(checkin, stage_id="paper_overnight_evidence", inputs=tuple(inputs), outputs={"scores": output(relative_path="scores.json",data_role=DataRole.TEST)}, computations=(reported_pearson_delta,),file_access="declared")
    result = execution.run(plan(stage=spec,framework="numpy"))
    print(result.path, flush=True)


if __name__ == "__main__":
    main()
