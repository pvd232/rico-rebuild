"""Independently score the checked-in historical P7 predictions."""
import hashlib
import io
import json
from zipfile import ZipFile

import numpy as np
from viper import execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.metrics import metric
from viper.outputs import output
from viper.roles import DataRole
from viper.runs import ExternalRun
from viper.stages import StageContext, build

from experiments.p7_checkin.checkin import _ArchiveMember

TARGETS = {
    "tune": "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d",
    "hold": "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8",
}


@metric(metric_id="pearson_delta")
def pearson_delta(scores: tuple[tuple[str, float], ...]) -> dict[str, float]:
    """Record the scores independently calculated on the original split."""
    return dict(scores)


def _score(pred, target, split: str) -> float:
    names = pred[f"{split}_names"].tolist()
    truth_names = target["perts"].tolist()
    if len(names) != len(set(names)) or set(names) != set(truth_names):
        raise ValueError("prediction and target perturbations differ")
    indices = {name: i for i, name in enumerate(truth_names)}
    x, y = pred[split].astype(float), target["historical"][[indices[n] for n in names]].astype(float)
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("prediction and target shapes or values differ")
    x -= x.mean(1, keepdims=True)
    y -= y.mean(1, keepdims=True)
    return float(((x / np.linalg.norm(x, axis=1, keepdims=True)) * (y / np.linalg.norm(y, axis=1, keepdims=True))).sum(1).mean())


@build(config=BuildConfig)
def score(context: StageContext[BuildConfig]) -> None:
    """Bind the exact archived predictions to exact target arrays."""
    targets = {}
    for split, digest in TARGETS.items():
        raw = context.input_file(split).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"{split} target identity differs")
        targets[split] = np.load(io.BytesIO(raw), allow_pickle=False)
    results = {}
    for label in ("p74", "p75", "p76"):
        record = ExternalRun.model_validate_json(context.input_file(f"{label}_record").read_bytes())
        with context.input_file(f"{label}_evidence").open() as stream, ZipFile(stream) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("duplicate archive member")
            record.verify_files({name: _ArchiveMember(archive, name) for name in names})
            predictions = [name for name in names if name.endswith("/predictions.npz")]
            if len(predictions) != 1:
                raise ValueError("expected one original prediction archive")
            with np.load(io.BytesIO(archive.read(predictions[0])), allow_pickle=False) as pred:
                for split, target in targets.items():
                    value = _score(pred, target, split)
                    if abs(value - record.reported_metrics[f"pearson_delta_{split}"]) > 1e-12:
                        raise ValueError("reported score differs from independent calculation")
                    results[f"seed_{record.seed}_{split}"] = value
    for split in targets:
        results[f"mean_{split}"] = float(np.mean([v for key, v in results.items() if key.endswith(f"_{split}")]))
    context.evaluate(pearson_delta, tuple(results.items()), epoch=16)
    context.outputs["scores"].write_text(json.dumps(results, indent=2) + "\n")


def main() -> None:
    """Publish verified P7 measurements with named TUNE and HOLD results."""
    inputs = [input(split, path=f"inputs/recovered/p7/{split}.npz", data_role=role) for split, role in (("tune", DataRole.TUNE), ("hold", DataRole.TEST))]
    for label in ("P74", "P75", "P76"):
        inputs.extend((
            input(f"{label.lower()}_record", path=f"experiments/p7_checkin/{label}.json", data_role=DataRole.TEST),
            input(f"{label.lower()}_evidence", path=f"inputs/recovered/p7/{label}.zip", data_role=DataRole.TEST),
        ))
    declaration = stage(score, stage_id="p7_score_recovered", inputs=tuple(inputs), outputs={"scores": output(relative_path="scores.json", data_role=DataRole.TEST)}, computations=(pearson_delta,), file_access="declared")
    result = execution.run(plan(stage=declaration, framework="numpy"))
    print(result.path, flush=True)


if __name__ == "__main__":
    main()
