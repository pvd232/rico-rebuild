"""Label-informed TUNE intervention oracle; never evaluates a HOLD oracle."""

import io
import json
import tarfile

import numpy as np
from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.metrics import metric
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

from experiments.p7_benchmark.checkin import hashes, sha

FIELDS = ("reaction", "complex", "mitochondrial", "functional", "machinery", "rna")
ACTIONS = ("full", *FIELDS, "all_off")
PACKETS = {
    "centered": (
        "inputs/recovered/p7_gate_ablation/centered/packet.tar",
        "54fcc1019c75fc24fd75c16746b408f335a823d6b65dfdd470599ef28c4f43b5",
        "01MAKRYY5VK2NR579BV6SGE3Z3",
        0.6779395307745224,
    ),
    "frozen": (
        "inputs/recovered/p7_gate_ablation/frozen/packet.tar",
        "f19670cc49765e15c67bea5d197783a721426576f03ae01c23b784a6aaadadf5",
        "01MAKRYX6EZ14PBB2EGSRE1F77",
        0.6783359684104621,
    ),
    "relative": (
        "inputs/recovered/p7_relative_routing/packet.tar",
        "2cabc34b5e0c816fa107a7f58b906101c808b27a4bf95cd0df89bfa8c6c16cc1",
        "01MAKV6TRQMJT3NBE828GH2KPT",
        0.6773285130298417,
    ),
}


def gate_payload(packet: bytes, digest: str) -> tuple[bytes, str]:
    """Check entire packet identity but extract only TUNE gates and their receipt."""
    if sha(packet) != digest:
        raise ValueError("packet identity mismatch")
    with tarfile.open(fileobj=io.BytesIO(packet), mode="r") as archive:
        names = archive.getnames()
        if len(set(names)) != len(names):
            raise ValueError("duplicate packet members")
        gate, receipt = (
            archive.extractfile("gates.npz"),
            archive.extractfile("receipt.sha"),
        )
        if gate is None or receipt is None:
            raise ValueError("TUNE diagnostic absent")
        raw = gate.read()
        expected = hashes(receipt.read())["gates.npz"]
        if sha(raw) != expected:
            raise ValueError("TUNE diagnostic digest differs")
    return raw, expected


def choose(
    full: np.ndarray, zero: np.ndarray, process_zero: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Choose one intervention using TUNE outcomes; ties prefer the full model."""
    n = len(full)
    if full.shape != (n,) or zero.shape != (n, 6) or process_zero.shape != (n,):
        raise ValueError("intervention shape")
    table = np.column_stack((full, zero, process_zero))
    if not np.isfinite(table).all():
        raise ValueError("nonfinite TUNE intervention")
    one = table[:, :7].argmax(1)
    all_choices = table.argmax(1)
    rows = np.arange(n)
    return table[rows, one], table[rows, all_choices], one, all_choices


def correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    """Avoid numerical or interpretive claims for constant or undersupported variables."""
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def summary(raw: bytes, arm: str) -> dict[str, object]:
    """Compute descriptive oracle scores, action counts and field benefit distributions."""
    with np.load(io.BytesIO(raw), allow_pickle=False) as g:
        full = g["score"].astype(float)
        zero = g["field_zero" if arm == "relative" else "zero"].astype(float)
        off = g["process_zero"].astype(float)
        names = g["names"].tolist()
        support = g["support"].astype(bool)
        if arm == "relative":
            weight = np.abs(g["weights"]).astype(float)
            weight /= weight.sum(1, keepdims=True)
            weight_type = "relative_absolute_budget_share"
        else:
            weight = g["gate"].astype(float)
            weight_type = "independent_gate_value"
        if (
            len(names) != 82
            or len(set(names)) != 82
            or support.shape != (82, 6)
            or weight.shape != (82, 6)
        ):
            raise ValueError("TUNE query axes")
        if abs(full.mean() - PACKETS[arm][3]) > 1e-7:
            raise ValueError("TUNE full score differs from verified native score")
        one, both, one_choices, both_choices = choose(full, zero, off)
        per_field = {}
        for j, name in enumerate(FIELDS):
            benefit = full - zero[:, j]
            supported = support[:, j]
            per_field[name] = dict(
                support=int(supported.sum()),
                full_minus_field_zero_mean=float(benefit.mean()),
                median=float(np.median(benefit)),
                std=float(benefit.std()),
                minimum=float(benefit.min()),
                maximum=float(benefit.max()),
                positive=int((benefit > 0).sum()),
                negative=int((benefit < 0).sum()),
                zeroed_improves=int((benefit < 0).sum()),
                gate_or_share_vs_benefit_pearson_on_support=correlation(
                    weight[supported, j], benefit[supported]
                ),
            )
        return dict(
            arm=arm,
            selection="label-informed TUNE only, descriptive and not a held-out result",
            weight_type=weight_type,
            n=len(names),
            full=float(full.mean()),
            one_field_oracle=float(one.mean()),
            all_off_oracle=float(both.mean()),
            one_field_gain=float((one - full).mean()),
            all_off_gain=float((both - full).mean()),
            max_single_query_one_field_gain=float((one - full).max()),
            max_single_query_all_off_gain=float((both - full).max()),
            one_field_counts=dict(
                zip(
                    ACTIONS[:7],
                    np.bincount(one_choices, minlength=7).tolist(),
                    strict=True,
                )
            ),
            all_off_counts=dict(
                zip(
                    ACTIONS,
                    np.bincount(both_choices, minlength=8).tolist(),
                    strict=True,
                )
            ),
            fields=per_field,
            queries=[
                dict(
                    name=name,
                    full=float(full[i]),
                    one_field=float(one[i]),
                    one_field_action=ACTIONS[int(one_choices[i])],
                    all_off=float(both[i]),
                    all_off_action=ACTIONS[int(both_choices[i])],
                )
                for i, name in enumerate(names)
            ],
        )


@metric(metric_id="tune_oracle_pearson_delta")
def oracle_metric(values: tuple[tuple[str, float], ...]) -> dict[str, float]:
    """Observed descriptive TUNE oracle scores (not a HOLD metric)."""
    return dict(values)


@build(config=BuildConfig)
def measure(context: StageContext[BuildConfig]) -> None:
    """Bind each descriptive oracle to exact previously verified TUNE diagnostics."""
    results = {}
    metrics = {}
    for arm, (_, digest, run, _) in PACKETS.items():
        raw, gate_sha = gate_payload(context.input_file(arm).read_bytes(), digest)
        result = summary(raw, arm)
        result.update(native_run=run, packet_sha256=digest, gates_sha256=gate_sha)
        results[arm] = result
        # Explicit numeric conversion to protect the native metric boundary.
        for field in ("full", "one_field_oracle", "all_off_oracle"):
            value = result[field]
            if not isinstance(value, float):
                raise TypeError(value)
            metrics[f"{arm}_{field}"] = value
    context.evaluate(oracle_metric, tuple(metrics.items()), epoch=15)
    context.outputs["summary"].write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


def main() -> None:
    """Execute the TUNE-only CPU stage from retained exact packet snapshots."""
    declaration = stage(
        measure,
        stage_id="p7_tune_oracle",
        inputs=tuple(
            input(arm, path=path, data_role=DataRole.TUNE)
            for arm, (path, _, _, _) in PACKETS.items()
        ),
        outputs={
            "summary": output(relative_path="summary.json", data_role=DataRole.TUNE)
        },
        computations=(oracle_metric,),
        file_access="declared",
    )
    result = execution.run(plan(stage=declaration, framework="numpy", seed=123465))
    api.verify_run(run=result.path)
    print(result.run_id, result.path, flush=True)


if __name__ == "__main__":
    main()
