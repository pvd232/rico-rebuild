"""Review paired receipts and recompute saved prediction metrics after training."""

import json
from pathlib import Path

import numpy as np

from rico.commands.run_architecture_suite import paired, pearson_rows, write
from rico.domain.shared_program.serialization import file_sha256

base = Path("archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup")
folders = {
    arm: base / f"learned_proxy_{arm}_20261004_s123464" for arm in ("fixed", "learned")
}
records = {
    arm: json.loads((path / "training.json").read_text())
    for arm, path in folders.items()
}
results = {
    arm: json.loads((path / "result.json").read_text()) for arm, path in folders.items()
}
gates = {
    arm: json.loads((path / "cuda_gate.json").read_text())
    for arm, path in folders.items()
}
runtime = {
    arm: json.loads((path / "runtime.json").read_text())
    for arm, path in folders.items()
}
fixed, learned = records["fixed"], records["learned"]
common = min(len(fixed["history"]), len(learned["history"]))
teacher_common = min(len(fixed["teacher_history"]), len(learned["teacher_history"]))
assert (
    fixed["teacher_history"][:teacher_common]
    == learned["teacher_history"][:teacher_common]
)
assert fixed["teacher_initial_sha256"] == learned["teacher_initial_sha256"]
assert [r["stream_sha256"] for r in fixed["history"][:common]] == [
    r["stream_sha256"] for r in learned["history"][:common]
]
assert (
    fixed["initialization"]["initialization"]["initial_model_sha256"]
    == learned["initialization"]["initialization"]["initial_model_sha256"]
)
assert (
    gates["fixed"]["initial_model_sha256"] == gates["learned"]["initial_model_sha256"]
)
assert (
    runtime["fixed"]["input_manifest_sha256"]
    == runtime["learned"]["input_manifest_sha256"]
)
assert runtime["fixed"]["commit"] == runtime["learned"]["commit"]
recomputed = {}
for arm, path in folders.items():
    record = records[arm]
    result = results[arm]
    assert (
        record["selection"]["split"] == "tune" and not result["HOLD_used_for_selection"]
    )
    selected = max(record["history"], key=lambda r: r["metrics"]["pearson_delta"])
    assert selected["epoch"] == record["selected_epoch"]
    assert (
        selected["metrics"]["pearson_delta"]
        == record["selection"]["value"]
        == result["tune"]
    )
    assert gates[arm]["passed"] and gates[arm]["strict_reload"]
    assert not result["artifacts_cloud_verified"]
    scores = {}
    for split, count in (("tune", 82), ("hold", 272)):
        with np.load(path / f"{split}_predictions.npz", allow_pickle=False) as arrays:
            assert len(arrays["perts"]) == count and len(set(arrays["perts"])) == count
            value = float(pearson_rows(arrays["prediction"], arrays["target"]).mean())
            assert abs(value - result[split]) < 1e-9, (arm, split, value, result[split])
            scores[split] = value
    recomputed[arm] = scores
comparison = {
    split: paired(
        folders["fixed"] / f"{split}_predictions.npz",
        folders["learned"] / f"{split}_predictions.npz",
    )
    for split in ("tune", "hold")
}
reference = json.loads(Path("archive/references/unified176/training.json").read_text())
fixed_delta = fixed["selection"]["value"] - reference["selection"]["value"]
report = dict(
    passed=True,
    commit=runtime["fixed"]["commit"],
    recomputed_scores=recomputed,
    initial_model_sha256=fixed["initialization"]["initialization"][
        "initial_model_sha256"
    ],
    cuda_initial_model_sha256=gates["fixed"]["initial_model_sha256"],
    matching_teacher_epochs=teacher_common,
    matching_query_mask_passes=common,
    input_manifest_sha256=runtime["fixed"]["input_manifest_sha256"],
    fixed_control_tune_delta_from_prior_unified176=fixed_delta,
    paired=comparison,
    HOLD_used_for_selection=False,
    cloud_publication=False,
    artifacts={
        arm: {
            name: file_sha256(path / name)
            for name in (
                "training.json",
                "result.json",
                "tune_predictions.npz",
                "hold_predictions.npz",
            )
        }
        for arm, path in folders.items()
    },
)
write(base / "learned_proxy_20261004_review.json", report)
print(
    json.dumps(
        {k: v for k, v in report.items() if k not in ("paired", "artifacts")}, indent=2
    )
)
for split, values in comparison.items():
    print(split, "learned-minus-fixed", values["delta"])
