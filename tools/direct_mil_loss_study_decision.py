"""Freeze the registered TUNE-only loss-study decisions from verified run receipts.

This reporting controller never imports the model, opens HOLD scores, updates
parameters, launches a fit, or changes the numerical and practical thresholds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

THRESHOLD = 0.003
CHECKPOINTS = (8, 16, 32, 64)
CANDIDATES = ("teacher_0p2", "projected_gene")
FORMS = {
    "baseline": (1.0, "coefficient"),
    "teacher_0p2": (0.2, "coefficient"),
    "projected_gene": (1.0, "projected_gene"),
}


def require(condition: bool, message: str) -> None:
    """Reject incomplete evidence or a departure from the registered protocol."""
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> Any:
    """Load one local receipt; missing or malformed evidence is an error."""
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    """Bind a receipt to its exact saved bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(value: Any) -> float:
    """Reject nonnumeric or nonfinite scores before comparison."""
    require(
        isinstance(value, (int, float)) and not isinstance(value, bool), "Not a score"
    )
    result = float(value)
    require(math.isfinite(result), "Nonfinite score")
    return result


def choose_candidate(baseline: float, scores: dict[str, float]) -> dict[str, Any]:
    """Apply the exact 0.003 threshold; candidate A wins an exact TUNE tie."""
    require(set(scores) == set(CANDIDATES), "Both registered candidates are required")
    baseline = finite(baseline)
    improvements = {name: finite(scores[name]) - baseline for name in CANDIDATES}
    winner = max(CANDIDATES, key=lambda name: improvements[name])
    return {
        "candidate_improvements": improvements,
        "selected_candidate": winner,
        "confirmation_required": improvements[winner] >= THRESHOLD,
    }


def comparable_hashes(manifest: dict[str, Any]) -> dict[str, str]:
    """Preserve every source/input identity, canonicalizing only run-local normalizers."""
    result: dict[str, str] = {}
    for original, sha in manifest["files_sha256"].items():
        name = str(original)
        if name.startswith("archive/reports/loss_study/decision_"):
            continue  # The authorization is run-specific, not a frozen model input.
        key = (
            "generated/ag_normalizers.npz"
            if name.endswith("/ag_normalizers.npz")
            else name
        )
        require(key not in result, "Canonical source/input identity collision: " + key)
        result[key] = str(sha)
    return result


def load_selection(directory: Path) -> dict[str, Any]:
    """Read TUNE and verification artifacts only; never read HOLD result files."""
    policy = read_json(directory / "policy.json")
    freeze = read_json(directory / "tune_freeze.json")
    history = read_json(directory / "history.json")
    replay = read_json(directory / "runner_verification.json")
    numerical = read_json(directory / "numerical_gate.json")
    publication = read_json(directory / "cloud_results.ref.json")
    manifest = read_json(directory / "manifest.json")
    variant = policy["variant"]
    require(variant in FORMS, "Unregistered loss form")
    teacher, space = FORMS[variant]
    require(
        policy["loss_weights"] == {"mse": 1.0, "corr": 0.2, "teacher": teacher},
        "Loss multipliers changed",
    )
    require(
        policy["correlation_space"] == space and policy["arm"] == "early",
        "Architecture changed",
    )
    require(
        policy["steps"] == 64 and policy["checkpoint_steps"] == list(CHECKPOINTS),
        "Budget changed",
    )
    require(policy["trace_steps"] == [0, 8, 32, 64], "Trace schedule changed")
    require(freeze["config"] == policy, "Frozen selection policy differs")
    require(
        freeze["HOLD_truth_opened"] is False, "Selection was not frozen before HOLD"
    )
    require(
        policy["production_promotion"] is False, "Production replacement is excluded"
    )
    require(
        [row["step"] for row in history] == list(range(65)), "Incomplete scalar history"
    )
    for row in history:
        require(
            row["seed"] == policy["seed"] and row["variant"] == variant,
            "Mixed run history",
        )
    require(
        numerical["passed"] is True and replay["verified"] is True,
        "Numerical gate failed",
    )
    require(
        publication["all_cloud_files_verified"] is True, "Publication is unverified"
    )
    require(
        replay["tolerance"] == 1e-5 and replay["score_tolerance"] == 1e-6,
        "Replay gate changed",
    )
    expected_replay = {
        f"{split}/{field}"
        for split in ("fit", "tune", "hold")
        for field in ("coefficients", "gene_delta", "identity_z", "student_query")
    }
    require(
        set(replay["max_absolute_errors"]) == expected_replay,
        "Incomplete replay fields",
    )
    require(
        replay["github_sha"] == manifest["github_sha"], "Replay source identity differs"
    )
    require(
        replay["host"] == manifest["host"] == "mantra-rico-l4-regular-2",
        "Run did not execute on the dedicated L4",
    )
    for error in replay["max_absolute_errors"].values():
        require(0 <= finite(error) <= 1e-5, "Replay error violates the declared gate")
    require(
        0 <= finite(replay["TUNE_PearsonDelta_error"]) <= 1e-6, "TUNE replay failed"
    )
    scores = {
        step: finite(history[step]["evaluation"]["tune"]["gene_PearsonDelta"])
        for step in CHECKPOINTS
    }
    selected = max(CHECKPOINTS, key=lambda step: (scores[step], -step))
    require(freeze["step"] == selected, "Checkpoint selection or tie rule changed")
    require(
        freeze["selected"]["TUNE_PearsonDelta"] == scores[selected],
        "Frozen score changed",
    )
    original_root = Path(freeze["selected"]["checkpoint"]).parents[2]
    checked_files = [
        "policy.json",
        "history.json",
        "tune_freeze.json",
        "numerical_gate.json",
    ]
    inventory: dict[str, Any] | None = None
    for step in (0, 8, 32, 64):
        relative = f"traces/{step}.json"
        trace = read_json(directory / relative)
        expected = {"fit", "tune"} if step in (0, 64) else {"fit"}
        require(set(trace) == expected, "Missing declared gradient split")
        checked_files.append(relative)
        for split, packet in trace.items():
            require(packet["split"] == split, "Trace split label mismatch")
            require(
                len(packet["parameters"]) == 131,
                "Incomplete trainable tensor inventory",
            )
            current_inventory = {
                name: {"shape": value["shape"], "numel": value["numel"]}
                for name, value in packet["parameters"].items()
            }
            if inventory is None:
                inventory = current_inventory
            require(
                current_inventory == inventory,
                "Parameter names or shapes changed across traces",
            )
            for parameter in packet["parameters"].values():
                require(
                    0 <= finite(parameter["weighted_sum_residual_max_scaled"]) <= 1,
                    "Recorded parameter-gradient composition gate failed",
                )
    for relative in checked_files:
        expected_hash = manifest["outputs_sha256"].get(str(original_root / relative))
        require(
            expected_hash == digest(directory / relative), "Altered output: " + relative
        )
    return {
        "directory": str(directory),
        "variant": variant,
        "seed": policy["seed"],
        "selected_step": selected,
        "TUNE_PearsonDelta": scores[selected],
        "eligible_TUNE_scores": {str(step): score for step, score in scores.items()},
        "policy": policy,
        "initial_state_sha256": freeze["initial_state_sha256"],
        "tune_freeze_sha256": digest(directory / "tune_freeze.json"),
        "history_sha256": digest(directory / "history.json"),
        "run_id": manifest["run_id"],
        "source_commit": manifest["github_sha"],
        "source_and_input_hashes": comparable_hashes(manifest),
        "parameter_inventory_sha256": hashlib.sha256(
            json.dumps(inventory, sort_keys=True).encode()
        ).hexdigest(),
    }


def require_matched(runs: list[dict[str, Any]], seed: int) -> None:
    """Require identical initialization, frozen inputs, source, and non-loss policy."""
    reference = runs[0]
    excluded = {"variant", "loss_weights", "correlation_space"}
    reference_policy = {
        k: v for k, v in reference["policy"].items() if k not in excluded
    }
    for run in runs:
        require(
            run["parameter_inventory_sha256"]
            == reference["parameter_inventory_sha256"],
            "Trainable inventories differ between runs",
        )
        policy = {k: v for k, v in run["policy"].items() if k not in excluded}
        require(
            run["seed"] == seed and policy == reference_policy, "Unmatched run policy"
        )
        require(
            run["initial_state_sha256"] == reference["initial_state_sha256"],
            "Candidates did not start from identical parameters",
        )
        require(
            run["source_and_input_hashes"] == reference["source_and_input_hashes"],
            "Frozen input or training-source hashes differ",
        )


def first_seed(baseline: Path, candidate_a: Path, candidate_b: Path) -> dict[str, Any]:
    """Freeze the three-fit decision without reading any HOLD score artifact."""
    runs = [load_selection(path) for path in (baseline, candidate_a, candidate_b)]
    require(
        [run["variant"] for run in runs] == ["baseline", *CANDIDATES],
        "Run order changed",
    )
    require_matched(runs, 123460)
    scores = {run["variant"]: run["TUNE_PearsonDelta"] for run in runs[1:]}
    result = choose_candidate(runs[0]["TUNE_PearsonDelta"], scores)
    result.update(
        {
            "artifact": "first_seed_loss_decision",
            "seed": 123460,
            "threshold": THRESHOLD,
            "candidate_tie_order": list(CANDIDATES),
            "HOLD_used_for_decision": False,
            "production_promotion": False,
            "runs": runs,
            "reason": "Run one matched second-seed baseline/winner pair"
            if result["confirmation_required"]
            else "Stop after three fits: neither registered candidate reached +0.003 TUNE PD",
        }
    )
    return result


def confirmation(
    first: dict[str, Any], baseline: Path, candidate: Path
) -> dict[str, Any]:
    """Require the selected candidate to clear +0.003 against both seeded baselines."""
    scores = {run["variant"]: run["TUNE_PearsonDelta"] for run in first["runs"][1:]}
    recomputed = choose_candidate(first["runs"][0]["TUNE_PearsonDelta"], scores)
    require(
        all(first[key] == value for key, value in recomputed.items()),
        "First-seed decision is inconsistent with its recorded TUNE scores",
    )
    require(
        recomputed["confirmation_required"] is True, "Second seed was not authorized"
    )
    require(
        first["threshold"] == THRESHOLD and first["HOLD_used_for_decision"] is False,
        "First-seed decision rule changed",
    )
    runs = [load_selection(path) for path in (baseline, candidate)]
    winner = first["selected_candidate"]
    require(
        [run["variant"] for run in runs] == ["baseline", winner],
        "Confirmation candidate changed",
    )
    require_matched(runs, 123461)
    require(
        runs[0]["source_and_input_hashes"]
        == first["runs"][0]["source_and_input_hashes"],
        "Confirmation changed frozen inputs or training code",
    )
    excluded = {"variant", "loss_weights", "correlation_space", "seed"}
    previous_policy = {
        k: v for k, v in first["runs"][0]["policy"].items() if k not in excluded
    }
    current_policy = {k: v for k, v in runs[0]["policy"].items() if k not in excluded}
    require(
        current_policy == previous_policy,
        "Confirmation procedure differs from seed one",
    )
    first_effect = finite(first["candidate_improvements"][winner])
    second_effect = runs[1]["TUNE_PearsonDelta"] - runs[0]["TUNE_PearsonDelta"]
    passed = first_effect >= THRESHOLD and second_effect >= THRESHOLD
    return {
        "artifact": "confirmed_loss_decision",
        "selected_candidate": winner,
        "threshold": THRESHOLD,
        "first_seed_effect": first_effect,
        "second_seed_effect": second_effect,
        "criterion_passed_on_both_seeds": passed,
        "HOLD_used_for_decision": False,
        "production_promotion": False,
        "runs": runs,
        "reason": "The tested candidate meets the registered two-seed TUNE criterion"
        if passed
        else "The first-seed improvement did not meet the registered two-seed criterion",
    }


def write_frozen(path: Path, value: dict[str, Any]) -> None:
    """Write a deterministic decision once; reject a changed decision on rerun."""
    if path.exists():
        require(
            read_json(path) == value,
            "Refusing to overwrite a different frozen decision",
        )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def arguments() -> argparse.Namespace:
    """Expose the two registered decision transitions, without training controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    first = modes.add_parser("first-seed")
    first.add_argument("--baseline", type=Path, required=True)
    first.add_argument("--candidate-a", type=Path, required=True)
    first.add_argument("--candidate-b", type=Path, required=True)
    first.add_argument("--out", type=Path, required=True)
    second = modes.add_parser("confirmation")
    second.add_argument("--first-decision", type=Path, required=True)
    second.add_argument("--baseline", type=Path, required=True)
    second.add_argument("--candidate", type=Path, required=True)
    second.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Validate saved evidence and freeze the requested TUNE-only decision."""
    args = arguments()
    if args.mode == "first-seed":
        result = first_seed(args.baseline, args.candidate_a, args.candidate_b)
    else:
        result = confirmation(
            read_json(args.first_decision), args.baseline, args.candidate
        )
    write_frozen(args.out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    main()
