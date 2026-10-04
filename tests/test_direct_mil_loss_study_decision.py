"""Test the fixed TUNE decision, immutable receipts, and completed-run boundary."""

from __future__ import annotations

import copy
import json
import math
import shutil
from pathlib import Path

import pytest

from tools import direct_mil_loss_study_decision as decision

BASELINE = (
    Path(__file__).resolve().parents[1] / "archive/reports/loss_study/123460_baseline"
)


@pytest.fixture
def baseline_copy(tmp_path: Path) -> Path:
    """Copy only the committed compact evidence, never the GPU model checkpoints."""
    return Path(shutil.copytree(BASELINE, tmp_path / "baseline"))


def test_exact_threshold_and_candidate_tie() -> None:
    """The exact threshold triggers confirmation and an exact tie chooses A."""
    result = decision.choose_candidate(
        0.0, {"teacher_0p2": 0.003, "projected_gene": 0.003}
    )
    assert result["confirmation_required"] is True
    assert result["selected_candidate"] == "teacher_0p2"


def test_threshold_is_not_rounded_up() -> None:
    """An effect immediately below 0.003 cannot trigger the second seed."""
    value = math.nextafter(0.003, 0.0)
    result = decision.choose_candidate(
        0.0, {"teacher_0p2": value, "projected_gene": -0.1}
    )
    assert result["confirmation_required"] is False


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "0.3"])
def test_invalid_score_rejected(value: object) -> None:
    """Nonfinite, Boolean, and string values are not accepted as measured scores."""
    with pytest.raises(ValueError):
        decision.finite(value)


def test_missing_candidate_rejected() -> None:
    """A first-seed conclusion requires both registered candidates."""
    with pytest.raises(ValueError):
        decision.choose_candidate(0.2, {"teacher_0p2": 0.21})


def test_larger_candidate_is_selected() -> None:
    """A larger B improvement wins without changing the fixed practical threshold."""
    result = decision.choose_candidate(
        0.2, {"teacher_0p2": 0.21, "projected_gene": 0.22}
    )
    assert result["selected_candidate"] == "projected_gene"
    assert result["confirmation_required"] is True


def test_decision_write_is_idempotent_and_immutable(tmp_path: Path) -> None:
    """An identical retry is allowed; a different frozen decision cannot replace it."""
    path = tmp_path / "decision.json"
    original = {"choice": "teacher_0p2", "scores": {"8": 0.25}}
    decision.write_frozen(path, original)
    before = path.read_bytes()
    decision.write_frozen(path, original)
    with pytest.raises(ValueError):
        decision.write_frozen(path, {"choice": "projected_gene"})
    assert path.read_bytes() == before


def test_actual_baseline_receipts_are_accepted() -> None:
    """The completed 64-update baseline satisfies selection, hash, and trace checks."""
    result = decision.load_selection(BASELINE)
    assert result["selected_step"] == 8
    assert result["TUNE_PearsonDelta"] == 0.232530224065074
    assert result == json.loads(json.dumps(result))


def test_missing_trace_is_rejected(baseline_copy: Path) -> None:
    """A completed scalar history cannot conceal a missing declared gradient trace."""
    (baseline_copy / "traces/32.json").unlink()
    with pytest.raises(FileNotFoundError):
        decision.load_selection(baseline_copy)


@pytest.mark.parametrize("field,value", [("verified", False), ("tolerance", 1e-4)])
def test_failed_or_relaxed_replay_is_rejected(
    baseline_copy: Path, field: str, value: object
) -> None:
    """Neither a failed replay nor a loosened tolerance permits comparison."""
    path = baseline_copy / "runner_verification.json"
    record = json.loads(path.read_text())
    record[field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        decision.load_selection(baseline_copy)


def test_modified_history_bytes_are_rejected(baseline_copy: Path) -> None:
    """Even an innocuous change to a bound history field invalidates its receipt hash."""
    path = baseline_copy / "history.json"
    history = json.loads(path.read_text())
    history[1]["elapsed_seconds_this_invocation"] += 1.0
    path.write_text(json.dumps(history))
    with pytest.raises(ValueError, match="Altered output"):
        decision.load_selection(baseline_copy)


def test_hold_scores_are_not_read(baseline_copy: Path) -> None:
    """An unreadable HOLD report does not enter the TUNE-only decision path."""
    (baseline_copy / "hold_result.json").write_text("not JSON")
    result = decision.load_selection(baseline_copy)
    assert result["selected_step"] == 8


@pytest.mark.parametrize(
    "field", ["initial_state_sha256", "source_and_input_hashes", "seed"]
)
def test_unmatched_runs_are_rejected(field: str) -> None:
    """A comparison must not mix initialization, frozen source/input identities, or seeds."""
    original = decision.load_selection(BASELINE)
    changed = copy.deepcopy(original)
    changed[field] = 123461 if field == "seed" else "changed"
    with pytest.raises(ValueError):
        decision.require_matched([original, changed], 123460)


def test_normalizer_identity_collision_is_rejected() -> None:
    """Canonicalizing a run-local path cannot silently merge two input identities."""
    manifest = {
        "files_sha256": {"/one/ag_normalizers.npz": "a", "/two/ag_normalizers.npz": "a"}
    }
    with pytest.raises(ValueError, match="collision"):
        decision.comparable_hashes(manifest)


def test_unavailable_baseline_does_not_create_a_decision(tmp_path: Path) -> None:
    """Missing completed-run evidence stops the decision before output publication."""
    with pytest.raises(FileNotFoundError):
        decision.first_seed(tmp_path, tmp_path, tmp_path)
    assert not (tmp_path / "decision.json").exists()


def test_incomplete_replay_inventory_is_rejected(baseline_copy: Path) -> None:
    """A true verification flag cannot conceal a missing prediction-field comparison."""
    path = baseline_copy / "runner_verification.json"
    value = json.loads(path.read_text())
    value["max_absolute_errors"].pop("hold/identity_z")
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="Incomplete replay fields"):
        decision.load_selection(baseline_copy)


def test_changed_parameter_identity_is_rejected(baseline_copy: Path) -> None:
    """Keeping the tensor count fixed cannot conceal a renamed diagnostic parameter."""
    path = baseline_copy / "traces/32.json"
    value = json.loads(path.read_text())
    parameters = value["fit"]["parameters"]
    name = next(iter(parameters))
    parameters["wrong_parameter"] = parameters.pop(name)
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="names or shapes"):
        decision.load_selection(baseline_copy)


@pytest.mark.parametrize(
    "effect,expected", [(0.004, True), (0.002, False), (-0.001, False)]
)
def test_confirmation_requires_material_effect_twice(
    monkeypatch: pytest.MonkeyPatch, effect: float, expected: bool
) -> None:
    """A first-seed improvement alone cannot satisfy the two-seed conclusion."""
    base = decision.load_selection(BASELINE)
    first_runs = []
    for variant, score in [
        ("baseline", 0.2),
        ("teacher_0p2", 0.21),
        ("projected_gene", 0.201),
    ]:
        run = copy.deepcopy(base)
        run.update(variant=variant, TUNE_PearsonDelta=score)
        first_runs.append(run)
    first = decision.choose_candidate(
        0.2, {"teacher_0p2": 0.21, "projected_gene": 0.201}
    )
    first.update(runs=first_runs, threshold=0.003, HOLD_used_for_decision=False)
    second_runs = []
    for variant, score in [("baseline", 0.2), ("teacher_0p2", 0.2 + effect)]:
        run = copy.deepcopy(base)
        run.update(variant=variant, seed=123461, TUNE_PearsonDelta=score)
        run["policy"]["seed"] = 123461
        second_runs.append(run)
    iterator = iter(second_runs)
    monkeypatch.setattr(decision, "load_selection", lambda path: next(iterator))
    result = decision.confirmation(first, Path("baseline"), Path("candidate"))
    assert result["criterion_passed_on_both_seeds"] is expected
