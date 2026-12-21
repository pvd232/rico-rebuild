"""Ensure correction comparisons reuse assemblies and skip completed model measurements."""

import json
import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest

from tools import run_control_correction_comparison as driver

ROOT = Path(__file__).resolve().parents[1]


def assembled(root: Path, source: Path, **kwargs: object) -> Path:
    """Return distinct assembly paths for the six model and correction pairs."""
    return source.with_suffix(".model.json")


def test_comparison_reuses_assemblies_for_seeds_and_skips_completed_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restart a completed comparison without repeating assembly or training."""
    configs = tmp_path / "configs"
    configs.mkdir(parents=True)
    shutil.copyfile(
        ROOT / "configs/shared_program_modern_baseline.json",
        configs / "shared_program_modern_baseline.json",
    )
    benchmark = tmp_path / "benchmark.json"
    pointers = {
        "benchmark_split": {"run": "split"},
        "benchmark_truth": {"run": "truth"},
    }
    benchmark.write_text(json.dumps(pointers))
    controls = tmp_path / "controls.json"
    controls.write_text(
        json.dumps(
            {name: {} for name in ("control_components", "direct_ridge", "zero")}
        )
    )
    sources = tmp_path / "sources.json"
    sources.write_text("{}")

    assembly = Mock(side_effect=assembled)
    mil = Mock(return_value={"status": "succeeded"})
    hopfield = Mock(return_value={"status": "succeeded"})
    monkeypatch.setattr(driver, "assemble", assembly)
    monkeypatch.setattr(driver, "train_mil", mil)
    monkeypatch.setattr(driver, "train_hopfield", hopfield)
    driver.run(tmp_path, controls, sources, sources, benchmark)
    assert mil.call_count == 3
    assert hopfield.call_count == 9
    assert assembly.call_count == 6
    assert [c.kwargs["model"] for c in assembly.call_args_list] == [
        "hopfield",
        "mil",
    ] * 3
    for call in assembly.call_args_list:
        inputs = json.loads(call.args[1].read_bytes())
        assert {key: inputs[key] for key in pointers} == pointers
    assert {call.kwargs["seed"] for call in hopfield.call_args_list} == {
        123457,
        123458,
        123459,
    }
    for arm in ("distribution", "direct_ridge", "zero"):
        paths = {
            call.kwargs["model_inputs"]
            for call in hopfield.call_args_list
            if call.args[1].startswith(f"hopfield_control_no_joung_{arm}_")
        }
        assert len(paths) == 1
    driver.run(tmp_path, controls, sources, sources, benchmark)
    assert mil.call_count == 3
    assert hopfield.call_count == 9
    assert assembly.call_count == 6
