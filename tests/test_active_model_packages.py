"""Current model packages, metric ownership, and confirmed benchmark discovery."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import yaml

from rico.domain.mil.config import ModelConfig
from rico.stages.mil.config import MILTrainConfig

ROOT = Path(__file__).resolve().parents[1]


def test_model_packages_have_no_archive_imports_or_generic_hopfield_exports() -> None:
    """Prevent historical implementations from reentering the installed model path."""
    for family in ("hopfield", "mil"):
        package = ROOT / "src/rico/domain" / family
        assert not (package / "archive").exists()
        for path in package.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    assert "archive" not in (node.module or "").split("."), path
                elif isinstance(node, ast.Import):
                    assert all(
                        "archive" not in n.name.split(".") for n in node.names
                    ), path
    hopfield = ROOT / "src/rico/domain/hopfield"
    assert {p.name for p in hopfield.glob("*.py")} == {
        "__init__.py",
        "dataset.py",
        "model.py",
    }
    for family, module in (("hopfield", "measurements"), ("mil", "measurements")):
        assert (ROOT / f"src/rico/metrics/{family}/{module}.py").is_file()
        assert not (ROOT / f"src/rico/metrics/{family}_objective.py").exists()

    for family in ("hopfield", "mil"):
        assert not (ROOT / f"src/rico/metrics/{family}/objective.py").exists()


@pytest.mark.parametrize(
    "architecture,stage_override",
    [
        (
            ModelConfig(identity_encoder="biological"),
            {"identity_encoder": "biological"},
        ),
        (ModelConfig(corum_annotation="real"), {"corum_annotation": "real"}),
        (ModelConfig(graph_annotation="go"), {"graph_annotation": "go"}),
        (
            ModelConfig(process_fallback="evidence_shared"),
            {"process_fallback": "evidence_shared"},
        ),
        (ModelConfig(loading_conditioner="real"), {"loading_conditioner": "real"}),
        (ModelConfig(program_fields=8), {"program_fields": 8}),
        (ModelConfig(program_enabled=False), {"program_enabled": False}),
        (ModelConfig(heterograph_enabled=False), {"heterograph_enabled": False}),
        (ModelConfig(ag_context="off"), {"ag_context": "off"}),
    ],
)
def test_retired_mil_choices_are_rejected(
    architecture: ModelConfig,
    stage_override: dict[str, str | int | bool],
) -> None:
    """Reject removed architectures at both numerical and stage boundaries."""
    with pytest.raises(ValueError):
        architecture.validate()
    with pytest.raises(ValueError):
        MILTrainConfig.model_validate(stage_override)


def test_current_benchmark_index_matches_confirmed_receipts() -> None:
    """The discovery index identifies real model pointers and verified score records."""
    index = json.loads((ROOT / "benchmarks/current.json").read_text())
    assert set(index["models"]) == {"mil", "hopfield"}
    for entry in index["models"].values():
        pointer = json.loads((ROOT / entry["model_pointer"]).read_text())
        assert pointer["model_id"] == entry["model_id"]
        assert pointer["configuration"] == entry["configuration"]
        # These immutable receipts record the storage schema used by their runs.
        result = yaml.safe_load((ROOT / entry["verification"]).read_text())
        assert isinstance(result, dict)
        assert result["status"] in ("verified", "passed")
        assert result["artifacts"]
        assert all(artifact["passed"] for artifact in result["artifacts"])
        metric = next(m for m in result["metrics"] if m["metric_id"] == index["metric"])
        assert metric["matched"]
        assert metric["candidate_value"] == entry["HOLD_pearson_delta"]
        specification = ROOT / result["benchmark"]["stored_at"]["path"]
        declaration = yaml.safe_load(specification.read_text())
        assert declaration["execution_count"] == 2
    assert not any(
        p.name.startswith("cluster64") for p in (ROOT / "benchmarks").iterdir()
    )
    assert not (ROOT / "benchmarks/sota.yaml").exists()
