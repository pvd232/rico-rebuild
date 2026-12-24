"""Current model packages, metric ownership, and confirmed benchmark discovery."""

from __future__ import annotations

import ast
import json
import statistics
from pathlib import Path

import pytest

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


def test_current_benchmark_index_matches_saved_measurements() -> None:
    """Bind adopted scores and verification status to each model's saved records."""
    index = json.loads((ROOT / "benchmarks/current.json").read_text())
    assert set(index["models"]) == {"mil", "hopfield"}
    for family, entry in index["models"].items():
        pointer = json.loads((ROOT / entry["model_pointer"]).read_text())
        assert pointer["model_id"] == entry["model_id"]
        assert pointer["configuration"] == entry["configuration"]
        rows = json.loads((ROOT / entry["measurement"]).read_text())
        row = next(
            row
            for row in rows
            if row["model"] == family
            and row["seed"] == pointer["canonical_seed"]
            and row.get("trial") == entry.get("trial")
        )
        assert row["HOLD"] == entry["HOLD_pearson_delta"]
        assert row["TUNE"] == entry["TUNE_pearson_delta"]
        assert entry["independently_verified"] == pointer["independently_verified"]
        assert entry["independently_verified"] is True
        assert entry["verification"] == pointer["verification"]
        if entry.get("trial") == "G":
            assert entry["native_candidate"] == pointer["native_candidate"]
            assert [result["seed"] for result in rows] == [
                record["canonical_seed"] for record in pointer["seeds"]
            ]
            for split in ("TUNE", "HOLD"):
                assert entry[f"mean_{split}_pearson_delta"] == statistics.mean(
                    result[split] for result in rows
                ) == pointer[f"mean_{split}_PD"]
        else:
            assert entry["native_confirmation"] == pointer["native_confirmation"]
    assert not any(
        p.name.startswith("cluster64") for p in (ROOT / "benchmarks").iterdir()
    )
    assert not (ROOT / "benchmarks/sota.yaml").exists()
