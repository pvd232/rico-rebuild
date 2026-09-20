"""Focused tests for replay admission before execution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pytest import MonkeyPatch

from rico.commands import replay
from rico.cuda_capacity import CudaCapacityCheck


@dataclass(frozen=True)
class _Reference:
    selected: str

    def model_dump(self, *, mode: str) -> dict[str, str]:
        assert mode == "json"
        return {"selected": self.selected}


def test_preflight_only_resolves_every_external_run_before_execution(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    resolved: list[str] = []

    def resolve(_root: Path, selected: str) -> _Reference:
        resolved.append(selected)
        return _Reference(selected)

    capacity = CudaCapacityCheck(
        operation="K562 source replay",
        device="cuda",
        free_bytes=24_000_000_000,
        total_bytes=24_000_000_000,
        workload_bytes=16_000_000_000,
        reserve_bytes=4_000_000_000,
    )

    def environment(_root: Path) -> tuple[Any, Any, CudaCapacityCheck]:
        return object(), object(), capacity

    def unexpected_execution(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("preflight-only mode executed a stage")

    monkeypatch.setattr(replay, "_run_reference", resolve)
    monkeypatch.setattr(replay, "_cuda_environment", environment)
    monkeypatch.setattr(replay.execution, "run", unexpected_execution)

    result = replay.execute_replay(
        tmp_path,
        receipt_path=tmp_path / "preflight.json",
        raw_atlas_run="raw",
        slim_atlas_run="slim",
        gears_run="gears",
        immediate_early_gene_run="ieg",
        perturbation_split_run="splits",
        original_phase1_run="original",
        mil_stack_bridge_run="bridge",
        preflight_only=True,
    )

    assert resolved == [
        "raw",
        "slim",
        "original",
        "bridge",
        "ieg",
        "splits",
        "gears",
    ]
    assert result["status"] == "preflight_passed"
    assert result["preflight"]["cuda_capacity"]["ready"] is True
