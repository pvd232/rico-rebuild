"""Prove the replace-only prepared bank and prediction/scoring boundary."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rico.domain.mil.process_inputs import (
    BANK_FILES,
    _fingerprint,
    _without_process,
    replace_process_inputs,
)
from rico.domain.mil.serialization import file_sha256, tensor_tree
from rico.domain.mil.training import summarize_predictor_steps
from rico.files import write_npz_compressed_atomic
from rico.stages.mil.hold_scoring import hold_pearson
from tests.stage_inputs import LocalInput
from tests.test_p7_native import graph


@pytest.mark.parametrize("dtype", [torch.int64, torch.float32, torch.bfloat16])
def test_fingerprint_matches_logical_values_for_strided_tensor(dtype: torch.dtype):
    original = torch.tensor([3], dtype=dtype)
    singleton = original.expand(2)[:1]
    assert singleton.stride() == (0,)
    assert _fingerprint(singleton) == _fingerprint(original)
    assert _fingerprint(singleton[:0]) == _fingerprint(original[:0])
    expanded = original.expand(2, 3)
    assert _fingerprint(expanded) == _fingerprint(torch.full((2, 3), 3, dtype=dtype))
    matrix = torch.arange(6).to(dtype).reshape(2, 3).T
    assert _fingerprint(matrix) == _fingerprint(matrix.contiguous())
    assert _fingerprint(original) != _fingerprint(original + 1)


def tiny_bank(tmp_path: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    base = graph()
    family = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    x = torch.arange(4, dtype=torch.float32).reshape(1, 4)
    payload = {
        "schema_version": 2,
        "data": dict(
            response_deltas=x,
            fit_truth=x,
            fit_loss_targets=x,
            identity=torch.cat((family, torch.ones(3, 1)), dim=1),
            split_rows={
                s: torch.tensor([i]) for i, s in enumerate(("fit", "tune", "hold"))
            },
            perturbations={"fit": ["a"], "tune": ["b"], "hold": ["c"]},
            gene_ids=["g0", "g1", "g2", "g3"],
            episodes={"example": x},
            templates={"fit": {"example": x}},
            mechanism_graph=base,
            normalized_responses=x,
            gene_mse_scale=torch.tensor(1.0),
            interaction_scalar=2.0,
            offsets={"fit": 0, "tune": 1, "hold": 2},
        ),
    }
    files = {k: tmp_path / k for k in (*BANK_FILES, "manifest", "process")}
    torch.save(tensor_tree(payload), files["response_data"])
    torch.save({"family": family}, files["dependency"])
    files["cell_pool"].write_bytes(b"immutable cell pool")
    files["tune_truth"].write_bytes(b"immutable TUNE truth")
    manifest = dict(
        schema_version=2,
        files={
            k: dict(sha256=file_sha256(files[k]), bytes=files[k].stat().st_size)
            for k in BANK_FILES
        },
        scope={
            "fit": 1,
            "tune": 1,
            "hold": 1,
            "hold_outcomes_in_training_inputs": False,
        },
        source_sha256={"process": "a" * 64, "unrelated": "b" * 64},
    )
    files["manifest"].write_text(json.dumps(manifest))
    extra = np.array(["v2:functional:gocam:example|a", "v2:functional:gocam:example|b"])
    merged = dict(base)
    merged.update(
        state_ids=np.concatenate((base["state_ids"], extra)),
        process_ids=np.concatenate((base["process_ids"], extra)),
        process_group=np.concatenate((base["process_group"], [3, 4])),
        edge_source=np.array([12]),
        edge_target=np.array([13]),
        edge_relation=np.array(["RO_0002630"]),
        edge_sign=np.array([-1]),
        edge_witness=np.array(["model|a|RO_0002630|b"]),
    )
    write_npz_compressed_atomic(files["process"], merged)
    return files, {
        k: tmp_path / ("new_" + k) for k in ("response_data", "manifest", "receipt")
    }


def test_replace_only_prepared_graph(tmp_path: Path):
    files, outputs = tiny_bank(tmp_path)
    old = torch.load(files["response_data"], weights_only=True)
    replace_process_inputs(files, outputs)
    new = torch.load(outputs["response_data"], weights_only=True)
    assert _fingerprint(_without_process(old)) == _fingerprint(_without_process(new))
    assert len(new["data"]["mechanism_graph"]["state_ids"]) == 14
    before = json.loads(files["manifest"].read_text())
    after = json.loads(outputs["manifest"].read_text())
    for k in BANK_FILES[1:]:
        assert after["files"][k] == before["files"][k]
        assert file_sha256(files[k]) == before["files"][k]["sha256"]
    assert after["files"]["response_data"]["sha256"] == file_sha256(
        outputs["response_data"]
    )
    assert after["source_sha256"]["process"] == file_sha256(files["process"])
    assert after["source_sha256"]["unrelated"] == before["source_sha256"]["unrelated"]
    assert json.loads(outputs["receipt"].read_text())["HOLD_outcome_access"] is False


def test_replace_rejects_wrong_original_bank_and_axis(tmp_path: Path):
    files, outputs = tiny_bank(tmp_path)
    files["tune_truth"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="bank member differs"):
        replace_process_inputs(files, outputs)
    files["tune_truth"].write_bytes(b"immutable TUNE truth")
    with np.load(files["process"], allow_pickle=False) as source:
        merged = dict(source)
    merged["hgnc_ids"] = merged["hgnc_ids"][::-1]
    write_npz_compressed_atomic(files["process"], merged)
    with pytest.raises(AssertionError):
        replace_process_inputs(files, outputs)


def test_deferred_trace_exact_original_arithmetic_and_bytes():
    names = ("gene_correlation", "coefficient")
    steps = [torch.tensor([0.7, 0.1]), torch.tensor([0.23, 0.823])]
    draws = [
        (torch.tensor([3, 2, 7]), torch.tensor([False, True, False])),
        (torch.tensor([1]), torch.tensor([True, False, False])),
    ]
    expected = dict.fromkeys(names, 0.0)
    stream = hashlib.sha256()
    for loss, (rows, hidden) in zip(steps, draws, strict=True):
        for name, value in zip(names, loss, strict=True):
            expected[name] += len(rows) * float(value)
        stream.update(rows.numpy().tobytes())
        stream.update(hidden.numpy().tobytes())
    result, digest = summarize_predictor_steps(names, steps, draws)
    assert result == expected and digest == stream.hexdigest()


def test_sealed_hold_scoring_reads_only_frozen_predictions_and_truth(tmp_path: Path):
    pred, truth, split = [
        tmp_path / f"{k}.npz" for k in ("prediction", "truth", "split")
    ]
    prediction = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    np.savez(
        pred,
        prediction=prediction,
        perts=np.array(["a", "b"]),
        genes=np.array(["x", "y", "z"]),
        split="hold",
    )
    np.savez(
        truth,
        historical=prediction,
        perts=np.array(["a", "b"]),
        genes=np.array(["x", "y", "z"]),
    )
    np.savez(split, rows=np.array([0, 1]), perts=np.array(["a", "b"]))
    assert hold_pearson(
        LocalInput(pred), LocalInput(truth), LocalInput(split)
    ) == pytest.approx(1.0)
