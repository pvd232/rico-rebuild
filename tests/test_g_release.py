"""Check G's locked model identity, prediction boundary and independent replay."""

import hashlib
import json
import tomllib
from pathlib import Path

import pytest
import torch
import yaml

from rico.commands.registered_mil import INPUTS, local_file, release
from rico.domain.mil.g_checkpoint import correct, residual_bank, student_identity

ROOT = Path(__file__).resolve().parents[1]


def test_vp_cold_fetch_inventory() -> None:
    """Count each prediction input once across the registered replicas."""
    cost = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["vp"]["cost"]
    pointer = json.loads((ROOT / "models/direct_mil.json").read_bytes())
    assert cost["input_manifest"] == pointer["model_inputs"]
    assert cost["location"] == "US"
    assert cost["input_paths"] == [f"replicas.*.files.{name}" for name in INPUTS]
    catalogue = json.loads((ROOT / cost["input_manifest"]).read_bytes())
    objects: dict[str, int] = {}
    for replica in catalogue["replicas"].values():
        for selector in cost["input_paths"]:
            item = replica["files"][selector.removeprefix("replicas.*.files.")]
            uri, size = item["remote_path"], item["bytes"]
            assert uri.startswith(f"gs://{cost['bucket']}/")
            assert type(size) is int and size > 0
            assert objects.setdefault(uri, size) == size
    assert len(objects) == 7
    assert round(sum(objects.values()) / 2**30, 3) == 2.097


def test_g_release_matches_frozen_selection_and_replay():
    """Bind each registered replica to its training receipt and exact CLI replay."""
    pointer = json.loads((ROOT / "models/direct_mil.json").read_bytes())
    lock = json.loads((ROOT / pointer["selection"]).read_bytes())
    publication = json.loads((ROOT / pointer["artifact_index"]).read_bytes())
    proof = json.loads((ROOT / pointer["verification"]).read_bytes())
    assert release(ROOT)["seed"] == lock["canonical_seed"] == 123467
    assert lock["epoch"] == 12 and lock["selection_split"] == "tune"
    assert lock["trial"] == pointer["trial"] == "G"
    assert [r["canonical_seed"] for r in pointer["seeds"]] == [123467, 123468, 123469]
    assert proof["status"] == "verified" and proof["scope"] == "native_inference"
    assert [r["seed"] for r in proof["models"]["mil"]] == [123467, 123468, 123469]
    for record, expected, replay in zip(
        pointer["seeds"], lock["seeds"], proof["models"]["mil"], strict=True
    ):
        seed = record["canonical_seed"]
        spec = release(ROOT, seed)
        assert spec["epoch"] == replay["epoch"] == lock["epoch"]
        assert seed == expected["seed"] == replay["seed"]
        files = spec["files"]
        hashes = {
            name: digest
            for digest, name in map(
                str.split, (ROOT / record["training_receipt"]).read_text().splitlines()
            )
        }
        assert (
            files["checkpoint"]["sha256"]
            == expected["checkpoint_sha256"]
            == hashes["model-12.pt"]
            == replay["checkpoint_sha256"]
        )
        assert (
            files["reference"]["sha256"]
            == expected["predictions_sha256"]
            == hashes["predictions.npz"]
            == replay["reference_sha256"]
        )
        for field, filename in (
            ("configuration", "spec.json"),
            ("training_record", "training.json"),
        ):
            assert hashlib.sha256((ROOT / record[field]).read_bytes()).hexdigest() == hashes[filename]
        assert expected["run"] in record["native_candidate"]
        assert yaml.safe_load((ROOT / record["native_candidate"]).read_bytes())["status"] == "succeeded"
        for entry in files.values():
            published = publication[entry["path"]]
            assert published["sha256"] == entry["sha256"]
            assert published["bytes"] == entry["bytes"]
            assert published["generation"] and published["readback_verified"]
            assert (
                entry["remote_path"] == "gs://" + entry["stored_at"]["bucket"]
                + "/" + entry["stored_at"]["path"]
            )
            assert entry["remote_path"].endswith("/" + entry["sha256"])
        for split, n in (("tune", 82), ("hold", 272)):
            assert replay["splits"][split] == dict(
                shape=[n, 5000], exact=True, max_abs_error=0.0
            )
    with pytest.raises(ValueError, match="Unknown G seed"):
        release(ROOT, 123464)
    previous = json.loads((ROOT / pointer["previous_checkpoint"]).read_bytes())
    assert previous["trial"] == "string112" and previous["independently_verified"]


def test_corrupt_or_relocated_artifact_is_rejected(tmp_path: Path) -> None:
    """A same-size replacement must fail before torch can read a checkpoint."""
    path = tmp_path / "inputs/g/model.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"changed")
    item = {
        "path": "inputs/g/model.pt",
        "bytes": 7,
        "sha256": hashlib.sha256(b"correct").hexdigest(),
    }
    with pytest.raises(ValueError, match="differs"):
        local_file(tmp_path, item)
    with pytest.raises(ValueError, match="under inputs"):
        local_file(tmp_path, {**item, "path": "../model.pt"})


def test_g_uses_fit_only_scaling_and_rejects_unsupported_loadings():
    """Changing a query leaves all FIT features fixed and absent columns inactive."""
    x = torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 2.0]])
    w = torch.tensor([[1.0], [0.0]])
    fit = torch.arange(2)
    a = student_identity(x, w, fit)
    x[2] = torch.tensor([5.0, 100.0])
    b = student_identity(x, w, fit)
    torch.testing.assert_close(a[:2], b[:2])
    assert not torch.equal(a[2], b[2])
    with pytest.raises(ValueError, match="absent"):
        student_identity(x, torch.ones_like(w), fit)


def test_g_residual_uses_only_reliable_eligible_donors():
    """The adjustment preserves the decoder signal, excludes masked donors and rescales weights."""
    bank = residual_bank(
        torch.tensor([[4.0, 2.0], [7.0, 4.0], [0.0, 1000.0]]),
        torch.tensor([[1.0], [0.0]]),
    )
    result = correct(
        torch.tensor([[3.0, 0.0]]),
        torch.tensor([[0.5, 0.5, 0.0]]),
        torch.tensor([1.0, 0.5, 1.0]),
        bank,
    )
    torch.testing.assert_close(result, torch.tensor([[3.0, 2.0]]))
