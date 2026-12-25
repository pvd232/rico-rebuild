import hashlib
import json
from pathlib import Path

import pytest
import torch

from rico.experiments.masked_proxy_reliability import proxy_config
from rico.experiments.region_alignment import alignment_config
from rico.stages.mil.masked_proxy_audit import (
    audit_draw,
    cohort_terms,
    group_gradients,
    summarize_gradients,
)


def test_matched_control_config():
    assert proxy_config(123464, False).model_dump(mode="json") == alignment_config(
        123464, False
    ).model_dump(mode="json")
    changed = proxy_config(123464, True).model_dump(mode="json")
    assert changed["loss"].pop("masked_proxy_reliability") is True
    assert changed == alignment_config(123464, False).model_dump(mode="json")


def test_cohort_gradient_decomposition():
    p = torch.tensor([1.0, 2.0], requires_grad=True)
    disconnected = torch.tensor([1.0], requires_grad=True)
    values = (torch.tensor([[1.0, 2.0], [3.0, 1.0], [-2.0, 2.0]]) @ p).square()
    cohort = torch.tensor([True, False, False])
    weight = torch.tensor([1.5, 0.25, 0.75])
    a, counts = cohort_terms(values, cohort, "proxy")
    b, more = cohort_terms(values, cohort, "weighted_proxy", weight=weight)
    gradients = group_gradients(
        a | b, {"shared": (p, torch.zeros(1)), "disconnected": (disconnected,)}
    )
    x = gradients["proxy_published"]["shared"] + gradients["proxy_extra"]["shared"]
    y = (
        gradients["weighted_proxy_published"]["shared"]
        + gradients["weighted_proxy_extra"]["shared"]
    )
    torch.testing.assert_close(
        x, torch.autograd.grad(0.1 * values.mean(), p, retain_graph=True)[0]
    )
    torch.testing.assert_close(
        y, torch.autograd.grad(0.1 * (values * weight).mean(), p)[0]
    )
    report = summarize_gradients(
        a | b, gradients, counts | more, dict.fromkeys(counts | more, 3)
    )
    assert report["groups"]["disconnected"]["sum_norms"]["proxy"] == 0
    assert (
        report["groups"]["shared"]["cohort_mean_norms"]["proxy_published"]
        == 3 * report["groups"]["shared"]["contribution_norms"]["proxy_published"]
    )


def test_audit_mask_deterministic_and_eligible():
    rows, hidden = audit_draw(1053, 123464, 9, "cpu")
    rows2, hidden2 = audit_draw(1053, 123464, 9, "cpu")
    torch.testing.assert_close(rows, rows2)
    torch.testing.assert_close(hidden, hidden2)
    assert hidden[rows].all() and int(hidden.sum()) == 211


def test_narrow_source_receipt_binds_manifest(tmp_path: Path) -> None:
    from rico.domain.mil.tensors import FileIdentity, InputManifest
    from rico.stages.mil.training import verify_native_sources

    names = ("response_data", "dependency", "cell_pool", "tune_truth")
    identity: FileIdentity = {"sha256": "a" * 64, "bytes": 12}
    manifest: InputManifest = {
        "schema_version": 2,
        "files": dict.fromkeys(names, identity),
        "scope": {},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    receipt: dict[str, object] = {name: {**identity, "role": "tune"} for name in names}
    receipt.update(
        manifest_data=manifest,
        manifest={"sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
    )
    source = tmp_path / "receipt.json"
    source.write_text(json.dumps(receipt))
    verify_native_sources(source, path, manifest)
    receipt["response_data"] = {**identity, "sha256": "b" * 64, "role": "tune"}
    source.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="response_data"):
        verify_native_sources(source, path, manifest)
