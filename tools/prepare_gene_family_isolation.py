"""Subtract only the frozen gene-family student contribution from the CORUM baseline."""

import copy
import json
import os
from pathlib import Path

import torch

from rico.domain.shared_program.serialization import file_sha256, save_tensor_file


def main():
    root = Path.cwd()
    source = root / "inputs/corum_student_removed"
    out = root / "inputs/gene_family_student_removed"
    report = (
        root
        / "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/gene_family_student_isolation_20261004_s123464"
    )
    prior = report.parent / "corum_student_isolation_20261004"
    manifest = json.loads((source / "manifest.json").read_text())
    assert (
        file_sha256(source / "dependency.pt")
        == manifest["files"]["dependency"]["sha256"]
    )
    component = prior / "family_source_components.pt"
    refs = json.loads((prior / "additional_cloud_refs.json").read_text())
    expected = refs[str(component.relative_to(root))]
    assert file_sha256(component) == expected["sha256"]
    state = torch.load(source / "dependency.pt", map_location="cpu", weights_only=True)
    parts = torch.load(component, map_location="cpu", weights_only=True)
    assert (
        torch.isfinite(parts["gene_family"]).all()
        and parts["gene_family"].shape == state["student_family"].shape
    )
    state["student_family"] = state["student_family"] - parts["gene_family"]
    intervention = dict(
        source_removed="gene_family",
        previous_removal="corum",
        routes=["student_query", "student_retrieval_query_and_donors"],
        baseline_dependency_sha256=manifest["files"]["dependency"]["sha256"],
        component_reference=expected,
        projection_refitted=False,
        output_scaling_refitted=False,
        original_student_noise_retained=True,
        retained=[
            "teacher Family64",
            "graph Family64 proxies",
            "process memberships",
            "control predictions and shifts",
            "Interaction112",
        ],
        HOLD_used_for_selection=False,
    )
    state["student_family_intervention"] = dict(
        state["student_family_intervention"], additional_source_removal=intervention
    )
    out.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    for name in (
        "response_data.pt",
        "cell_pool.pt",
        "tune_truth.npz",
        "hold_truth.npz",
    ):
        if not (out / name).exists():
            os.link(source / name, out / name)
    save_tensor_file(out / "dependency.pt", state)
    current = copy.deepcopy(manifest)
    current["files"]["dependency"].update(
        sha256=file_sha256(out / "dependency.pt"),
        bytes=(out / "dependency.pt").stat().st_size,
    )
    current["scope"] += (
        " Additional frozen gene-family removal only from direct student query/retrieval on the promoted CORUM-removal baseline."
    )
    current["student_family_intervention"] = state["student_family_intervention"]
    current["gene_family_student_intervention"] = intervention
    (out / "manifest.json").write_text(json.dumps(current, indent=2) + "\n")
    (report / "preparation.json").write_text(json.dumps(intervention, indent=2) + "\n")
    print(json.dumps(intervention), flush=True)


if __name__ == "__main__":
    main()
