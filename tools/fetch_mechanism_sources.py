"""Acquire baseline binding and causal-activity records, never response assays."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(url: str, path: Path) -> dict[str, Any]:
    if path.exists():
        return dict(
            url=url, file=path.name, bytes=path.stat().st_size, sha256=digest(path)
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "RICO-prior-research/1.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        data = r.read()
    path.write_bytes(data)
    return dict(url=url, file=path.name, bytes=len(data), sha256=digest(path))


def _select_eclip_files(
    experiments: dict[str, dict[str, Any]], files: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select released eCLIP files with the required assembly and controls."""
    chosen: dict[str, dict[str, Any]] = {}
    rejected = []
    for f in files:
        exp = experiments.get(f["dataset"], {})
        summary = exp.get("biosample_summary", "")
        audit = exp.get("audit", {})
        reasons = []
        if len(f.get("biological_replicates", [])) < 2:
            reasons.append("not_replicated")
        if f.get("assembly") != "GRCh38":
            reasons.append("assembly_not_GRCh38")
        if "IDR" not in f.get("analysis_step_version", {}).get("analysis_step", {}).get(
            "analysis_step_types", []
        ):
            reasons.append("not_IDR_analysis")
        if audit.get("ERROR") or audit.get("NOT_COMPLIANT"):
            reasons.append("experiment_QC_error_or_noncompliant")
        if exp.get("status") != "released" or exp.get("assay_title") != "eCLIP":
            reasons.append("experiment_not_released_eCLIP")
        if summary not in ("Homo sapiens K562", "K562"):
            reasons.append("baseline_context_requires_review")
        if reasons:
            rejected.append(
                dict(accession=f["accession"], reasons=reasons, summary=summary)
            )
            continue
        old = chosen.get(f["dataset"])
        if old is None or (
            bool(f.get("preferred_default")),
            f["date_created"],
            f["accession"],
        ) > (bool(old.get("preferred_default")), old["date_created"], old["accession"]):
            chosen[f["dataset"]] = f
    selected = sorted(chosen.values(), key=lambda x: x["accession"])
    return rejected, selected


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = dict(
        schema="rico.mechanism_sources.v1",
        sources={},
        errors=[],
        external_response_data=False,
    )

    def save() -> None:
        (a.out / "source_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    def one(name: str, url: str) -> None:
        try:
            receipt["sources"][name] = fetch(url, a.out / name)
            save()
            print("FETCHED", name, flush=True)
        except Exception as e:
            receipt["errors"].append(dict(file=name, url=url, error=str(e)))
            save()
            print("FAILED", name, str(e), flush=True)

    urls = {
        "encode_files.json": "https://www.encodeproject.org/search/?type=File&assay_title=eCLIP&biosample_ontology.term_name=K562&file_format=bed&status=released&format=json&limit=all",
        "encode_experiments.json": "https://www.encodeproject.org/search/?type=Experiment&assay_title=eCLIP&biosample_ontology.term_name=K562&format=json&limit=all",
        "gencode.v29.annotation.gtf.gz": "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_29/gencode.v29.annotation.gtf.gz",
        "pathway_like_go_cams.ttl.tar.gz": "https://current.geneontology.org/products/ttl/pathway-like_go-cams.tar.gz",
    }
    # Receipts are serialized after each completed future, not concurrently.
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            name: pool.submit(fetch, url, a.out / name) for name, url in urls.items()
        }
        for name, f in futures.items():
            try:
                receipt["sources"][name] = f.result()
                print("FETCHED", name, flush=True)
            except Exception as e:
                receipt["errors"].append(dict(file=name, url=urls[name], error=str(e)))
                print("FAILED", name, str(e), flush=True)
            save()
    files = json.loads((a.out / "encode_files.json").read_text())["@graph"]
    experiments = {
        x["@id"]: x
        for x in json.loads((a.out / "encode_experiments.json").read_text())["@graph"]
    }
    rejected, selected = _select_eclip_files(experiments, files)
    (a.out / "selected_eclip_files.json").write_text(
        json.dumps(selected, indent=2) + "\n"
    )
    receipt["selection"] = dict(
        selected=len(selected),
        rejected=rejected,
        policy="Released baseline K562, GRCh38 replicated IDR peaks, no ERROR/NOT_COMPLIANT experiment audits; one preferred-then-latest file per experiment. Map coordinates onto GENCODE V29 gene bodies; retain original calling annotation and warnings in metadata.",
    )
    assert selected, "No eligible eCLIP files; inspect context/QC exclusions"
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [
            (
                f,
                pool.submit(
                    fetch,
                    "https://www.encodeproject.org" + f["href"],
                    a.out / "eclip" / (f["accession"] + ".bed.gz"),
                ),
            )
            for f in selected
        ]
        for f, result in futures:
            try:
                row = result.result()
                row.update(
                    experiment=f["dataset"],
                    target=f["target"],
                    derived_from=f["derived_from"],
                )
                receipt["sources"]["eclip/" + row["file"]] = row
            except Exception as e:
                receipt["errors"].append(dict(file=f["accession"], error=str(e)))
            save()
    receipt["files_complete"] = all(
        "eclip/" + f["accession"] + ".bed.gz" in receipt["sources"] for f in selected
    )
    save()
    print("COMPLETE", len(selected), receipt["files_complete"], flush=True)


if __name__ == "__main__":
    main()
