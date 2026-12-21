"""Archive Ensembl transcript-parent records; never infer parents from names."""

from __future__ import annotations

import argparse
import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from tools.build_process_activity_graph import REACTOME_SHA, parse_biopax, sha


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    raw = args.out / "raw"
    source = raw / "reactome97_biopax.zip"
    path = raw / "ensembl_transcript_parents.json"
    if path.exists():
        receipt = json.loads(
            (raw / "ensembl_transcript_parents.receipt.json").read_text()
        )
        assert sha(path) == receipt["sha256"]
        print("Verified cached transcript map", receipt["sha256"])
        return
    ids = set()
    assert sha(source) == REACTOME_SHA
    with zipfile.ZipFile(source) as z, z.open("Homo_sapiens.owl") as f:
        records = parse_biopax(f)
    for row in records.values():
        if row["type"] not in {"UnificationXref", "RelationshipXref"}:
            continue
        if any(v.upper() == "ENSEMBL" for v in row["values"].get("db", [])):
            ids.update(x for x in row["values"].get("id", []) if x.startswith("ENST"))
    del records
    stable = sorted({x.split(".")[0] for x in ids})
    url = "https://rest.ensembl.org/lookup/id"
    result: dict[str, object] = {}
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    for start in range(0, len(stable), 200):
        request = urllib.request.Request(
            url,
            data=json.dumps({"ids": stable[start : start + 200]}).encode(),
            headers=headers,
        )
        with urllib.request.urlopen(request, timeout=40) as response:
            result.update(json.loads(response.read()))
    with urllib.request.urlopen(
        urllib.request.Request("https://rest.ensembl.org/info/data", headers=headers),
        timeout=30,
    ) as r:
        release = json.loads(r.read())
    payload = {
        "release_info": release,
        "source_transcript_ids": sorted(ids),
        "records": result,
        "policy": "Stable ENST accession identifies parent only; original and returned transcript versions retained. No sequence/coordinate equivalence asserted.",
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    receipt = {
        "url": url,
        "release_info": release,
        "sha256": sha(path),
        "source_reactome_archive_sha256": sha(source),
        "requested_stable_transcripts": len(stable),
        "returned_transcripts": sum(bool(v) for v in result.values()),
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
    }
    (raw / "ensembl_transcript_parents.receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
