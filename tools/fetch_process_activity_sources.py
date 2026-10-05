"""Fetch the pinned public inputs for build_process_activity_graph.py."""

from __future__ import annotations

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from tools.build_process_activity_graph import MITO_SHA, REACTOME_SHA, sha

SOURCES = {
    "reactome97_biopax.zip": (
        "https://download.reactome.org/97/biopax.zip",
        REACTOME_SHA,
    ),
    "Human.MitoPathways3.0.gmx": (
        "https://personal.broadinstitute.org/scalvo/MitoCarta3.0/Human.MitoPathways3.0.gmx",
        MITO_SHA,
    ),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def fetch(item: tuple[str, tuple[str, str]]) -> str:
        name, (url, expected) = item
        path = args.out / name
        receipt = args.out / (name + ".receipt.json")
        downloaded = not path.exists()
        if downloaded:
            part = path.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=40) as r, part.open("wb") as f:
                for block in iter(lambda: r.read(8 * 1024**2), b""):
                    f.write(block)
            assert sha(part) == expected, f"Source changed: {url}"
            part.rename(path)
        assert sha(path) == expected, f"Cache mismatch: {path}"
        if downloaded or not receipt.exists():
            value = {
                "url": url,
                "file": name,
                "bytes": path.stat().st_size,
                "sha256": expected,
                "verified_at": datetime.now(timezone.utc).isoformat(),
                "downloaded_this_invocation": downloaded,
            }
            receipt.write_text(json.dumps(value, indent=2) + "\n")
        return name

    with ThreadPoolExecutor(max_workers=2) as executor:
        for name in executor.map(fetch, SOURCES.items()):
            print(name, "verified", flush=True)


if __name__ == "__main__":
    main()
