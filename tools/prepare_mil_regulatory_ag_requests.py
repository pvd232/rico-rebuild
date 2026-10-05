"""Prepare bounded, deduplicated AG requests; make no paid or authenticated calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd


def main(args):
    regions = pd.read_csv(args.assets / "regions.tsv.gz", sep="\t")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "hg38.chrom.sizes"
    url = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chrom.sizes"
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    sizes = {
        c: int(n) for c, n in (line.split() for line in path.read_text().splitlines())
    }
    length = 1048576
    margin = 131072

    def plan(frame):
        requests = []
        assignment = []
        for chrom, group in frame.groupby("chr"):
            if sizes[chrom] < length:
                raise ValueError("Reference chromosome shorter than request: " + chrom)
            current = None
            for row in group.sort_values("profile_start").itertuples():
                if current is None or (
                    row.profile_end > current["end"] - margin
                    and current["end"] < sizes[chrom]
                ):
                    start = min(max(0, int(row.center) - margin), sizes[chrom] - length)
                    current = dict(
                        request=len(requests),
                        chromosome=chrom,
                        start=start,
                        end=start + length,
                        strand=".",
                        sequence_length=length,
                    )
                    requests.append(current)
                if (
                    not current["start"]
                    <= row.profile_start
                    < row.profile_end
                    <= current["end"]
                ):
                    raise ValueError("Region outside prediction interval")
                assignment.append(
                    dict(
                        region=int(row.region),
                        request=current["request"],
                        profile_start=int(row.profile_start),
                        profile_end=int(row.profile_end),
                    )
                )
        return dict(
            requests=requests,
            region_assignment=assignment,
            regions=len(frame),
            windows=len(requests),
        )

    manifest = dict(
        assembly="GRCh38",
        ontology="EFO:0002067",
        output_types=["ATAC", "CHIP_HISTONE", "CHIP_TF"],
        chromosome_sizes=dict(
            url=url, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        ),
        missing_only=plan(regions[~regions.AG_available]),
        coherent_replacement=plan(regions),
        required_before_execution=[
            "Configured AlphaGenome API credential",
            "Explicit model version and SDK revision",
            "Retrieved actual K562 channel metadata and canonical protein mapping",
        ],
        storage="Stream each result into its assigned 16-bin region crops; retain track metadata, model version and hashes. Do not retain unrelated 1-Mb outputs.",
        compatibility="Do not assume the historical306 binding channels exist in the new model. Regenerate coherent local+distal features and refit FIT-only normalization.",
        predictions_requested=False,
    )
    (args.out / "AG_acquisition_plan.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                k: {s: manifest[k][s] for s in ("regions", "windows")}
                for k in ("missing_only", "coherent_replacement")
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
