"""Index and consolidate completed raw region crops; fit no preprocessing."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main(args):
    progress = json.loads((args.out / "cache/progress.json").read_text())
    if progress["status"] != "complete":
        raise ValueError("Acquisition is incomplete")
    regions = pd.read_csv(args.out / "regions.tsv.gz", sep="\t").sort_values("region")
    metadata = json.loads((args.out / "K562_metadata.json").read_text())
    names, groups, native_stats = [], [], {}
    for group in ("atac", "chip_histone", "chip_tf"):
        tracks = metadata["outputs"][group]["tracks"]
        names.extend(row["name"] for row in tracks)
        groups.extend([group] * len(tracks))
        native_stats[group] = {"minimum": float("inf"), "maximum": float("-inf")}
    context = np.empty((len(regions), len(names), 16), np.float32)
    element = np.empty_like(context)
    index, present = [], set()
    lookup = {int(v): i for i, v in enumerate(regions.region)}
    for path in sorted((args.out / "cache/windows").glob("window_*.json")):
        receipt = json.loads(path.read_text())
        file = path.with_suffix(".npz")
        with np.load(file) as z:
            ids = z["region_ids"].tolist()
            if present.intersection(ids):
                raise ValueError("A region occurs in more than one assigned request")
            positions = [lookup[v] for v in ids]
            context[positions] = z["context_profiles"]
            element[positions] = z["element_profiles"]
            present.update(ids)
        index.extend(dict(region=v, window_file="cache/windows/" + file.name,
                          row_in_window=i, window_sha256=receipt["sha256"])
                     for i, v in enumerate(ids))
        for group, values in receipt["statistics"].items():
            native_stats[group]["minimum"] = min(native_stats[group]["minimum"], values["minimum"])
            native_stats[group]["maximum"] = max(native_stats[group]["maximum"], values["maximum"])
    if present != set(lookup):
        raise ValueError("Consolidation is missing assigned regions")
    path = args.out / "region_profiles.npz"
    with path.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(
            f, raw_context_profiles=context, raw_element_profiles=element,
            region_ids=regions.region.to_numpy(np.int64),
            chromosomes=regions.chr.to_numpy(str),
            element_bounds=regions[["start", "end"]].to_numpy(np.int64),
            context_bounds=regions[["profile_start", "profile_end"]].to_numpy(np.int64),
            channel_names=np.asarray(names), channel_groups=np.asarray(groups),
        )
    path.with_suffix(".partial").replace(path)
    pd.DataFrame(index).merge(regions, on="region", validate="one_to_one").sort_values("region").to_csv(
        args.out / "region_index.tsv.gz", sep="\t", index=False
    )
    summary = dict(
        acquisition=progress, raw_context_shape=list(context.shape), raw_element_shape=list(element.shape),
        normalization_fitted=False, training_performed=False, native_ranges=native_stats,
        consolidated_sha256=sha(path), consolidated_bytes=path.stat().st_size,
        native_bin_crops_retained=True, metadata_sha256=sha(args.out / "K562_metadata.json"),
        binding_mapping_sha256=sha(args.out / "K562_binding_mapping.json"),
        source_sha256=sha(Path(__file__)),
    )
    (args.out / "acquisition_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
