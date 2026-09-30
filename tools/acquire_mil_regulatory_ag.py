"""Acquire raw K562 regulatory crops without changing any MIL training assets.

Coordinates, native bins and metadata are retained so element and context can
be pooled independently. Predictions use one explicit ALL_FOLDS model choice.
This script performs no response-model training or feature normalization.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
import pandas as pd
from alphagenome.data import genome
from alphagenome.models import dna_client, dna_model


OUTPUTS = ("atac", "chip_histone", "chip_tf")
MODEL = "ALL_FOLDS"
ONTOLOGY = "EFO:0002067"
LOCAL = threading.local()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def write(path, value):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def secret(path):
    for line in path.read_text().splitlines():
        if line.startswith("ALPHA_GENOME_API_KEY="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise ValueError("AG credential is not configured")


def metadata_rows(frame):
    return json.loads(frame.to_json(orient="records"))


def client(key):
    if not hasattr(LOCAL, "client"):
        LOCAL.client = dna_client.create(
            key, model_version=dna_model.ModelVersion[MODEL], timeout=30
        )
    return LOCAL.client


def crop(track, start, end):
    """Keep whole native bins intersecting the requested half-open interval."""
    origin, resolution = int(track.interval.start), int(track.resolution)
    first = (int(start) - origin) // resolution
    last = (int(end) - origin + resolution - 1) // resolution
    if first < 0 or last > len(track.values) or last <= first:
        raise ValueError("Requested crop is outside the returned track")
    return np.asarray(track.values[first:last], dtype=np.float32), origin + first * resolution


def pool(values, origin, resolution, start, end):
    """Overlap-weighted mean of native bin values, in original track units.

ChIP is piecewise constant within its native 128-bp bins. These 16-bin views
do not imply base-resolution binding localization or convert units to counts.
"""
    boundaries = np.linspace(start, end, 17, dtype=np.float64)
    lo = origin + resolution * np.arange(len(values))
    hi = lo + resolution
    overlap = np.maximum(
        0, np.minimum(boundaries[1:, None], hi)
        - np.maximum(boundaries[:-1, None], lo)
    )
    weights = overlap / np.diff(boundaries)[:, None]
    return (weights @ values.astype(np.float64)).T.astype(np.float32)


def acquire(request, region_rows, metadata, key, folder, contract_sha):
    started = time.time()
    interval = genome.Interval(request["chromosome"], request["start"], request["end"])
    result = client(key).predict_interval(
        interval,
        organism=dna_model.Organism.HOMO_SAPIENS,
        ontology_terms=[ONTOLOGY],
        requested_outputs=[dna_client.OutputType[name.upper()] for name in OUTPUTS],
    )
    arrays = {
        "region_ids": region_rows.region.to_numpy(np.int64),
        "element_bounds": region_rows[["start", "end"]].to_numpy(np.int64),
        "context_bounds": region_rows[["profile_start", "profile_end"]].to_numpy(np.int64),
    }
    context, element, statistics = [], [], {}
    for name in OUTPUTS:
        track = getattr(result, name)
        actual = metadata_rows(track.metadata)
        if actual != metadata["outputs"][name]["tracks"]:
            raise ValueError(f"Returned {name} metadata differs from the pinned metadata")
        if track.interval.chromosome != request["chromosome"]:
            raise ValueError("Returned chromosome differs from request")
        resolution = int(track.resolution)
        native, starts, offsets, contexts, elements = [], [], [0], [], []
        for row in region_rows.itertuples():
            start = min(row.start, row.profile_start)
            end = max(row.end, row.profile_end)
            values, origin = crop(track, start, end)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"Invalid raw {name} values")
            native.append(values)
            starts.append(origin)
            offsets.append(offsets[-1] + len(values))
            contexts.append(pool(values, origin, resolution, row.profile_start, row.profile_end))
            elements.append(pool(values, origin, resolution, row.start, row.end))
        all_native = np.concatenate(native)
        arrays[name + "_native"] = all_native
        arrays[name + "_native_start"] = np.asarray(starts, np.int64)
        arrays[name + "_offsets"] = np.asarray(offsets, np.int64)
        arrays[name + "_resolution"] = np.asarray(resolution, np.int64)
        context.append(np.stack(contexts))
        element.append(np.stack(elements))
        statistics[name] = dict(
            resolution=resolution, tracks=all_native.shape[1],
            minimum=float(all_native.min()), maximum=float(all_native.max()),
            RMS=float(np.sqrt(np.mean(all_native.astype(np.float64) ** 2))),
        )
    arrays["context_profiles"] = np.concatenate(context, axis=1)
    arrays["element_profiles"] = np.concatenate(element, axis=1)
    path = folder / f"window_{request['request']:04d}.npz"
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as f:
        np.savez_compressed(f, **arrays)
    temporary.replace(path)
    receipt = dict(
        request=request, region_ids=arrays["region_ids"].tolist(),
        contract_sha256=contract_sha, file=path.name, bytes=path.stat().st_size,
        sha256=sha(path), seconds=time.time() - started, statistics=statistics,
        context_shape=list(arrays["context_profiles"].shape),
        finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    write(path.with_suffix(".json"), receipt)
    return receipt


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    folder = args.out / "windows"
    folder.mkdir(exist_ok=True)
    plan = json.loads(args.plan.read_text())["coherent_replacement"]
    metadata = json.loads(args.metadata.read_text())
    if metadata["model_version"] != MODEL or metadata["ontology"] != ONTOLOGY:
        raise ValueError("Metadata is for a different model or cell type")
    version = importlib.metadata.version("alphagenome")
    if version != metadata["sdk_version"]:
        raise ValueError("Installed SDK differs from the recorded SDK")
    regions = pd.read_csv(args.regions, sep="\t")
    row_by_id = regions.set_index("region", drop=False)
    assignment = pd.DataFrame(plan["region_assignment"])
    requests = {r["request"]: r for r in plan["requests"]}
    by_request = {
        int(k): row_by_id.loc[v.region].reset_index(drop=True)
        for k, v in assignment.groupby("request")
    }
    for request_id, rows in by_request.items():
        request = requests[request_id]
        lower = np.minimum(rows.start, rows.profile_start)
        upper = np.maximum(rows.end, rows.profile_end)
        if (lower < request["start"]).any() or (upper > request["end"]).any():
            raise ValueError("Element/context extends outside its assigned request")
    contract = dict(
        schema="rico.regulatory_ag_crops.v1", sdk_version=version,
        model_version=MODEL, model_weight_hash_exposed=False,
        ontology=ONTOLOGY, assembly="GRCh38", outputs=list(OUTPUTS),
        source_sha256=sha(Path(__file__)), metadata_sha256=sha(args.metadata),
        plan_sha256=sha(args.plan), regions_sha256=sha(args.regions),
        expected_windows=len(requests), expected_regions=len(regions),
        training_performed=False, normalization_performed=False,
        pooling="16 overlap-weighted means of native bin values; original API units",
        native_storage="Element/context union, including intersecting boundary bins",
        axis="region, channel, spatial_bin; channel groups ATAC, histone, binding",
        region_identity="Join by chromosome/start/end, not by row number across asset versions",
        usage_note="Current public API FAQ restricts training other ML models with outputs; resolve terms before MIL incorporation",
    )
    contract_path = args.out / "contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError("Output directory belongs to a different acquisition contract")
    write(contract_path, contract)
    contract_sha = sha(contract_path)
    complete = {}
    for p in folder.glob("window_*.json"):
        receipt = json.loads(p.read_text())
        path = folder / receipt["file"]
        if receipt["contract_sha256"] != contract_sha:
            raise ValueError("Saved window belongs to a different acquisition contract")
        if path.exists() and path.stat().st_size == receipt["bytes"]:
            complete[receipt["request"]["request"]] = receipt
    # Missing legacy coverage first; ordering never uses response labels.
    pending = sorted(
        (k for k in requests if k not in complete),
        key=lambda k: (-int((~by_request[k].AG_available).sum()), k),
    )
    if args.limit:
        pending = pending[:args.limit]
    key = secret(args.credential)
    started = time.time()
    failures = []

    def progress(status):
        covered = {g for r in complete.values() for g in r["region_ids"]}
        value = dict(
            status=status, windows_completed=len(complete), windows_total=len(requests),
            regions_completed=len(covered), regions_total=len(regions),
            previously_missing_regions_completed=int(
                regions.loc[regions.region.isin(covered), "AG_available"].eq(False).sum()
            ),
            bytes=sum(r["bytes"] for r in complete.values()),
            seconds_this_invocation=time.time() - started, failures=failures,
            contract_sha256=contract_sha,
            updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        write(args.out / "progress.json", value)
        print(json.dumps(value), flush=True)

    progress("running")
    iterator = iter(pending)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        active = {}

        def submit_one():
            k = next(iterator, None)
            if k is not None:
                future = pool.submit(acquire, requests[k], by_request[k], metadata, key, folder, contract_sha)
                active[future] = k

        for _ in range(args.workers):
            submit_one()
        while active:
            finished, _ = concurrent.futures.wait(active, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in finished:
                k = active.pop(future)
                try:
                    receipt = future.result()
                    complete[k] = receipt
                except Exception as error:
                    failures.append(dict(
                        request=k, error_type=type(error).__name__,
                        status_code=str(error.code()) if callable(getattr(error, "code", None)) else None,
                        message=str(error).replace(key, "[REDACTED]")[:1000],
                    ))
                if not failures:
                    submit_one()
                progress("stopping_after_error" if failures else "running")
    status = "complete" if len(complete) == len(requests) else "blocked" if failures else "paused_at_limit"
    progress(status)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--regions", type=Path, required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--credential", type=Path, default=Path.home()/".config/rico/credentials/alphagenome.env")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    main(p.parse_args())
