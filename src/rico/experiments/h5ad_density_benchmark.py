"""Matched dense and single-cell H5AD read benchmark using compact local fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, BinaryIO, cast

import anndata as ad
import h5py
import numpy as np
import scipy.sparse as sp
from viper import execution
from viper.artifact_values import Readable
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.metrics import FloatComparator, MetricDependency, measure, metric
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

from rico.data.fast_h5ad import FastH5ADLoader

N = 2048
WIDTH = 8563
START = 512
STOP = 1536
CASES = (
    "synthetic_dense",
    "synthetic_cell_density",
    "actual_cell_dense",
    "actual_cell_csr",
)


def dense_fixture(
    path: Path, x: np.ndarray, chunks: tuple[int, int], compression: str, opts: int
) -> None:
    ad.AnnData(shape=x.shape).write_h5ad(path)
    with h5py.File(path, "r+") as f:
        dataset = f.create_dataset(
            "X", data=x, chunks=chunks, compression=compression, compression_opts=opts
        )
        dataset.attrs["encoding-type"] = "array"
        dataset.attrs["encoding-version"] = "0.2.0"


def make_fixtures(source: Path, folder: Path) -> None:
    """Extract two disjoint contiguous blocks; all fixture reads have identical axes."""
    folder.mkdir(parents=True, exist_ok=True)
    with h5py.File(source, "r") as f:
        x = f["X"]
        if (
            not isinstance(x, h5py.Dataset)
            or x.shape[1] != WIDTH
            or x.dtype != np.float32
            or x.chunks is None
            or x.compression != "gzip"
        ):
            raise ValueError("Expected retained dense float32 gzip RICO atlas")
        middle = x.shape[0] // 2
        blocks = ((0, 1024), (middle, middle + 1024))
        actual = np.concatenate([x[a:b, :] for a, b in blocks], axis=0)
        chunks = x.chunks
        compression = x.compression
        opts = x.compression_opts
        source_details = {
            "label": "retained RICO slim H5AD",
            "shape": list(x.shape),
            "storage": "dense",
            "dtype": str(x.dtype),
            "chunks": list(chunks),
            "compression": compression,
            "compression_opts": opts,
            "sample_rows": blocks,
            "source_bytes": source.stat().st_size,
        }
    if not isinstance(opts, int):
        raise ValueError("Unexpected gzip config")
    rng = np.random.default_rng(123465)
    dense = rng.random(actual.shape, dtype=np.float32) + np.float32(0.01)
    masked = dense.copy()
    masked[actual == 0] = 0
    for name, values in zip(CASES[:3], (dense, masked, actual), strict=True):
        dense_fixture(folder / (name + ".h5ad"), values, chunks, compression, opts)
    ad.AnnData(X=sp.csr_matrix(actual)).write_h5ad(
        folder / (CASES[3] + ".h5ad"), compression=compression, compression_opts=opts
    )
    metadata = {
        "source": source_details,
        "fixture_shape": [N, WIDTH],
        "query_rows": [START, STOP],
        "query_columns": "all",
        "seed": 123465,
        "densities": {
            k: float(np.count_nonzero(v) / v.size)
            for k, v in zip(CASES[:3], (dense, masked, actual), strict=True)
        }
        | {CASES[3]: float(np.count_nonzero(actual) / actual.size)},
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def dense_array(value: object) -> np.ndarray:
    if sp.issparse(value):
        return np.asarray(cast(sp.csr_matrix, value).toarray(), dtype=np.float32)
    if not isinstance(value, np.ndarray):
        raise ValueError("Expected backed dense or sparse matrix")
    return np.asarray(value, dtype=np.float32)


def compare(path: Path | BinaryIO, repeats: int = 7) -> dict[str, Any]:
    """Compare explicit-index and contiguous-slice AnnData against the same Fast query."""
    rows = np.arange(START, STOP, dtype=np.int64)
    size = path.stat().st_size if isinstance(path, Path) else path.seek(0, 2)
    if not isinstance(path, Path):
        path.seek(0)
    with h5py.File(path, "r") as f:
        node = f["X"]
        details = {
            "storage": "dense" if isinstance(node, h5py.Dataset) else "csr",
            "shape": [
                int(n)
                for n in (
                    node.shape
                    if isinstance(node, h5py.Dataset)
                    else node.attrs["shape"]
                )
            ],
            "bytes": size,
            "chunks": list(node.chunks)
            if isinstance(node, h5py.Dataset) and node.chunks
            else None,
        }
    # AnnData forwards its input to h5py; both readers use the same checked stream backend.
    a = ad.read_h5ad(cast(Path, path), backed="r")
    try:
        with FastH5ADLoader(path) as fast:

            def explicit() -> np.ndarray:
                return dense_array(a[rows, :].X)

            def sliced() -> np.ndarray:
                return dense_array(a[START:STOP, :].X)

            def direct() -> np.ndarray:
                return fast.read_X_rows_cols(row_idx=rows)

            methods = {
                "anndata_indices": explicit,
                "anndata_slice": sliced,
                "fast": direct,
            }
            reference = explicit()
            np.testing.assert_array_equal(sliced(), reference)
            np.testing.assert_array_equal(direct(), reference)
            expected_hash = hashlib.sha256(reference.tobytes(order="C")).hexdigest()
            times: dict[str, list[float]] = {k: [] for k in methods}
            for repeat in range(repeats):
                order = list(methods)
                order = order[repeat % 3 :] + order[: repeat % 3]
                for key in order:
                    tick = perf_counter()
                    result = methods[key]()
                    elapsed = perf_counter() - tick
                    times[key].append(elapsed * 1000)
                    if (
                        hashlib.sha256(result.tobytes(order="C")).hexdigest()
                        != expected_hash
                    ):
                        raise ValueError("Reader output changed")
            med = {k: median(v) for k, v in times.items()}
            return {
                **details,
                "query_shape": list(reference.shape),
                "output_dtype": str(reference.dtype),
                "query_density": float(np.count_nonzero(reference) / reference.size),
                "output_sha256": expected_hash,
                "exact_values": True,
                "warm_ms": times,
                "median_ms": med,
                "speedup_vs_indices": med["anndata_indices"] / med["fast"],
                "speedup_vs_slice": med["anndata_slice"] / med["fast"],
            }
    finally:
        a.file.close()


@metric(metric_id="actual_dense_h5ad_slice_speedup")
def speedups(results: Readable) -> float:
    """Verify the observed fair-slice speedup from saved median times."""
    cases = json.loads(results.read_bytes())["cases"]
    for case in cases.values():
        if not case["exact_values"] or case["query_shape"] != [1024, 8563]:
            raise ValueError("H5AD benchmark data mismatch")
        for baseline in ("anndata_indices", "anndata_slice"):
            key = (
                "speedup_vs_indices"
                if baseline == "anndata_indices"
                else "speedup_vs_slice"
            )
            if case["median_ms"][baseline] / case["median_ms"]["fast"] != case[key]:
                raise ValueError("Recorded ratio differs")
    if (
        cases["actual_cell_dense"]["output_sha256"]
        != cases["actual_cell_csr"]["output_sha256"]
    ):
        raise ValueError(
            "Physical layouts do not represent the same actual cell matrix"
        )
    return float(cases["actual_cell_dense"]["speedup_vs_slice"])


@build(config=BuildConfig)
def checkin_timing_result(context: StageContext[BuildConfig]) -> None:
    """Check in the exact timing output of a succeeded stage whose later metric failed."""
    import yaml

    observed = context.input_file("observed").read_bytes()
    spec = context.input_file("resolved_stage").read_bytes()
    invocation = context.input_file("invocation").read_bytes()
    attempt = context.input_file("attempt").read_bytes()
    terminal = context.input_file("terminal").read_bytes()

    def h(x: bytes) -> str:
        return hashlib.sha256(x).hexdigest()

    stage_result = yaml.safe_load(spec)
    attempted = yaml.safe_load(attempt)
    completed = yaml.safe_load(terminal)
    inv = yaml.safe_load(invocation)
    member = stage_result["artifacts"]["results"]["file"]
    if (
        member["sha256"] != h(observed)
        or member["bytes"] != len(observed)
        or inv["outcome"] != "succeeded"
        or completed["status"] != "failed"
        or attempted["failure"]["message"]
        != "metric 'fast_h5ad_speedups' invocation failed"
    ):
        raise ValueError("Original timing stage evidence differs")
    if (
        attempted["resolved_stages"][0]["resolved_spec"]["sha256"] != h(spec)
        or attempted["invocations"][0]["sha256"] != h(invocation)
        or completed["attempts"][0]["sha256"] != h(attempt)
    ):
        raise ValueError("Original timing evidence references differ")
    context.outputs["results"].write_bytes(observed)
    context.outputs["receipt"].write_text(
        json.dumps(
            {
                "original_run": "01MAM0WE29BH4M6E6X0BTF3GV0",
                "original_stage": "h5ad_density_comparison",
                "timing_invocation": "succeeded",
                "original_terminal": "failed during subsequent metric invocation",
                "results_sha256": h(observed),
                "source_attempt_sha256": h(attempt),
                "source_terminal_sha256": h(terminal),
                "source_stage_sha256": h(spec),
                "source_invocation_sha256": h(invocation),
                "repeated_timing": False,
            },
            indent=2,
        )
        + "\n"
    )


def run_checkin(root: Path, folder: Path) -> Path:
    measure_result = measure(
        speedups,
        dependencies=(
            MetricDependency(
                source="artifact", name="results", data_role=DataRole.BENCHMARK
            ),
        ),
        comparator=FloatComparator(mode="exact"),
    )
    files = {
        "observed": "results.json",
        "resolved_stage": "resolved_stage.yaml",
        "invocation": "invocation.yaml",
        "attempt": "attempt.yaml",
        "terminal": "terminal.yaml",
    }
    decl = stage(
        checkin_timing_result,
        stage_id="checkin_h5ad_density_comparison",
        inputs={
            k: input(k, path=(folder / f).as_posix(), data_role=DataRole.TEST)
            for k, f in files.items()
        },
        outputs={
            "results": output(
                relative_path="results.json", data_role=DataRole.BENCHMARK
            ),
            "receipt": output(
                relative_path="receipt.json", data_role=DataRole.BENCHMARK
            ),
        },
        computations=(measure_result,),
        file_access="declared",
        reuse="never",
    )
    return execution.run(
        plan(stage=decl, output="results", framework="numpy"), root=root
    ).path


@build(config=BuildConfig)
def benchmark(context: StageContext[BuildConfig]) -> None:
    metadata = json.loads(context.input_file("metadata").read_bytes())
    results = {}
    for name in CASES:
        with context.input_file(name).open() as stream:
            results[name] = compare(stream)
        print(name, json.dumps(results[name]), flush=True)
    payload = {
        "metadata": metadata,
        "host": {
            "system": platform.system(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "versions": {k: version(k) for k in ("anndata", "h5py", "scipy", "numpy")},
        "protocol": "warm open handles; one precheck/warm read per method; rotate timing order; 7 samples; hash every output outside timing; excludes open/axis initialization",
        "cases": results,
    }
    context.outputs["results"].write_text(json.dumps(payload, indent=2) + "\n")


def run(root: Path, folder: Path) -> Path:
    measurement = measure(
        speedups,
        dependencies=(
            MetricDependency(
                source="artifact", name="results", data_role=DataRole.BENCHMARK
            ),
        ),
        comparator=FloatComparator(mode="exact"),
    )
    bindings = {
        k: input(k, path=(folder / (k + ".h5ad")).as_posix(), data_role=DataRole.TEST)
        for k in CASES
    }
    bindings["metadata"] = input(
        "metadata", path=(folder / "metadata.json").as_posix(), data_role=DataRole.TEST
    )
    decl = stage(
        benchmark,
        stage_id="h5ad_density_comparison",
        inputs=bindings,
        outputs={
            "results": output(
                relative_path="results.json", data_role=DataRole.BENCHMARK
            )
        },
        computations=(measurement,),
        file_access="declared",
        reuse="never",
    )
    return execution.run(
        plan(stage=decl, output="results", framework="numpy"), root=root
    ).path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.source is not None:
        make_fixtures(args.source, root / args.fixtures)
    if not args.prepare_only:
        print(run(root, args.fixtures), flush=True)


if __name__ == "__main__":
    main()
