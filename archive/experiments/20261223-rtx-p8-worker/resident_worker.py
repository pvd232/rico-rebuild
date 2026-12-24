"""Run and profile one actual four-arm P8 seed on an RTX PRO 6000."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from resident_experiment import ARMS
from resident_inputs import load_p7
from resident_p7_fit import train_seed


def verify_trace(trace_path: Path, score_count: int) -> dict[str, int]:
    events = json.loads(trace_path.read_text())["traceEvents"]
    phases = ("p8_preparation", *(f"p8_fit/{arm}" for arm in ARMS), "p8_score/tune", "p8_score/hold")
    bounds = {
        event["name"]: (event["ts"], event["ts"] + event["dur"])
        for event in events
        if event.get("name") in (*phases, "p8_scalar_export") and "dur" in event
    }
    if len(bounds) != len(phases) + 1:
        raise RuntimeError("Missing required fit or score ranges in CUDA trace")
    kernels = [event["ts"] for event in events if event.get("cat") == "kernel"]
    coverage = {
        phase: sum(bounds[phase][0] <= timestamp < bounds[phase][1] for timestamp in kernels)
        for phase in phases
    }
    if not all(coverage.values()):
        raise RuntimeError(f"Missing CUDA execution inside required phases: {coverage}")
    export_start, export_end = bounds["p8_scalar_export"]
    copies = []
    for event in events:
        name = event.get("name", "").lower()
        if "dtoh" in name or "device to host" in name or "device -> pageable" in name:
            copies.append(event)
        elif event.get("cat") == "gpu_memcpy" and not any(
            kind in name for kind in ("htod", "dtod", "host to device", "device to device")
        ):
            raise RuntimeError(f"Unclassified CUDA transfer: {event}")
    if len(copies) != score_count or any(
        not export_start <= event["ts"] < export_end for event in copies
    ):
        raise RuntimeError(f"Unexpected CUDA downloads: {len(copies)} transfers, {score_count} scores")
    return coverage


def run(seed: int, directory: Path) -> None:
    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(device)
    if "RTX PRO 6000" not in name:
        raise RuntimeError(name)
    root = Path.home() / "p8"
    assets = load_p7(
        root / "g/corrected/work", root / "src/P74.npz", root / "g/string/arm/noise.npz", device,
    )
    references = {split: directory / f"{split}.npz" for split in ("tune", "hold")}
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    trace_path = directory / "cuda-trace.json"
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as trace:
        scores = train_seed(seed, assets, references)
    trace.export_chrome_trace(str(trace_path))
    coverage = verify_trace(trace_path, len(scores))
    with trace_path.open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    result = {
        "seed": seed, "gpu": name, "torch": torch.__version__, "epoch": 16,
        "seconds": time.monotonic() - started, "cuda_kernels_by_phase": coverage,
        "pre_export_device_to_host_copies": 0, "trace_sha256": sha, "scores": scores,
    }
    temporary = directory / "result.part"
    temporary.write_text(json.dumps(result, allow_nan=False))
    temporary.replace(directory / "result.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(123464, 123465, 123466))
    parser.add_argument("--job", type=Path, default=Path.cwd())
    args = parser.parse_args()
    run(args.seed, args.job)


if __name__ == "__main__":
    main()
