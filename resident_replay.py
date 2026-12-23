"""Replay archived P8 scores and check fixed-capacity graph packing on one CUDA device."""

import hashlib
import io
import json
import tarfile
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch

from resident_graph import EdgeTable, fixed_edge_slots, pack_rows, padded_topology
from resident_score import export_scalars, score_frozen


def member(archive: tarfile.TarFile, name: str) -> bytes:
    handle = archive.extractfile(name)
    if handle is None:
        raise ValueError(f"Missing packet file {name}")
    with handle:
        return handle.read()


def prediction_bytes(packet: bytes) -> bytes:
    with tarfile.open(fileobj=io.BytesIO(packet)) as archive:
        evidence = member(archive, "evidence.tgz")
    with tarfile.open(fileobj=io.BytesIO(evidence)) as archive:
        manifest = {
            path: digest
            for digest, path in map(str.split, member(archive, "receipt.sha").decode().splitlines())
        }
        raw = member(archive, "predictions.npz")
    if hashlib.sha256(raw).hexdigest() != manifest["predictions.npz"]:
        raise ValueError("Archived P8 prediction digest differs")
    return raw


def replay(device: torch.device) -> dict[str, torch.Tensor]:
    """Resolve frozen predictions, align the held axes, and reduce on CUDA."""
    results = {}
    with np.load("hold.npz", allow_pickle=False) as ref:
        genes = tuple(ref["genes"].astype(str))
    with zipfile.ZipFile("replicas.zip") as archive:
        jobs = json.loads(archive.read("jobs.json"))
        for seed in ("123464", "123465", "123466"):
            for arm in ("p7", "dropout"):
                prefix = f"{seed}/{arm}"
                trial = json.loads(archive.read(f"{prefix}/trial.json"))
                if trial["router"] != arm or trial["seed"] != int(seed) or trial["stop"] != 16:
                    raise ValueError("Unexpected archived P8 arm, seed, or epoch")
                if arm not in jobs[seed]["arms"]:
                    raise ValueError("Arm is absent from the frozen dispatch")
                raw = prediction_bytes(archive.read(f"{prefix}/packet.tar"))
                with np.load(io.BytesIO(raw), allow_pickle=False) as result:
                    for split in ("tune", "hold"):
                        score = score_frozen(
                            split, Path(f"{split}.npz"),
                            torch.as_tensor(result[split], device=device).unsqueeze(0),
                            tuple(result[f"{split}_names"].astype(str)), genes,
                        )
                        results[f"{seed}/{arm}/{split}"] = score[0]
    for split in ("tune", "hold"):
        for arm in ("p7", "dropout"):
            results[f"mean/{arm}/{split}"] = torch.stack(
                [results[f"{seed}/{arm}/{split}"] for seed in ("123464", "123465", "123466")]
            ).mean()
    return results


def graph_probe(device: torch.device) -> None:
    pointer = torch.tensor([0, 2, 2, 5, 6], device=device)
    roots = torch.tensor([2, 0, 1], device=device)
    packed = pack_rows(pointer, roots, 7)
    indices = torch.tensor([2, 3, 4, 0, 1, 0, 0], device=device)
    valid = torch.tensor([True, True, True, True, True, False, False], device=device)
    torch.ops.aten._assert_async.msg(
        ((packed.indices == indices) & (packed.valid == valid)).all(), "Graph CSR order differs"
    )
    positions = torch.arange(6, device=device)
    src, dst = fixed_edge_slots(
        packed, positions, positions, packed.offsets, packed.offsets, 6, 6,
    )
    expected = torch.tensor([2, 3, 4, 3, 4, 6, 6], device=device)
    torch.ops.aten._assert_async.msg(
        ((src == expected) & (dst == expected)).all(), "Padding escaped the dummy graph output"
    )

    local = torch.tensor([0, 1, 0, 1, 2, 0], device=device)
    zero = torch.zeros_like(local)
    prior = torch.ones(6, device=device)
    first = EdgeTable(pointer, local, local, prior, zero, zero, 7, (True,) * 12)
    second = EdgeTable(pointer, local, zero, prior, zero, zero, 7, (True,) * 12)
    top = padded_topology(
        roots[:2], positions, pointer, local, pointer,
        torch.tensor([1, 0, 1, 0], device=device), (first, second), 7, 7,
    )
    root_first, layers = top["root_first"], top["packed_edges"]
    if not isinstance(root_first, torch.Tensor) or not isinstance(layers, list):
        raise TypeError("Expected a resident graph pack")
    torch.ops.aten._assert_async.msg(
        (root_first == torch.tensor([1, 4, 7], device=device)).all(), "Graph roots differ"
    )
    for layer, expected_destinations in zip(
        layers, ([0, 1, 2, 3, 4, 7, 7], [0, 0, 0, 1, 1, 2, 2]), strict=True
    ):
        dest = layer["dst"]
        if not isinstance(dest, torch.Tensor):
            raise TypeError("Expected a CUDA destination tensor")
        torch.ops.aten._assert_async.msg(
            (dest == torch.tensor(expected_destinations, device=device)).all(),
            "Padded layer destinations differ",
        )


def main() -> None:
    device = torch.device("cuda:0")
    device_name = torch.cuda.get_device_name(device)
    if "RTX PRO 6000" not in device_name:
        raise RuntimeError(device_name)
    torch.cuda.init()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as trace:
        graph_probe(device)
        scores = replay(device)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trace.json"
        trace.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
    kernels = sum(event.get("cat") == "kernel" for event in events)
    transfers = sum("dtoh" in event.get("name", "").lower() for event in events)
    if not kernels or transfers:
        raise RuntimeError(f"Resident scoring check failed: {kernels=}, {transfers=}")
    print(json.dumps({
        "gpu": device_name,
        "cuda_kernels": kernels,
        "device_to_host_copies_before_export": transfers,
        "archived_scores": export_scalars(scores),
    }))


if __name__ == "__main__":
    main()
