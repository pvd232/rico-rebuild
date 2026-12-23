"""Replay archived P8 scores and check fixed-capacity graph packing on one CUDA device."""

import hashlib
import io
import json
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import cast, override

import numpy as np
import torch
from torch import Tensor, nn

from resident_decoder import spectral_clip
from resident_graph import (
    EdgeTable,
    encode_padded,
    fixed_edge_slots,
    pack_rows,
    padded_topology,
)
from resident_predictor import student_pass
from resident_score import export_scalars, residual_bank, score_frozen
from resident_teacher import all_cell_bank, train_farthest192

FROZEN_PREDICTIONS = {
    "123464": (
        "01MAHJ0M0RYE8T5JTNZNRGJJR0",
        "794715881ee41b2772c19e53adcc8564e867bbb8edfad53b8355166b60c95f92",
        "7f4a502f67a01aa3b1c75b31eb3260cc3769066d107f9e4e8c36d57113caf811",
    ),
    "123465": (
        "01MAHGYPZBMJBKE9RQK8R3QGHR",
        "dc5b6946cedf2f2eb731503cea410193e2bbc6d6bf154574cc3f4ceff74c5343",
        "3e7de61d6cf8c3b33b4434b184fae8490f9613c2f996a7835a00eb787b5714d3",
    ),
    "123466": (
        "01MAHJ0M0R0CHCDZQ8TXBVYVAJ",
        "433fa61b56759197624ad34ccc0ee9a256ee62720e99244916e2a795790610a3",
        "8ebefd21ee4b2ed9d74fe72dde0575bf93c0dcf580236271e5616a7105df184c",
    ),
}


def member(archive: tarfile.TarFile, name: str) -> bytes:
    handle = archive.extractfile(name)
    if handle is None:
        raise ValueError(f"Missing packet file {name}")
    with handle:
        return handle.read()


def prediction_bytes(packet: bytes, expected_digest: str) -> bytes:
    with tarfile.open(fileobj=io.BytesIO(packet)) as archive:
        evidence = member(archive, "evidence.tgz")
    with tarfile.open(fileobj=io.BytesIO(evidence)) as archive:
        manifest = {
            path: digest
            for digest, path in map(str.split, member(archive, "receipt.sha").decode().splitlines())
        }
        raw = member(archive, "predictions.npz")
    if hashlib.sha256(raw).hexdigest() != expected_digest or manifest["predictions.npz"] != expected_digest:
        raise ValueError("Archived P8 prediction digest differs")
    return raw


def replay(device: torch.device) -> dict[str, torch.Tensor]:
    """Resolve frozen predictions, align the held axes, and reduce on CUDA."""
    results = {}
    with np.load("hold.npz", allow_pickle=False) as ref:
        genes = tuple(ref["genes"].astype(str))
    with zipfile.ZipFile("replicas.zip") as archive:
        jobs = json.loads(archive.read("jobs.json"))
        for seed, (dispatch, p7, dropout) in FROZEN_PREDICTIONS.items():
            if jobs[seed]["run"] != dispatch:
                raise ValueError("Dispatch differs from the verified P8 run")
            for arm, digest in (("p7", p7), ("dropout", dropout)):
                prefix = f"{seed}/{arm}"
                trial = json.loads(archive.read(f"{prefix}/trial.json"))
                if trial["router"] != arm or trial["seed"] != int(seed) or trial["stop"] != 16:
                    raise ValueError("Unexpected archived P8 arm, seed, or epoch")
                if arm not in jobs[seed]["arms"]:
                    raise ValueError("Arm is absent from the frozen dispatch")
                raw = prediction_bytes(archive.read(f"{prefix}/packet.tar"), digest)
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
    torch.ops.aten._assert_async.msg(
        (top["root_first"] == torch.tensor([1, 4, 7], device=device)).all(), "Graph roots differ"
    )
    for layer, expected_destinations in zip(
        top["packed_edges"], ([0, 1, 2, 3, 4, 7, 7], [0, 0, 0, 1, 1, 2, 2]), strict=True
    ):
        dest = cast(Tensor, layer["dst"])
        torch.ops.aten._assert_async.msg(
            (dest == torch.tensor(expected_destinations, device=device)).all(),
            "Padded layer destinations differ",
        )

    def sum_attention(
        layer: int, source: Tensor, target: Tensor,
        edges: dict[str, Tensor | int | tuple[bool, ...]], gene_kind: Tensor,
    ) -> Tensor:
        source_rows, destination = cast(Tensor, edges["src"]), cast(Tensor, edges["dst"])
        return target.index_add(0, destination, source[source_rows])

    seeds = torch.arange(8, device=device, dtype=torch.float32)[:, None]
    output = encode_padded(top, seeds, torch.zeros((1, 1), device=device), 6, sum_attention)
    torch.ops.aten._assert_async.msg(
        (output[:, 0] == torch.tensor([8, 22], device=device)).all(),
        "Dummy graph nodes affected real roots",
    )


class TeacherProbe(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.projection = nn.Linear(4, 2, device=device)

    @override
    def forward(self, identity: Tensor, bag: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        mean = (bag * mask[..., None]).sum(1) / mask.sum(1)[:, None]
        output = self.projection(identity + mean)
        return output, output


def update_probe(device: torch.device) -> None:
    """Exercise CUDA teacher and student updates without per-step exports."""
    rng = torch.Generator(device=device).manual_seed(123466)
    identity = torch.randn(129, 4, device=device, generator=rng)
    cells = torch.randn(258, 4, device=device, generator=rng)
    offsets = torch.arange(130, device=device) * 2
    farthest = torch.zeros((129, 192), device=device, dtype=torch.long)
    teacher = TeacherProbe(device)
    optimizer = torch.optim.AdamW(teacher.parameters(), fused=True)
    train_farthest192(
        identity, cells, offsets, farthest, teacher, optimizer,
        lambda key, coeff, rows: (key + coeff - identity[rows, :2]).square().mean(),
        123466, 26,
    )
    keys = all_cell_bank(identity, cells, offsets, teacher, ((129, 2),))
    student = nn.ModuleDict({"predictor": nn.Linear(4, 2, device=device)})
    gain = nn.Parameter(torch.ones(2, device=device))
    student.register_parameter("gain", gain)
    student_opt = torch.optim.AdamW(student["predictor"].parameters(), fused=True)
    gain_opt = torch.optim.Adam([gain], fused=True)

    def loss(rows: Tensor, hidden: Tensor, step: int) -> Tensor:
        torch.ops.aten._assert_async.msg(hidden[rows].all(), "The student donor mask leaked")
        expected_step = 29 <= step <= 30
        if not expected_step:
            raise ValueError("Unexpected training dropout step")
        return (student["predictor"](identity[rows]) * gain - keys[rows]).square().mean()

    student_pass(student, student_opt, gain_opt, gain, loss, lambda: None, 129, 123466, 15)
    torch.ops.aten._assert_async.msg(gain.isfinite().all(), "Nonfinite student update")


def projection_probe(device: torch.device) -> None:
    columns = torch.eye(64, 32, device=device, dtype=torch.float64)
    responses = torch.ones((8, 64), device=device, dtype=torch.float64)
    residual = residual_bank(responses, columns)
    torch.ops.aten._assert_async.msg(
        ((residual[:, :32] == 0).all() & (residual[:, 32:] == 1).all()),
        "FIT response projection differs",
    )
    projected, original_norm = spectral_clip(2 * columns)
    torch.ops.aten._assert_async.msg(
        ((projected == 1.5 * columns).all() & (original_norm == 2)),
        "Tall process projection differs",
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
        update_probe(device)
        projection_probe(device)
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
        "synthetic_teacher_student_updates": "completed",
        "archived_scores": export_scalars(scores),
    }))


if __name__ == "__main__":
    main()
