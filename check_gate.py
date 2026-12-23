"""Check the resident readout against the old field loop on one RTX."""

import hashlib
import json
import runpy
import sys
import tempfile
from pathlib import Path
from typing import Protocol

import torch
from torch.nn import functional as F

from resident_decoder import (
    CalibratedDecoder,
    constrain_decoder,
    constrain_resident,
    spectral_clip,
)
from resident_gate import field_indices, fields, gate
from resident_teacher import gather_cells, hidden_donors


class FrozenDecoder(CalibratedDecoder, Protocol):
    def constrain(self) -> None: ...

    def effective_weight(self) -> torch.Tensor: ...


def check(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    rng = torch.Generator(device=device).manual_seed(123466)
    sizes = (7, 3, 9, 18, 4, 5)
    idx, valid = field_indices(sizes, device)
    pooled = torch.randn(128, sum(sizes), device=device, generator=rng)
    weights = torch.randn(sum(sizes), 32, device=device, generator=rng)
    basis = torch.randn(5000, len(sizes) * 32, device=device, generator=rng)
    expected = torch.stack(
        [
            ((F.normalize(x, dim=1, eps=1e-8) @ w) @ b.T)
            for x, w, b in zip(
                pooled.split(sizes, 1), weights.split(sizes, 0), basis.chunk(len(sizes), 1),
                strict=True,
            )
        ],
        dim=-1,
    )
    batched = fields(pooled, weights, basis, idx, valid)
    logits = torch.randn(128, len(sizes), device=device, generator=rng, requires_grad=True)
    prediction = gate(logits, batched, cross=True, dropout_step=224)
    prediction.square().mean().backward()
    grad = logits.grad
    if grad is None:
        raise RuntimeError("Missing router gradient")
    max_error = (batched - expected).abs().amax()
    torch.ops.aten._assert_async.msg(max_error <= 3e-5, "Batched readout differs")
    torch.ops.aten._assert_async.msg(grad.isfinite().all(), "Nonfinite gate gradient")
    return max_error, grad.abs().amax()


def check_indices(device: torch.device) -> None:
    starts = torch.tensor([0, 2, 7, 8], device=device)
    values = torch.arange(8, device=device, dtype=torch.float32)[:, None]
    rows = torch.tensor([2, 1, 0], device=device)
    farthest = torch.tensor([[0, 1, 0], [6, 3, 4], [7, 0, 0]], device=device)
    bags, mask = gather_cells(values, starts, rows, torch.arange(3, device=device), farthest)
    expected = torch.tensor([[7, 0, 0], [6, 3, 4], [0, 1, 0]], device=device)
    valid = torch.tensor(
        [[True, False, False], [True, True, True], [True, True, False]], device=device
    )
    torch.ops.aten._assert_async.msg((bags[..., 0] == expected).all(), "FIT cell gather differs")
    torch.ops.aten._assert_async.msg((mask == valid).all(), "FIT cell padding differs")

    generator = torch.Generator(device=device).manual_seed(123466)
    selected = torch.tensor([7, 2, 8], device=device)
    hidden = hidden_donors(selected, 10, 5, generator)
    candidate = torch.tensor([0, 1, 3, 4, 5, 6, 9], device=device)
    generator.manual_seed(123466)
    extra = candidate[torch.randperm(7, device=device, generator=generator)[:2]]
    expected_hidden = torch.zeros_like(hidden)
    expected_hidden[torch.cat((selected, extra))] = True
    torch.ops.aten._assert_async.msg((hidden == expected_hidden).all(), "Donor draw differs")


def benchmark(device: torch.device) -> dict[str, float]:
    """Time the existing and batched field readouts with the real P7 dimensions."""
    sizes = (2623, 309, 51, 1422, 25, 72)
    idx, valid = field_indices(sizes, device)
    rng = torch.Generator(device=device).manual_seed(123466)
    pooled = torch.randn(128, sum(sizes), device=device, generator=rng)
    weights = torch.randn(sum(sizes), 32, device=device, generator=rng)
    basis = torch.randn(5000, len(sizes) * 32, device=device, generator=rng)

    def original() -> torch.Tensor:
        return torch.stack(
            [
                ((F.normalize(x, dim=1, eps=1e-8) @ w) @ b.T)
                for x, w, b in zip(
                    pooled.split(sizes, 1), weights.split(sizes, 0),
                    basis.chunk(len(sizes), 1), strict=True,
                )
            ],
            dim=-1,
        )

    def vectorized() -> torch.Tensor:
        return fields(pooled, weights, basis, idx, valid)

    for _ in range(8):
        original()
        vectorized()
    start = torch.cuda.Event(enable_timing=True)
    middle = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    repeats = 80
    start.record()
    for _ in range(repeats):
        original()
    middle.record()
    for _ in range(repeats):
        vectorized()
    end.record()
    end.synchronize()
    return {
        "reference_readout_ms": start.elapsed_time(middle) / repeats,
        "vectorized_readout_ms": middle.elapsed_time(end) / repeats,
    }


def check_decoder(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Project a dense decoder-sized matrix with analytically known singular values."""
    gain = torch.linspace(0.3, 3.3, 64, device=device, dtype=torch.float64)
    row = torch.arange(64, device=device)
    diagonal = torch.zeros((64, 134), device=device, dtype=torch.float64)
    diagonal[row, row] = diagonal[row, row + 64] = gain / 2**0.5
    bits = ((row[:, None] >> torch.arange(6, device=device)) & 1).double()
    orthogonal = (1 - 2 * ((bits @ bits.T).long() % 2)) / 8.0
    weight = orthogonal.double() @ diagonal
    actual, _ = spectral_clip(weight)
    expected = orthogonal.double() @ (diagonal * (1.5 / gain).clamp_max(1)[:, None])
    error = (actual - expected).abs().amax()
    torch.ops.aten._assert_async.msg(error < 1e-10, "Decoder projection differs")
    output = torch.zeros((1, 128), device=device, dtype=torch.float64)
    output[:, 0], output[:, 64] = 1, -1
    target = torch.full((128,), 0.02, device=device, dtype=torch.float64)
    projected, projected_out = constrain_decoder(weight, output, target, 128)
    odd = 0.5 * (projected_out[:, :64] - projected_out[:, 64:])
    gain_error = (odd @ projected[:, :128] - target).abs().amax()
    _, norm = spectral_clip(projected)
    torch.ops.aten._assert_async.msg(gain_error < 1e-10, "Decoder gain differs")
    torch.ops.aten._assert_async.msg(norm <= 1.500002, "Decoder spectral norm differs")
    return error, gain_error


def frozen_decoder(device: torch.device, seed: int) -> FrozenDecoder:
    """Load the original P7 decoder and install the resident constraint in isolation."""
    digests = {
        123464: "0623daa3aa43ebf39b638375f9817988031b087df4ff36386d91b0cc04a4ca6a",
        123465: "0deabc3eca518dd14d83897ea44ca6dd7a23fd3cd10a99cc626e091e8fc48794",
        123466: "66d8d3fd9829e1d84c3b02eb34fa04221c455beae957bd5173b884f4386e3d8c",
    }
    trial = "trial_p7" if seed == 123465 else f"replica_{seed}_p7"
    root = Path.home() / "p8" / trial / f"b_{seed}"
    source = root / "lib/rico/domain/mil/decoder.py"
    checkpoint = root / "initial.pt"
    expected = {
        source: "69488bea1ff45f7c105f1315aad103f51a781fe7cf6299b4b18849f74aadf5b8",
        checkpoint: digests[seed],
    }
    for path, digest in expected.items():
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected P7 input: {path.name}")
    classes = runpy.run_path(str(source))
    classes["CalibratedResponseDecoder"].constrain = constrain_resident
    state = torch.load(checkpoint, mmap=True, map_location=device, weights_only=True)
    decoder_state = {
        key.removeprefix("shared_decoder."): value
        for key, value in state.items()
        if key.startswith("shared_decoder.")
    }
    decoder = classes["FixedBasisDecoder"](decoder_state["basis"], 6)
    decoder.load_state_dict(decoder_state, strict=True)
    return decoder


@torch.no_grad()
def check_frozen_decoder(decoder: FrozenDecoder) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the real FixedBasisDecoder constraint on its frozen P7 weights."""
    rank = decoder.basis.shape[1]
    decoder.input.weight[:, :rank].mul_(1.002)
    decoder.constrain()
    input_weight = decoder.effective_weight().double()
    odd = 0.5 * (decoder.output.weight[:, :64] - decoder.output.weight[:, 64:]).double()
    factor_gain = (odd @ input_weight[:, :rank]) * decoder.factor_scale * decoder.output_scale
    error = (factor_gain - 1).abs().amax()
    _, norm = spectral_clip(input_weight)
    torch.ops.aten._assert_async.msg(error < 2e-5, "Frozen P7 decoder gain differs")
    torch.ops.aten._assert_async.msg(norm < 1.50001, "Frozen P7 decoder norm differs")
    return error, norm


def main(seed: int) -> None:
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_properties(device)
    if "RTX PRO 6000" not in gpu.name:
        raise RuntimeError(gpu.name)
    torch.use_deterministic_algorithms(True)
    torch.cuda.init()
    decoder = frozen_decoder(device, seed)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as trace:
        max_error, grad = check(device)
        check_indices(device)
        decoder_error, decoder_gain_error = check_decoder(device)
        frozen_gain_error, frozen_norm = check_frozen_decoder(decoder)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "trace.json"
        trace.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
    kernels = sum(event.get("cat") == "kernel" for event in events)
    d2h = [
        event["name"] for event in events
        if "dtoh" in event.get("name", "").lower()
        or "device to host" in event.get("name", "").lower()
    ]
    if not kernels or d2h:
        raise RuntimeError(f"Incomplete or nonresident trace: {kernels=}, {d2h=}")
    print(json.dumps({
        "gpu": gpu.name,
        "seed": seed,
        "cuda_kernels": kernels,
        "device_to_host_copies_before_scalar_export": len(d2h),
        "field_forward_max_abs_error": max_error.item(),
        "combined_gate_gradient_max_abs_value": grad.item(),
        "teacher_cell_gather_matches_reference": True,
        "withheld_donor_draw_matches_reference": True,
        "decoder_projection_max_abs_error": decoder_error.item(),
        "decoder_gain_max_abs_error": decoder_gain_error.item(),
        "frozen_p7_gain_max_abs_error": frozen_gain_error.item(),
        "frozen_p7_input_spectral_norm": frozen_norm.item(),
        **benchmark(device),
    }))


if __name__ == "__main__":
    main(int(sys.argv[1]))
