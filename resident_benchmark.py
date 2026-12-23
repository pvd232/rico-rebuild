"""Compare old and resident P7 field math on the same RTX with zero optimizer steps."""

import json
import statistics
import tempfile
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor

from resident_decoder import constrain_decoder, spectral_clip
from resident_gate import field_indices, fields, gate, training_fields

SIZES = (2623, 309, 51, 1422, 25, 72)


def timing(operation: Callable[[], object], repeats: int) -> float:
    """Return milliseconds per operation measured by CUDA events."""
    first = torch.cuda.Event(enable_timing=True)
    last = torch.cuda.Event(enable_timing=True)
    first.record()
    for _ in range(repeats):
        operation()
    last.record()
    last.synchronize()
    return first.elapsed_time(last) / repeats


def median_timings(functions: dict[str, Callable[[], object]]) -> dict[str, float]:
    """Alternate timing order to limit warmup and clock bias."""
    samples: dict[str, list[float]] = {name: [] for name in functions}
    for function in functions.values():
        function()
    for reverse in (False, True, False, True, False):
        ordered = reversed(tuple(functions)) if reverse else iter(functions)
        for name in ordered:
            samples[name].append(timing(functions[name], 25))
    return {name: statistics.median(values) for name, values in samples.items()}


def readout(device: torch.device, batch: int) -> dict[str, float]:
    """Time the P7 readout before and after batching, and the combined gate."""
    rng = torch.Generator(device=device).manual_seed(123466)
    index, valid = field_indices(SIZES, device)
    features = torch.randn(
        batch, sum(SIZES), generator=rng, device=device, requires_grad=True,
    )
    weights = torch.randn(
        sum(SIZES), 32, generator=rng, device=device, requires_grad=True,
    )
    basis = torch.randn(5000, 192, generator=rng, device=device, requires_grad=True)
    logits = torch.randn(batch, 6, generator=rng, device=device, requires_grad=True)
    scale = features.new_ones(6)

    def apply(raw: Tensor, *, combined: bool) -> Tensor:
        rms = raw.square().mean(1, keepdim=True).clamp_min(1e-20).sqrt()
        activity = raw / torch.maximum(rms, scale)
        value = gate(logits, activity, cross=combined, dropout_step=224 if combined else None)
        return activity * value[:, None, :]

    def old() -> Tensor:
        return apply(training_fields(features, weights, basis, SIZES), combined=False)

    def new() -> Tensor:
        return apply(fields(features, weights, basis, index, valid), combined=False)

    def cross_dropout() -> Tensor:
        return apply(fields(features, weights, basis, index, valid), combined=True)

    def unpadded_cross_dropout() -> Tensor:
        return apply(training_fields(features, weights, basis, SIZES), combined=True)

    def with_grad(operation: Callable[[], Tensor]) -> Callable[[], tuple[Tensor, ...]]:
        def step() -> tuple[Tensor, ...]:
            return torch.autograd.grad(
                operation().square().mean(), (features, weights, basis, logits)
            )
        return step

    functions = {
        "old_p7": old,
        "padded_p7": new,
        "padded_cross_dropout": cross_dropout,
        "unpadded_cross_dropout": unpadded_cross_dropout,
    }
    return median_timings({name: with_grad(function) for name, function in functions.items()})


def decoder(device: torch.device) -> dict[str, float | int]:
    """Time the resident decoder constraint with a decoder-shaped CUDA input."""
    weight = torch.zeros(64, 134, device=device, dtype=torch.float64)
    row = torch.arange(64, device=device)
    gain = torch.linspace(0.4, 1.3, 64, device=device, dtype=torch.float64)
    weight[row, row] = weight[row, row + 64] = gain / 2**0.5
    output = torch.zeros(1, 128, device=device, dtype=torch.float64)
    output[:, 0], output[:, 64] = 1, -1
    target = torch.full((128,), 0.02, device=device, dtype=torch.float64)

    def constrain() -> tuple[Tensor, Tensor]:
        return constrain_decoder(weight, output, target, 128)

    constrain()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as trace:
        projected, projected_output = constrain()
        odd = 0.5 * (projected_output[:, :64] - projected_output[:, 64:])
        error = (odd @ projected[:, :128] - target).abs().amax()
        _, norm = spectral_clip(projected)
        torch.ops.aten._assert_async.msg((error < 1e-10) & (norm <= 1.500002), "Decoder constraint failed")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trace.json"
        trace.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
    kernels = sum(event.get("cat") == "kernel" for event in events)
    host_copies = sum(
        "dtoh" in event.get("name", "").lower()
        or "device to host" in event.get("name", "").lower()
        for event in events
    )
    if not kernels or host_copies:
        raise RuntimeError(f"Nonresident decoder trace: {kernels=}, {host_copies=}")
    return {
        "constraint_ms": statistics.median(timing(constrain, 3) for _ in range(3)),
        "device_to_host_copies": host_copies,
        "gain_max_abs_error": error.item(),
    }


def main() -> None:
    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(device)
    if "RTX PRO 6000" not in name:
        raise RuntimeError(name)
    torch.use_deterministic_algorithms(True)
    print(json.dumps({
        "gpu": name,
        "torch": torch.__version__,
        "optimizer_steps": 0,
        "field_forward_backward_ms": {
            "batch32": readout(device, 32),
            "batch128": readout(device, 128),
        },
        "resident_decoder": decoder(device),
    }))


if __name__ == "__main__":
    main()
