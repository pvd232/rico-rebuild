"""CUDA-only spectral projection for the P7 response decoder."""

from importlib import import_module
from typing import Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as F

triton = import_module("triton")
tl = import_module("triton.language")
libdevice = import_module("triton.language.extra.cuda.libdevice")


class CalibratedDecoder(Protocol):
    basis: Tensor
    factor_scale: Tensor
    output_scale: Tensor
    input: nn.Linear
    output: nn.Linear


@triton.jit
def _jacobi(
    gram_ptr: tl.tensor, vectors_ptr: tl.tensor, values_ptr: tl.tensor, residual_ptr: tl.tensor,
    done_ptr: tl.tensor, N: tl.constexpr, SWEEPS: tl.constexpr, CHECK_DONE: tl.constexpr,
) -> None:
    """Apply disjoint Jacobi rotations in a round-robin schedule."""
    i = tl.arange(0, N)
    row = i[:, None]
    col = i[None, :]
    offsets = row * N + col
    diagonal = row == col
    gram = tl.load(gram_ptr + offsets)
    sweeps = SWEEPS
    if CHECK_DONE:
        done = tl.load(done_ptr)
        sweeps = tl.where(done, 0, SWEEPS)
        gram = tl.where(done, 0.0, gram)
    vectors = diagonal.to(tl.float64)
    for _ in tl.range(sweeps):
        for round_id in tl.range(N - 1):
            other = tl.where(
                i == N - 1, round_id,
                tl.where(i == round_id, N - 1, (2 * round_id - i + N - 1) % (N - 1)),
            )
            columns = tl.broadcast_to(other[None, :], (N, N))
            rows = tl.broadcast_to(other[:, None], (N, N))
            d = tl.sum(tl.where(diagonal, gram, 0.0), axis=0)
            b = tl.sum(tl.where(row == other[None, :], gram, 0.0), axis=0)
            b = (b + tl.gather(b, other, 0)) * 0.5
            delta = tl.gather(d, other, 0) - d
            sign = tl.where((delta > 0) | ((delta == 0) & (i < other)), 1.0, -1.0)
            denom = tl.abs(delta) + libdevice.sqrt(delta * delta + 4.0 * b * b)
            tangent = 2.0 * b * sign / tl.where(denom == 0, 1.0, denom)
            cosine = 1.0 / libdevice.sqrt(1.0 + tangent * tangent)
            sine = cosine * tangent
            gram = gram * cosine[None, :] - tl.gather(gram, columns, 1) * sine[None, :]
            gram = gram * cosine[:, None] - tl.gather(gram, rows, 0) * sine[:, None]
            gram = tl.where(row == other[None, :], 0.0, gram)
            vectors = (
                vectors * cosine[None, :] - tl.gather(vectors, columns, 1) * sine[None, :]
            )
    values = tl.sum(tl.where(diagonal, gram, 0.0), axis=0)
    residual = tl.max(tl.sum(tl.where(diagonal, 0.0, tl.abs(gram)), axis=0), axis=0)
    tl.store(vectors_ptr + offsets, vectors)
    tl.store(values_ptr + i, values)
    tl.store(residual_ptr, residual)


def _spectrum(weight: Tensor, done: Tensor | None) -> tuple[Tensor, Tensor]:
    size = weight.shape[0]
    if weight.device.type != "cuda" or weight.dtype != torch.float64 or not 1 <= size <= 64:
        raise ValueError("Expected a CUDA float64 matrix with at most 64 rows")
    gram = (weight @ weight.T).contiguous()
    if size == 1:
        return gram.new_ones((1, 1)), gram.flatten().clamp_min(0).sqrt()
    padded = triton.next_power_of_2(size)
    if padded != size:
        gram = F.pad(gram, (0, padded - size, 0, padded - size))
    vectors = torch.empty_like(gram)
    values = gram.new_empty(padded)
    residual = gram.new_empty(())
    _jacobi[(1,)](
        gram, vectors, values, residual, residual if done is None else done,
        padded, 12, done is not None, num_warps=8,
    )
    bound = values.abs().amax().clamp_min(1) * 1e-10
    torch.ops.aten._assert_async.msg(residual <= bound, "Decoder eigensolver failed to converge")
    return vectors[:size], values.clamp_min(0).sqrt()


def spectral_clip(
    weight: Tensor, maximum: float = 1.5, *, done: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return the Frobenius projection and original spectral norm on CUDA."""
    transposed = weight.shape[0] > weight.shape[1]
    matrix = weight.T if transposed else weight
    vectors, values = _spectrum(matrix, done)
    attenuation = (values - maximum).clamp_min(0) / values.clamp_min(1e-30)
    excess = (vectors * attenuation[None]) @ (vectors.T @ matrix)
    projected = matrix - excess
    return projected.T if transposed else projected, values.amax()


def constrain_decoder(
    input_weight: Tensor, output_weight: Tensor, target: Tensor, response_rank: int,
) -> tuple[Tensor, Tensor]:
    """Enforce the same spectral and unit-gain constraints as the P7 decoder."""
    raw_input, raw_output = input_weight.double(), output_weight.double()
    clipped_input, _ = spectral_clip(raw_input)
    clipped_output, _ = spectral_clip(raw_output)
    weight = (input_weight - (raw_input - clipped_input).to(input_weight.dtype)).double()
    clipped_output = (output_weight - (raw_output - clipped_output).to(output_weight.dtype))
    clipped_output_fp64 = clipped_output.double()
    odd = (0.5 * (clipped_output_fp64[:, :64] - clipped_output_fp64[:, 64:])).flatten()
    squared = odd.square().sum()
    torch.ops.aten._assert_async.msg(squared >= 1e-12, "Degenerate odd output map")
    converged = torch.zeros((), dtype=torch.bool, device=weight.device)
    for _ in range(32):
        factors = weight[:, :response_rank]
        discrepancy = target - odd @ factors
        corrected = factors + odd[:, None] * discrepancy[None] / squared
        candidate = torch.cat((corrected, weight[:, response_rank:]), dim=1)
        clipped, norm = spectral_clip(candidate, done=converged)
        within_bound = norm <= 1.500002
        weight = torch.where(converged, weight, torch.where(within_bound, candidate, clipped))
        converged = converged | within_bound
    torch.ops.aten._assert_async.msg(converged, "Decoder spectral and gain constraints failed")
    return weight.to(input_weight.dtype), clipped_output


@torch.no_grad()
def constrain_resident(decoder: CalibratedDecoder) -> None:
    """Replace the calibrated projection while preserving the caller's field gain logic."""
    response_rank = decoder.basis.shape[1]
    target = torch.ones(response_rank, device=decoder.basis.device, dtype=torch.float64) / (
        decoder.factor_scale.double() * decoder.output_scale.double()
    )
    weight, output = constrain_decoder(
        decoder.input.weight, decoder.output.weight, target, response_rank,
    )
    decoder.input.weight.copy_(weight)
    decoder.output.weight.copy_(output)
