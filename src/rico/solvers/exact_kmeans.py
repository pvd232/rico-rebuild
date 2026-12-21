"""Order-independent GPU centroid reduction for finite nonnegative binary32."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import torch

LIMBS = 10
MASK = (1 << 32) - 1


@dataclass(frozen=True)
class PackedCandidates:
    """Store the two nonzero limb positions of each candidate program weight on CUDA."""

    values: torch.Tensor
    offset: torch.Tensor
    low: torch.Tensor
    high: torch.Tensor

    @classmethod
    def prepare(cls, values: torch.Tensor) -> PackedCandidates:
        """Decode u in x=u*2^-149 into disjoint integer limbs."""
        if values.ndim != 2 or values.dtype != torch.float32 or not values.is_cuda:
            raise ValueError("Expected a CUDA binary32 candidate matrix")
        n, p = values.shape
        if n < 1 or p < 1 or n >= 1 << 31:
            raise ValueError("Invalid candidate dimensions or accumulator bound")
        if not bool((torch.isfinite(values) & (values >= 0)).all().item()):
            raise ValueError("Expected finite nonnegative values")
        values = values.contiguous()
        words = values.view(torch.int32).to(torch.int64) & 0x7FFFFFFF
        exponent = (words >> 23) & 255
        mantissa = (words & 0x7FFFFF) | ((exponent != 0).to(torch.int64) << 23)
        shift = (exponent - 1).clamp_min(0)
        shifted = mantissa << (shift % 32)
        gene = torch.arange(p, dtype=torch.int64, device=values.device)
        offset = gene[None, :] * LIMBS + shift // 32
        return cls(values, offset, shifted & MASK, shifted >> 32)

    def sums(self, labels: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Reduce exact integer contributions into one uncarried limb bank.

        Each limb is bounded by n*(2^32-1) < 2^63, so atomic integer
        addition cannot overflow and its order cannot affect the result.
        """
        n, p = self.values.shape
        if (
            labels.shape != (n,)
            or labels.dtype != torch.int64
            or labels.device != self.values.device
        ):
            raise ValueError("Expected aligned CUDA int64 labels")
        if not 1 <= k <= n:
            raise ValueError("Invalid cluster count")
        if not bool(((labels >= 0) & (labels < k)).all().item()):
            raise ValueError("Cluster label outside domain")
        index = labels[:, None] * (p * LIMBS) + self.offset
        acc = torch.zeros(k * p * LIMBS, device=labels.device, dtype=torch.int64)
        acc.scatter_add_(0, index.flatten(), self.low.flatten())
        acc.scatter_add_(0, (index + 1).flatten(), self.high.flatten())
        counts = torch.bincount(labels, minlength=k)
        return acc.reshape(k, p, LIMBS), counts

    def centers(
        self, labels: torch.Tensor, k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Produce correctly rounded binary32 centroids from integer sums."""
        sums, counts = self.sums(labels, k)
        return round_centers(sums, counts), counts


def round_centers(sums: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    r"""Round S/count in units of 2^-149, using integer arithmetic only.

    Normalize the base-2^32 digits, divide by the integer cluster count,
    then use the discarded quotient bits and division remainder for
    round-to-nearest, ties-to-even. Empty clusters return zero.
    """
    carry = torch.zeros_like(sums[..., 0])
    digits: list[torch.Tensor] = []
    for i in range(LIMBS):
        v = sums[..., i] + carry
        digits.append(v & MASK)
        carry = v >> 32
    divisor = counts[:, None].clamp_min(1)
    rem = torch.zeros_like(carry)
    digits_q: list[torch.Tensor] = [torch.zeros_like(carry) for _ in range(LIMBS)]
    for i in range(LIMBS - 1, -1, -1):
        v = (rem << 32) | digits[i]
        digits_q[i] = v // divisor
        rem = v % divisor
    q = torch.stack(digits_q, dim=-1)
    positions = torch.arange(LIMBS, dtype=torch.int64, device=q.device)
    highest = torch.where(q != 0, positions, 0).amax(dim=-1)
    top = q.gather(-1, highest.unsqueeze(-1)).squeeze(-1)
    bit = torch.zeros_like(top)
    for width in (16, 8, 4, 2, 1):
        take = top >= (1 << width)
        delta = take.to(torch.int64) * width
        top = top >> delta
        bit = bit + delta
    shift = (highest * 32 + bit - 23).clamp_min(0)
    word, offset = shift // 32, shift % 32
    low = q.gather(-1, word.unsqueeze(-1)).squeeze(-1)
    high = q.gather(-1, (word + 1).clamp_max(LIMBS - 1).unsqueeze(-1)).squeeze(-1)
    mantissa = ((low >> offset) | ((high & 0xFFFFFF) << (32 - offset))) & 0xFFFFFF
    guard_index = (shift - 1).clamp_min(0)
    guard_word, guard_offset = guard_index // 32, guard_index % 32
    digit = q.gather(-1, guard_word.unsqueeze(-1)).squeeze(-1)
    guard = ((digit >> guard_offset) & 1) != 0
    sticky = (
        ((digit & ((1 << guard_offset) - 1)) != 0)
        | (((positions < guard_word.unsqueeze(-1)) & (q != 0)).any(dim=-1))
        | (rem != 0)
    )
    odd = (mantissa & 1) != 0
    fraction_round = (2 * rem > divisor) | ((2 * rem == divisor) & odd)
    up = torch.where(shift == 0, fraction_round, guard & (sticky | odd))
    mantissa = mantissa + up.to(torch.int64)
    overflow = mantissa == (1 << 24)
    mantissa = torch.where(overflow, mantissa >> 1, mantissa)
    shift = shift + overflow.to(torch.int64)
    words = torch.where(
        mantissa < (1 << 23),
        mantissa,
        ((shift + 1) << 23) | (mantissa - (1 << 23)),
    )
    words = torch.where(counts[:, None] > 0, words, 0)
    return words.to(torch.int32).view(torch.float32)


@dataclass(frozen=True)
class ExactKMeansResult:
    """GPU-resident Lloyd result with labels, rounded centers and inertia."""

    labels: torch.Tensor
    centers: torch.Tensor
    inertia: torch.Tensor
    iterations: int


@torch.no_grad()
def exact_kmeans(
    values: torch.Tensor,
    initial_centers: torch.Tensor,
    *,
    max_iterations: int = 300,
) -> ExactKMeansResult:
    """Run GPU Lloyd updates with exact centroid reductions.

    Distance proposals use binary64. Complete assignment ties and
    rounding are checked separately by certify_kmeans before publication.
    Terminate only after identical consecutive assignments. Empty clusters
    are reseeded from farthest points; unresolved convergence fails visibly.
    """
    packed = PackedCandidates.prepare(values)
    x = packed.values.to(torch.float64)
    norms = (x * x).sum(dim=1)
    k, p = initial_centers.shape
    if p != x.shape[1] or not 1 <= k <= x.shape[0] or max_iterations < 1:
        raise ValueError("Invalid initialization or iteration budget")
    if (
        initial_centers.device != values.device
        or initial_centers.dtype != torch.float32
    ):
        raise ValueError("Expected CUDA binary32 initial centers")
    if not bool(
        (torch.isfinite(initial_centers) & (initial_centers >= 0)).all().item()
    ):
        raise ValueError("Invalid initial centers")
    centers = initial_centers.clone()
    previous: torch.Tensor | None = None
    for iteration in range(1, max_iterations + 1):
        c = centers.to(torch.float64)
        distances = (
            norms[:, None] + (c * c).sum(dim=1)[None, :] - 2 * (x @ c.T)
        ).clamp_min_(0)
        nearest, labels = distances.min(dim=1)
        new_centers, counts = packed.centers(labels, k)
        empty = counts == 0
        if bool(empty.any().item()):
            order = torch.argsort(nearest, descending=True, stable=True)
            new_centers[empty] = packed.values[order[: int(empty.sum().item())]]
            previous = None
        elif previous is not None and torch.equal(labels, previous):
            return ExactKMeansResult(labels, new_centers, nearest.sum(), iteration)
        else:
            previous = labels
        centers = new_centers
    raise ArithmeticError(
        "GPU exact-centroid Lloyd fit failed to reach stable assignments"
    )


def certify_kmeans(
    values: torch.Tensor,
    result: ExactKMeansResult,
    *,
    verifier: Path | None = None,
) -> int:
    """Check centroid rounding and final assignments. Return inertia in units of 2^-298."""
    executable = verifier or (
        Path(__file__).resolve().parents[3]
        / "lean"
        / ".lake"
        / "build"
        / "bin"
        / "exactKMeans"
    )
    if not executable.is_file():
        raise FileNotFoundError(
            "Build the consensus checker with (cd lean && lake build exactKMeans)"
        )
    rows = values.detach().contiguous().cpu().numpy().view("<u4").tolist()
    centers = result.centers.detach().contiguous().cpu().numpy().view("<u4").tolist()
    packet = json.dumps(
        [rows, result.labels.cpu().tolist(), centers], separators=(",", ":")
    )
    reply = subprocess.run(
        [str(executable)], input=packet, text=True, capture_output=True, check=True
    )
    inertia = int(reply.stdout.strip())
    if inertia < 0:
        raise ArithmeticError("Lean returned negative squared inertia")
    return inertia
