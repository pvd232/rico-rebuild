"""Run P7 student updates with CUDA-only loss, batches, and gain accumulation."""

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn

from resident_teacher import hidden_donors


def student_pass(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    gain_optimizer: torch.optim.Optimizer,
    gain: nn.Parameter,
    objective: Callable[[Tensor, Tensor, int], Tensor],
    constrain: Callable[[], None],
    fit_count: int,
    seed: int,
    epoch: int,
) -> None:
    """Keep the P7 per-batch student step and averaged gain update on CUDA."""
    if gain.device.type != "cuda" or any(p.device != gain.device for p in model.parameters()):
        raise ValueError("Student parameters and the gain must share one CUDA device")
    for opt in (optimizer, gain_optimizer):
        if any(not group.get("capturable") and not group.get("fused") for group in opt.param_groups):
            raise ValueError("The student optimizers require CUDA step state")
    device = gain.device
    order = torch.randperm(
        fit_count, device=device, generator=torch.Generator(device=device).manual_seed(seed + 29 + epoch),
    )
    hiding = torch.Generator(device=device).manual_seed(seed + 7441 + epoch)
    torch.cuda.manual_seed(343434 + epoch)
    batches = order.split(128)
    withheld = math.ceil(0.2 * fit_count)
    accumulated = torch.zeros_like(gain)
    model.train()
    for number, rows in enumerate(batches, start=1):
        hidden = hidden_donors(rows, fit_count, max(len(rows), withheld), hiding)
        step = (epoch - 1) * len(batches) + number
        optimizer.zero_grad(set_to_none=True)
        gain_optimizer.zero_grad(set_to_none=True)
        objective(rows, hidden, step).backward()
        if gain.grad is not None:
            accumulated.add_(gain.grad.detach(), alpha=len(rows))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        torch.ops.aten._assert_async.msg(norm.isfinite(), "Nonfinite student gradient")
        optimizer.step()
        constrain()
    gain.grad = accumulated / fit_count
    norm = torch.nn.utils.clip_grad_norm_([gain], 5.0)
    torch.ops.aten._assert_async.msg(norm.isfinite(), "Nonfinite gain gradient")
    gain_optimizer.step()
    constrain()
