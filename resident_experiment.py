"""Paired epoch-16 P7 routing fits and same-process CUDA scoring."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import override

import torch
from torch import Tensor, nn
from torch._ops import OpOverload
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from resident_predictor import student_pass
from resident_score import export_scalars, score_frozen

ARMS = ("p7", "cross", "dropout", "cross_dropout")
EPOCH = 16
SEEDS = (123464, 123465, 123466)


class NoCudaDownload(TorchDispatchMode):
    """Reject explicit CUDA tensor downloads and scalar reads before export."""

    @override
    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        options = kwargs or {}
        if func is torch.ops.aten.copy_.default:
            dest, source = args[:2]
            if isinstance(dest, Tensor) and isinstance(source, Tensor) and dest.is_cpu and source.is_cuda:
                raise RuntimeError("CUDA tensor copied into a CPU destination")
        has_cuda = any(
            isinstance(value, Tensor) and value.is_cuda
            for value in tree_leaves((args, options))
        )
        if has_cuda and func is torch.ops.aten._local_scalar_dense.default:
            raise RuntimeError("CUDA scalar requested before final export")
        target = options.get("device")
        if has_cuda and isinstance(target, (str, torch.device)) and torch.device(target).type == "cpu":
            raise RuntimeError("CUDA tensor operation requested a CPU destination")
        return func(*args, **options)


@dataclass
class SplitPrediction:
    """One live arm's CUDA prediction with its producer's ordered axes."""

    values: Tensor
    perturbations: tuple[str, ...]
    genes: tuple[str, ...]


@dataclass
class ArmFit:
    """Live student, teacher callbacks, and split prediction in one CUDA process."""

    model: nn.Module
    student_optimizer: torch.optim.Optimizer
    gain_optimizer: torch.optim.Optimizer
    gain: nn.Parameter
    fit_count: int
    initialize_teacher: Callable[[], None]
    update_teacher: Callable[[int], None]
    objective: Callable[[Tensor, Tensor, int], Tensor]
    constrain: Callable[[], None]
    predict_adjusted: Callable[[str], SplitPrediction]
    set_learning_rates: Callable[[int], None]

    def run(self, seed: int) -> None:
        self.initialize_teacher()
        for epoch in range(1, EPOCH + 1):
            self.set_learning_rates(epoch)
            student_pass(
                self.model, self.student_optimizer, self.gain_optimizer, self.gain,
                self.objective, self.constrain, self.fit_count, seed, epoch,
            )
            self.update_teacher(epoch)
        self.model.eval()


def run_paired(
    seed: int,
    make_arm: Callable[[str, int], ArmFit],
    references: dict[str, Path],
    perturbations: dict[str, tuple[str, ...]],
    genes: tuple[str, ...],
) -> dict[str, float]:
    """Fit all four arms first, then open the references and export their scores."""
    if seed not in SEEDS:
        raise ValueError("Expected a preregistered P8 seed")
    fits = {}
    scores = {}
    with NoCudaDownload():
        for name in ARMS:
            print(f"FIT {seed} {name} epoch budget {EPOCH}", flush=True)
            with torch.profiler.record_function(f"p8_fit/{name}"):
                fit = make_arm(name, seed)
                fit.run(seed)
                torch.cuda.synchronize()
            fits[name] = fit
            print(f"FIT {seed} {name} complete", flush=True)
        for split in ("tune", "hold"):
            with torch.profiler.record_function(f"p8_score/{split}"), torch.no_grad():
                outputs = [fits[name].predict_adjusted(split) for name in ARMS]
                for output in outputs:
                    if output.perturbations != perturbations[split] or output.genes != genes:
                        raise ValueError(f"An arm emitted a different {split} prediction axis")
                predictions = torch.stack([output.values for output in outputs])
                values = score_frozen(split, references[split], predictions, perturbations[split], genes)
                scores.update({f"{name}/{split}": value for name, value in zip(ARMS, values, strict=True)})
                scores[f"combined_minus_cross/{split}"] = values[3] - values[1]
                scores[f"interaction/{split}"] = values[3] - values[1] - values[2] + values[0]
                torch.cuda.synchronize()
    with torch.profiler.record_function("p8_scalar_export"):
        return export_scalars(scores)
