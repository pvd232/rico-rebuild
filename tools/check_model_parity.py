"""Compare two saved prediction archives or model states without fitting either model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rico.domain.mil.serialization import file_sha256
from rico.metrics.pearson import pearson_delta_torch


def compare_arrays(left: Path, right: Path) -> dict[str, Any]:
    """Compare predictions only when both files name the same genes and perturbations."""
    with (
        np.load(left, allow_pickle=False) as a,
        np.load(right, allow_pickle=False) as b,
    ):
        for key in ("target", "perts", "genes"):
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        target = a["target"]
        if not np.isfinite(target).all():
            raise ValueError("Targets must be finite")
        if a["prediction"].shape != b["prediction"].shape:
            raise ValueError("Prediction axes differ")
        x, y = a["prediction"], b["prediction"]
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("Predictions must be finite")
        error = x.astype(np.float64) - y.astype(np.float64)
        scores = [pearson_delta_torch(value, target, device="cpu") for value in (x, y)]
        return dict(
            shape=list(x.shape),
            exact=np.array_equal(x, y),
            max_absolute_error=float(np.abs(error).max()),
            rmse=float(np.sqrt(np.square(error).mean())),
            reference_pearson=scores[0],
            candidate_pearson=scores[1],
            reference_sha256=file_sha256(left),
            candidate_sha256=file_sha256(right),
        )


def compare_tensors(
    left: torch.Tensor, right: torch.Tensor, path: str
) -> dict[str, Any]:
    """Record shape, dtype, finiteness, and numerical differences for one tensor."""
    finite = bool(torch.isfinite(left).all() & torch.isfinite(right).all())
    equal = finite and left.dtype == right.dtype and torch.equal(left, right)
    differences = []
    if not equal:
        difference: dict[str, Any] = dict(
            path=path,
            left_shape=list(left.shape),
            right_shape=list(right.shape),
            left_dtype=str(left.dtype),
            right_dtype=str(right.dtype),
            finite=finite,
        )
        if left.shape == right.shape and finite:
            error = left.to(torch.float64) - right.to(torch.float64)
            difference["max_absolute_error"] = (
                float(error.abs().max()) if error.numel() else 0.0
            )
            difference["rmse"] = (
                float(error.square().mean().sqrt()) if error.numel() else 0.0
            )
        differences.append(difference)
    return dict(tensors=1, exact=equal, differences=differences)


def compare_values(left: object, right: object, path: str = "root") -> dict[str, Any]:
    """Compare unordered mapping keys and every tensor, sequence, and scalar."""
    result: dict[str, Any] = dict(tensors=0, exact=True, differences=[])
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return compare_tensors(left, right, path)
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            result["differences"].append(
                dict(
                    path=path,
                    left_only=sorted(set(left) - set(right), key=str),
                    right_only=sorted(set(right) - set(left), key=str),
                )
            )
        for key in sorted(set(left) & set(right), key=str):
            child = compare_values(left[key], right[key], f"{path}.{key}")
            result["tensors"] += child["tensors"]
            result["differences"].extend(child["differences"])
    elif isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        if len(left) != len(right):
            result["differences"].append(
                dict(path=path, left_length=len(left), right_length=len(right))
            )
        for index, (a, b) in enumerate(zip(left, right)):
            child = compare_values(a, b, f"{path}[{index}]")
            result["tensors"] += child["tensors"]
            result["differences"].extend(child["differences"])
    elif left != right:
        result["differences"].append(dict(path=path, left=left, right=right))
    result["exact"] = not result["differences"]
    return result


def compare_states(left: Path, right: Path, key: str | None) -> dict[str, Any]:
    """Compare saved model or optimizer states without model execution."""
    a = torch.load(left, map_location="cpu", weights_only=True)
    b = torch.load(right, map_location="cpu", weights_only=True)
    if key is not None:
        a, b = a[key], b[key]
    return compare_values(a, b)


def main() -> None:
    """Report numerical differences between the two files."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    comparison = commands.add_parser("compare")
    comparison.add_argument("reference", type=Path)
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("output", type=Path)
    states = commands.add_parser("compare-states")
    states.add_argument("reference", type=Path)
    states.add_argument("candidate", type=Path)
    states.add_argument("output", type=Path)
    states.add_argument("--key")
    args = parser.parse_args()
    result = (
        compare_arrays(args.reference, args.candidate)
        if args.command == "compare"
        else compare_states(args.reference, args.candidate, args.key)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
