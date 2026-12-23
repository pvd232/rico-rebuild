"""Build same-GEM FIT residuals on CUDA using the archived P7 geometry."""

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch
from torch import Tensor

MANIFEST = "de578cdfbd51cb9ea2860b8adf49b2183ebe3797bb49a3368f79d6366b91d45d"
OBSERVED = "4fb2ef871196224576a7a5be7b4644bc4727f829f4d36582dab17e7e12e5026c"
AXIS = "d8e359e7b43660f9938e376b5bb57af15988e420dae7745a6055424e355680b4"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def geometry(source: Path) -> ModuleType:
    """Reuse the frozen transforms and select farthest FIT cells on CUDA."""
    code = source.read_text()
    start = code.index("    geometry = (projected / std).cpu().numpy()")
    stop = code.index("    state:", start)
    code = code[:start] + """    geometry = projected / std
    farthest = {}
    for index, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        group = geometry[lo:hi]
        radius = (group - group.mean(0)).square().sum(1)
        chosen = torch.argsort(radius, descending=True, stable=True)[:config.farthest_cells]
        farthest[index] = (chosen + lo).sort().values
""" + code[stop:]
    before = "torch.as_tensor(np.concatenate(list(farthest.values())))"
    after = "torch.cat(tuple(farthest.values()))"
    if code.count(before) != 1:
        raise ValueError("Archived farthest-index hash boundary differs")
    code = code.replace(before, after)
    code = code.replace("torch.from_numpy(v) for i,v in farthest.items()", "v.cpu() for i,v in farthest.items()")
    module = ModuleType("frozen_gem_geometry")
    exec(compile(code, str(source), "exec"), module.__dict__)
    return module


def blocks(groups: list[np.ndarray], observed: Tensor, lane: Tensor) -> Iterator[tuple[Tensor, Tensor, list[int]]]:
    for start in range(0, len(groups), 24):
        selected = groups[start:start + 24]
        index = torch.as_tensor(np.concatenate(selected), device=observed.device)
        yield observed[index], lane[index], [len(rows) for rows in selected]


def write_assets(
    root: Path,
    manifest: dict[str, Any],
    packet: dict[str, Any],
    state: dict[str, Any],
    pool: dict[str, Any],
) -> None:
    """Serialize completed CUDA-derived inputs at the training handoff."""
    target = root / "work/sensitivity/independent"
    target.mkdir(parents=True)
    for name in ("M", "priors.npz", "sensitivity/lib"):
        (root / "work" / name).symlink_to((Path("corrected/work") / name).resolve())
    for name, value in (("cell_pool", pool), ("dependency", state), ("response_data", packet)):
        path = target / f"{name}.pt"
        torch.save(value, path)
        manifest["files"][name].update(sha256=digest(path), bytes=path.stat().st_size)
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2))


@torch.no_grad()
def rebuild(root: Path, source: Path) -> None:
    parent = Path("corrected/work/sensitivity/independent")
    manifest_path = parent / "manifest.json"
    for file, expected in (
        (manifest_path, MANIFEST), (Path("observed.npy"), OBSERVED), (Path("axis.npz"), AXIS),
    ):
        if digest(file) != expected:
            raise ValueError(f"Incorrect frozen GEM input: {file}")
    manifest = json.loads(manifest_path.read_text())
    packet = torch.load(parent / "response_data.pt", weights_only=True, map_location="cpu", mmap=True)
    old = torch.load(parent / "dependency.pt", weights_only=True, map_location="cpu", mmap=True)
    data = packet["data"]
    with np.load("axis.npz", allow_pickle=False) as axis:
        np.testing.assert_array_equal(axis["names"], data["perturbations"]["fit"])
        np.testing.assert_array_equal(axis["gene"], data["gene_ids"])
        gem, perturbation, names = axis["gem"], axis["pert"], axis["names"]
    device = torch.device("cuda:0")
    observed = torch.as_tensor(np.load("observed.npy", mmap_mode="r"), device=device)
    lanes = torch.as_tensor(gem.astype(np.int64), device=device)
    control = torch.as_tensor(np.flatnonzero(perturbation < 0), device=device)
    control_lanes = lanes[control]
    controls = observed[control].double()
    count = controls.new_zeros(49).index_add_(0, control_lanes, controls.new_ones(len(control)))
    sums = controls.new_zeros((49, observed.shape[1])).index_add_(0, control_lanes, controls)
    torch.ops.aten._assert_async.msg((count[1:] > 0).all(), "A GEM lacks eligible controls")
    lane_means = (sums / count[:, None].clamp_min(1)).float()
    pooled = controls.mean(0).float()
    groups = [np.flatnonzero(perturbation == index) for index in range(1703)]
    counts = np.asarray([len(group) for group in groups])
    if counts.min() < 1 or counts.sum() != 239844 or len(control) != 10462:
        raise ValueError("Unexpected K562 FIT/control population")
    means: list[Tensor] = []
    responses: list[Tensor] = []
    for cells, cell_lanes, sizes in blocks(groups, observed, lanes):
        means.extend(group.mean(0) for group in (cells - pooled).split(sizes))
        responses.extend(group.mean(0) for group in (cells - lane_means[cell_lanes]).split(sizes))
    truth, response = torch.stack(means), torch.stack(responses)
    torch.testing.assert_close(truth, data["fit_truth"].to(device), atol=1e-5, rtol=0)
    reliability: list[Tensor] = []

    def project(basis: Tensor, backward_projection: Tensor) -> Tensor:
        q = torch.linalg.qr(basis.double()).Q
        truth64 = truth.double()
        signal = (truth64 - (truth64 @ q) @ q.T).square().sum(1)
        projected: list[Tensor] = []
        sums_of_squares: list[Tensor] = []
        for cells, cell_lanes, sizes in blocks(groups, observed, lanes):
            projected.append((cells - lane_means[cell_lanes]) @ backward_projection)
            centered = torch.cat([g - g.mean(0) for g in cells.double().split(sizes)])
            off_basis = (centered - (centered @ q) @ q.T).square().sum(1)
            sums_of_squares.extend(group.sum() for group in off_basis.split(sizes))
        variance = torch.stack(sums_of_squares) / torch.as_tensor(counts * (counts - 1), device=device)
        reliability.append((1 - variance / signal).clamp(0.05, 1).float())
        return torch.cat(projected)

    fitted, pool = geometry(source).geometry(response, counts, project, "B")
    state = {
        name: value.cpu() if isinstance(value, Tensor) else value
        for name, value in fitted.items() if name in old
    }
    state["shift"] = old["shift"]
    if any(value.count_nonzero() for value in state["shift"].values()):
        raise ValueError("The paired G setup requires zero control-expression shifts")
    data["episodes"]["values"] = state["graph_values"]
    data["fit_truth"] = truth.cpu()
    data["fit_loss_targets"] = truth.cpu().clone()
    data["response_deltas"] = response.cpu()
    centered = response - response.mean(0)
    data["normalized_responses"] = (centered / centered.square().mean().sqrt()).cpu()
    write_assets(root, manifest, packet, state, pool)
    np.savez(root / "noise.npz", weight=reliability[0].cpu().numpy(), n=counts, perts=names)
    (root / "ready").write_text("B applied to all 239844 FIT treated cells\n")


if __name__ == "__main__":
    rebuild(Path("B_0_1223"), Path("archive_rebuild.py"))
