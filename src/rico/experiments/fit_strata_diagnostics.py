"""Describe published vs augmented FIT response support using frozen outer-fold results."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from scipy.stats import spearmanr
from viper import api, execution
from viper.artifact_values import Artifact
from viper.artifacts import artifact, artifact_reference
from viper.authoring import input, plan, stage
from viper.cloud import PublicationTarget
from viper.config import DiagnosticConfig
from viper.outputs import output
from viper.references import GitFileRef
from viper.roles import DataRole
from viper.stages import StageContext, diagnostic
from viper.storage import ArtifactStore, load_storage_settings, workflow

from rico.domain.mil.fit_folds import SEEDS, fold_partition
from rico.plans.model_inputs import read_references

ROOT = Path("experiments/graph_diagnostics")
POPULATION_SHA = "f745b57fbd92f93527261a76538e0955d8ec9158b84d03c62b7d658cbaf159c2"
CELL_SHA = "2ae8ba5a28f9938450cbd967f4f42bd6e5075341735c3d7eb24437f03ce44175"


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def unit_rows(x: np.ndarray) -> np.ndarray:
    z = x - x.mean(-1, keepdims=True)
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)


def split_half(cells: np.ndarray, rng: np.random.Generator, budget: int) -> float:
    """Five disjoint random half comparisons, at fixed or observed cell count."""
    n = min(len(cells), budget)
    n -= n % 2
    if n < 4 or len(cells) < budget:
        return float("nan")
    values = []
    for _ in range(5):
        rows = rng.permutation(len(cells))[:n]
        halves = np.stack(
            (cells[rows[: n // 2]].mean(0), cells[rows[n // 2 :]].mean(0))
        )
        u = unit_rows(halves)
        values.append(float(u[0] @ u[1]))
    return float(np.mean(values))


def cell_reliability(stream: BinaryIO, offsets: np.ndarray) -> dict[str, np.ndarray]:
    """Read only FIT cells once in perturbation-local blocks, without copying matrix."""
    version = np.lib.format.read_magic(stream)
    if version != (1, 0):
        raise ValueError("Unexpected NPY header version")
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    if fortran or dtype != np.dtype("float32") or shape != (offsets[-1], 5000):
        raise ValueError("FIT cell matrix differs")
    rng = np.random.default_rng(123465)
    out = {
        key: np.full(len(offsets) - 1, np.nan)
        for key in ("half_all", "half_20", "half_40", "half_80")
    }
    for i, n in enumerate(np.diff(offsets)):
        cells = np.frombuffer(stream.read(int(n) * 5000 * 4), dtype=np.float32).reshape(
            int(n), 5000
        )
        for key, budget in (
            ("half_all", int(n)),
            ("half_20", 20),
            ("half_40", 40),
            ("half_80", 80),
        ):
            out[key][i] = split_half(cells, rng, budget)
    if stream.read(1):
        raise ValueError("Unexpected trailing matrix bytes")
    return out


def summarize(columns: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
    """Report seed-averaged query associations and fixed-budget reliability."""
    result = {}
    for name, v in columns.items():
        rows = {}
        for label, group in (
            ("all", np.ones(len(mask), bool)),
            ("published", mask),
            ("extra", ~mask),
        ):
            selected = group & np.isfinite(v)
            a = v[selected]
            rho = spearmanr(a, columns["pearson"][selected]).statistic
            rows[label] = dict(
                n=len(a),
                mean=float(a.mean()),
                quantiles=np.quantile(a, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist(),
                spearman_score=float(rho) if np.isfinite(rho) else None,
            )
        result[name] = rows
    # Shared RMS/count bins, descriptive standardization with overlap weights.
    bands = []
    for key, cuts in (
        ("centered_rms", [0, 0.03, 0.04, 0.05, 0.06, 0.08, np.inf]),
        ("count", [0, 50, 100, 150, 250, np.inf]),
        ("half_40", [-1.01, 0.1, 0.3, 0.5, 0.7, 1.01]),
    ):
        for low, high in zip(cuts[:-1], cuts[1:]):
            selected = (columns[key] >= low) & (columns[key] < high)
            record: dict[str, Any] = dict(
                key=key, low=low, high=None if not np.isfinite(high) else high
            )
            for label, group in (("published", mask), ("extra", ~mask)):
                m = selected & group
                record[label] = dict(
                    n=int(m.sum()),
                    score=float(columns["pearson"][m].mean()) if m.any() else None,
                    oracle=float(columns["oracle_top1"][m].mean()) if m.any() else None,
                )
            bands.append(record)
    return dict(metrics=result, common_bands=bands)


def load_truth(
    context: StageContext[DiagnosticConfig],
    packet: dict[str, Any],
    lookup: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    names = packet["axis"]["fit"]
    truth = np.zeros((len(names), 5000), np.float32)
    scores: dict[str, np.ndarray] = {}
    genes = None
    for fold in range(3):
        rows = packet["folds"][fold]
        raw = context.input_file(f"truth_{fold}").read_bytes()
        if sha(raw) != rows["truth_sha"]:
            raise ValueError("Exact FIT truth differs from independent score receipt")
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            index = np.array([lookup[p] for p in rows["perts"]])
            if z["perts"].tolist() != rows["perts"] or (
                genes is not None and not np.array_equal(genes, z["genes"])
            ):
                raise ValueError("FIT axis differs")
            genes = z["genes"]
            truth[index] = z["historical"]
        for k, v in rows["scores"].items():
            scores.setdefault(k, np.zeros(len(names)))[index] = v
    if not np.isfinite(truth).all():
        raise ValueError("Nonfinite FIT truth")
    if genes is None:
        raise ValueError("Missing gene axis")
    return truth, genes, scores


def support_columns(
    axis: dict[str, Any],
    names: list[str],
    lookup: dict[str, int],
    mask: np.ndarray,
    truth: np.ndarray,
    scores: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    u = unit_rows(truth)
    columns = dict(
        rms=np.sqrt(np.mean(truth**2, axis=1)),
        centered_rms=truth.std(1),
        max_abs=np.abs(truth).max(1),
        mean_abs=np.abs(truth).mean(1),
        **scores,
    )
    for key in (
        "oracle_top1",
        "oracle_top10",
        "oracle_top96",
        "oracle_published",
        "oracle_extra",
        "mean_dev",
    ):
        columns[key] = np.zeros(len(names))
    for fold in range(3):
        partition = fold_partition(axis, fold)
        tr = np.asarray([lookup[p] for p in partition["fit"]])
        te = np.asarray([lookup[p] for p in partition["hold"][:-354]])
        sim = u[te] @ u[tr].T
        ranked = np.sort(sim, axis=1)
        for k in (1, 10, 96):
            columns[f"oracle_top{k}"][te] = ranked[:, -k:].mean(1)
        columns["oracle_published"][te] = sim[:, mask[tr]].max(1)
        columns["oracle_extra"][te] = sim[:, ~mask[tr]].max(1)
        columns["mean_dev"][te] = u[te] @ unit_rows(truth[tr].mean(0, keepdims=True))[0]
    return columns


@diagnostic(config=DiagnosticConfig)
def diagnose(context: StageContext[DiagnosticConfig]) -> None:
    packet = json.loads(context.input_file("packet").read_text())
    axis, names = packet["axis"], packet["axis"]["fit"]
    lookup = {p: i for i, p in enumerate(names)}
    pub = set(packet["published"])
    mask = np.asarray([p in pub for p in names])
    assert len(names) == 1703 and mask.sum() == 733
    truth, genes, scores = load_truth(context, packet, lookup)
    columns = support_columns(axis, names, lookup, mask, truth, scores)
    # Population archive includes original TUNE arrays; read metadata only,
    # original TUNE/HOLD outcome arrays are never decompressed or used.
    raw = context.input_file("populations").read_bytes()
    if sha(raw) != POPULATION_SHA:
        raise ValueError("Population source differs")
    with np.load(io.BytesIO(raw), allow_pickle=False) as pop:
        labels = pop["perturbation_labels"][pop["split_labels"] == "fit"].tolist()
        offsets = pop["cell_offsets"]
        if (
            set(labels) != set(names)
            or pop["response_gene_ids"].astype(str).tolist() != genes.tolist()
        ):
            raise ValueError("Population axis differs")
    mapping = np.asarray([lookup[p] for p in labels])
    counts = np.zeros(len(names))
    counts[mapping] = np.diff(offsets)
    columns["count"] = counts
    with context.input_file("cells").open() as stream:
        reliable = cell_reliability(stream, offsets)
    for key, v in reliable.items():
        columns[key] = np.full(len(names), np.nan)
        columns[key][mapping] = v
    result = summarize(columns, mask)
    result.update(
        scope="original FIT only; 3 frozen outer folds, seeds averaged per query; oracle is descriptive and not model-accessible",
        truth_shas=[f["truth_sha"] for f in packet["folds"]],
        truth_native_refs=[f["native_pointer"] for f in packet["folds"]],
        population_sha=POPULATION_SHA,
        cell_sha=CELL_SHA,
        original_tune_hold_access=False,
        per_query={
            k: [float(x) if np.isfinite(x) else None for x in v]
            for k, v in columns.items()
        },
        perturbations=names,
    )
    context.outputs["report"].write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def launch(root: Path, report: Path) -> None:
    base = root / ROOT
    axis = json.loads((base / "fit_fold_axis.json").read_text())
    published = json.loads((root / "configs/inputs/txpert_partition.json").read_text())[
        "fit"
    ]
    packet: dict[str, Any] = dict(axis=axis, published=published, folds=[])
    settings = load_storage_settings(root)
    target = PublicationTarget(
        repository=settings.repository,
        destination=dict(owner="pvd232", workspace="rico_rebuild"),
    )
    store = ArtifactStore(root, targets=(target,), allow_foreign_local=False)
    bindings: dict[str, Artifact] = {}
    repair = root / ".viper/repair/fit_strata"
    repair.mkdir(parents=True, exist_ok=True)
    truth_paths: dict[str, Path] = {}
    with workflow(root, targets=(target,)):
        for fold in range(3):
            folder = base / f"prospective/evidence/fold{fold}"
            per_seed = []
            for seed in SEEDS:
                run = folder / f"fold{fold}_{seed}_control"
                for line in (run / "receipt.sha").read_text().splitlines():
                    expected, filename = line.split()
                    if sha((run / filename).read_bytes()) != expected:
                        raise ValueError("Score receipt differs")
                score = json.loads((run / "score.json").read_text())
                if (
                    score["original_tune_hold_access"]
                    or score["perts"] != fold_partition(axis, fold)["hold"][:-354]
                ):
                    raise ValueError("Score scope differs")
                per_seed.append(score)
            truth_sha = per_seed[0]["outer_truth_sha256"]
            assert all(s["outer_truth_sha256"] == truth_sha for s in per_seed)
            packet["folds"].append(
                dict(
                    truth_sha=truth_sha,
                    perts=per_seed[0]["perts"],
                    scores={
                        k: np.mean(
                            [s["measurements"]["on"][k] for s in per_seed], axis=0
                        ).tolist()
                        for k in per_seed[0]["measurements"]["on"]
                    },
                )
            )
            p = read_references(folder / "fold_refs.json")["outer_truth"]
            assert not isinstance(p.run.stored_at, GitFileRef)
            assert store.discover_snapshot(p.run.stored_at.snapshot)
            raw = artifact(p, root=root).read_bytes()
            if sha(raw) != truth_sha:
                raise ValueError("Verified source truth differs from score receipt")
            key = f"truth_{fold}"
            path = repair / f"{key}.npz"
            path.write_bytes(raw)
            truth_paths[key] = path
            packet["folds"][-1]["native_pointer"] = p.model_dump(mode="json")
        p = read_references(
            root / "experiments/rr_prior_comparison_1221/source_inputs.json"
        )["population_responses"]
        assert not isinstance(p.run.stored_at, GitFileRef)
        assert store.discover_snapshot(p.run.stored_at.snapshot)
        bindings["populations"] = artifact(p, root=root)
        cells = artifact(
            p.run, "mil_cell_residuals", stage="build_response_populations", root=root
        )
        ref = artifact_reference(cells.pointer.run, cells.pointer.artifact, root=root)
        if ref.sha256 != CELL_SHA or ref.bytes != 4_796_880_128:
            raise ValueError("FIT-only cell residual artifact differs")
        bindings["cells"] = cells
    source = root / ".viper/fit_strata_packet.json"
    source.write_text(json.dumps(packet, allow_nan=False))
    declaration = stage(
        diagnose,
        stage_id="fit_strata_diagnostic",
        inputs={
            **bindings,
            **{
                key: input(
                    key, path=path.relative_to(root).as_posix(), data_role=DataRole.TEST
                )
                for key, path in truth_paths.items()
            },
            "packet": input(
                "packet",
                path=source.relative_to(root).as_posix(),
                data_role=DataRole.TEST,
            ),
        },
        outputs={
            "report": output(relative_path="report.json", data_role=DataRole.TEST)
        },
        reuse="never",
        file_access="declared",
    )
    with workflow(root, destination="local"):
        result = execution.run(
            plan(stage=declaration, output="report", framework="numpy", seed=123465),
            root=root,
        )
        if (
            result.status != "succeeded"
            or api.verify_run(run=result.path).status != "ok"
        ):
            raise RuntimeError("FIT strata diagnostic failed native verification")
        report.write_bytes(result.outputs["report"].read_bytes())
        print(result.path, sha(report.read_bytes()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    launch(Path.cwd(), args.report)
