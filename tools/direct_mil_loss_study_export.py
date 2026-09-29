"""Export verified scalar and gradient observations without altering training.

The paired HOLD bootstrap describes perturbation-level variation, not seed or
checkpoint-selection uncertainty. No exported statistic authorizes training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from tools.direct_mil_loss_study_decision import load_selection, require


def read(path: Path) -> Any:
    """Read a saved JSON observation."""
    return json.loads(path.read_text())


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write encountered columns in deterministic first-occurrence order."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def gradient_summary(packet: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct weighted response geometry from recorded norms and dot products."""
    norms = packet["global_weighted_gradient_norms"]
    correlation = next(name for name in norms if name.endswith("corr_loss"))
    pairs = packet["global_pairs"]
    response_sq = norms["coefficient_MSE"] ** 2 + norms[correlation] ** 2
    response_sq += 2 * pairs["coefficient_MSE__" + correlation]["weighted_dot"]
    response_norm = math.sqrt(max(response_sq, 0.0))
    result: dict[str, Any] = {
        "response_gradient_norm": response_norm,
        "joint_gradient_norm": packet["global_joint_norm"],
        "joint_vs_PD_loss_cosine": packet["gene_metric_gradient"]["alignments"]["joint"]["cosine"],
        "composition_relative_l2": packet["weighted_sum_residual_relative_l2"],
        "composition_max_abs": packet["weighted_sum_residual_max_abs"],
        "identity_composition_max_abs": packet["identity_roles"]["sum_residual_max_abs"],
    }
    if "teacher_identity" in norms:
        teacher_norm = norms["teacher_identity"]
        dot = pairs["coefficient_MSE__teacher_identity"]["weighted_dot"]
        dot += pairs[correlation + "__teacher_identity"]["weighted_dot"]
        result["teacher_response_norm_ratio"] = (
            teacher_norm / response_norm if response_norm else None
        )
        result["teacher_response_cosine"] = (
            dot / (teacher_norm * response_norm) if teacher_norm * response_norm else None
        )
        result["teacher_projection_share"] = packet["global_projections"]["teacher_identity"][
            "projection_share"
        ]
        result["teacher_vs_PD_loss_cosine"] = packet["gene_metric_gradient"]["alignments"][
            "teacher_identity"
        ]["cosine"]
    parameters = packet["parameters"]
    result["tensor_count"] = len(parameters)
    result["scalar_parameter_count"] = sum(p["numel"] for p in parameters.values())
    result["max_scaled_composition_residual"] = max(
        p["weighted_sum_residual_max_scaled"] for p in parameters.values()
    )
    for term in norms:
        result[term + "_weighted_gradient_norm"] = norms[term]
        result[term + "_connected_nonzero_tensors"] = sum(
            p["terms"][term]["connected"] and p["terms"][term]["nonzero_entries"] > 0
            for p in parameters.values()
        )
    return result


def paired_bootstrap(differences: np.ndarray, seed: int = 20260925) -> dict[str, Any]:
    """Resample paired perturbation-score differences 10,000 times with replacement."""
    require(differences.ndim == 1 and len(differences) > 1, "Invalid paired score axis")
    require(bool(np.isfinite(differences).all()), "Nonfinite paired score differences")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), size=(10000, len(differences)))
    means = differences[indices].mean(axis=1)
    return {
        "mean_difference": float(differences.mean()),
        "interval_95_percentile": np.quantile(means, [0.025, 0.975]).tolist(),
        "perturbations": len(differences),
        "resamples": 10000,
        "bootstrap_seed": seed,
    }


def observation_identity(identity: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Keep the observing execution distinct from the execution that finalized a resumed fit."""
    return dict(
        identity,
        observation_run_id=state["run_id"],
        observation_workflow_sha=state["github_sha"],
    )


def export(paths: list[Path], output: Path) -> None:
    """Write analysis tables only after validating every completed run's evidence."""
    selections = [load_selection(path) for path in paths]
    output.mkdir(parents=True, exist_ok=True)
    scalars: list[dict[str, Any]] = []
    optimizer_rows: list[dict[str, Any]] = []
    gradients: list[dict[str, Any]] = []
    parameters: list[dict[str, Any]] = []
    measurements: list[dict[str, Any]] = []
    hold_arrays: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
    for path, selected in zip(paths, selections, strict=True):
        identity = {key: selected[key] for key in ("run_id", "seed", "variant", "source_commit")}
        history = read(path / "history.json")
        key = (selected["seed"], selected["variant"])
        require(key not in hold_arrays, "Duplicate run identity in export")
        for state in history:
            if state["step"] > 0:
                optimizer_row = dict(
                    observation_identity(identity, state), step_completed=state["step"]
                )
                for name, value in state["optimizer_update"].items():
                    if isinstance(value, dict):
                        for subname, subvalue in value.items():
                            optimizer_row[name + "_" + subname] = subvalue
                    else:
                        optimizer_row[name] = value
                optimizer_rows.append(optimizer_row)
            for split, metrics in state["evaluation"].items():
                row = dict(observation_identity(identity, state), step=state["step"], split=split)
                for name in ("gene_PearsonDelta", "response_subtotal", "total", "teacher_cosine"):
                    row[name] = metrics[name]
                for kind in ("raw", "weighted"):
                    for term, value in metrics[kind].items():
                        row[kind + "_" + term] = value
                scalars.append(row)
        for step in (0, 8, 32, 64):
            for split, packet in read(path / "traces" / f"{step}.json").items():
                identity_at_step = dict(
                    observation_identity(identity, history[step]), step=step, split=split
                )
                gradients.append(dict(identity_at_step, **gradient_summary(packet)))
                for name, record in packet["parameters"].items():
                    for term, values in record["terms"].items():
                        parameters.append(
                            dict(
                                identity_at_step,
                                parameter=name,
                                numel=record["numel"],
                                term=term,
                                **values,
                            )
                        )
        freeze = read(path / "tune_freeze.json")
        original_root = Path(freeze["selected"]["checkpoint"]).parents[2]
        manifest = read(path / "manifest.json")
        for name in ("hold_result.json", "hold_row_scores.npz"):
            actual = hashlib.sha256((path / name).read_bytes()).hexdigest()
            require(
                actual == manifest["outputs_sha256"][str(original_root / name)],
                "HOLD bytes changed",
            )
        hold = read(path / "hold_result.json")
        require(
            hold["TUNE_freeze_sha256"] == selected["tune_freeze_sha256"],
            "HOLD selection binding differs",
        )
        require(hold["selected_step"] == selected["selected_step"], "HOLD checkpoint differs")
        with np.load(path / "hold_row_scores.npz", allow_pickle=False) as archive:
            perts, scores = archive["perts"].copy(), archive["scores"].copy()
        require(
            len(np.unique(perts)) == len(perts) == len(scores), "HOLD identities are not unique"
        )
        require(
            abs(float(scores.mean()) - hold["HOLD_PearsonDelta"]) < 1e-12, "HOLD row mean differs"
        )
        hold_arrays[(selected["seed"], selected["variant"])] = (perts, scores)
        selected_state = history[selected["selected_step"]]
        measurements.append(
            dict(
                identity,
                selected_step=selected["selected_step"],
                TUNE_PearsonDelta=selected["TUNE_PearsonDelta"],
                FIT_PearsonDelta=selected_state["evaluation"]["fit"]["gene_PearsonDelta"],
                HOLD_PearsonDelta=hold["HOLD_PearsonDelta"],
                cloud=read(path / "cloud_results.ref.json"),
                replay=read(path / "runner_verification.json"),
            )
        )
    comparisons = []
    for (seed, variant), (perts, scores) in hold_arrays.items():
        if variant == "baseline":
            continue
        reference_perts, reference_scores = hold_arrays[(seed, "baseline")]
        require(bool(np.array_equal(perts, reference_perts)), "HOLD perturbation axes differ")
        comparisons.append(
            dict(seed=seed, variant=variant, **paired_bootstrap(scores - reference_scores))
        )
    save_csv(output / "scalar_curves.csv", scalars)
    save_csv(output / "optimizer_updates.csv", optimizer_rows)
    save_csv(output / "gradient_checkpoints.csv", gradients)
    save_csv(output / "parameter_gradients.csv", parameters)
    payload = {
        "selected_metrics": measurements,
        "gradient_checkpoints": gradients,
        "paired_HOLD_comparisons": comparisons,
        "HOLD_scope": "Previously observed development set; descriptive paired perturbation bootstrap excludes seed and selection uncertainty",
    }
    (output / "observations.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def figures(paths: list[Path], output: Path) -> None:
    """Plot actual recorded states; diagnostic gradients are shown only at measured steps."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    records = []
    labels = {
        "baseline": "Baseline",
        "teacher_0p2": "A: teacher weight 0.2",
        "projected_gene": "B: gene correlation",
    }
    for path in paths:
        selected = load_selection(path)
        records.append((selected, read(path / "history.json"), path))
    seeds = sorted({record[0]["seed"] for record in records})
    for seed in seeds:
        runs = [record for record in records if record[0]["seed"] == seed]
        for split in ("fit", "tune"):
            figure, axis = plt.subplots(figsize=(8.4, 4.5))
            for selected, history, path in runs:
                steps = [row["step"] for row in history]
                scores = [row["evaluation"][split]["gene_PearsonDelta"] for row in history]
                label = labels[selected["variant"]] + f" (selected {selected['selected_step']})"
                axis.plot(
                    steps,
                    scores,
                    label=label,
                    marker="o",
                    markevery=[selected["selected_step"]],
                    markersize=5,
                )
            axis.set(
                xlabel="Completed full-FIT updates",
                ylabel="Gene Pearson Delta",
                title=f"{split.upper()} trajectory | seed {seed}"
                + (" (in-sample correction)" if split == "fit" else ""),
            )
            axis.legend(fontsize=9)
            axis.grid(alpha=0.2)
            figure.tight_layout()
            figure.savefig(output / f"{seed}_{split}_PD.png", dpi=180)
            figure.savefig(output / f"{seed}_{split}_PD.pdf")
            plt.close(figure)
        for selected, history, path in runs:
            variant = selected["variant"]
            figure, axis = plt.subplots(figsize=(8.4, 4.5))
            steps = [row["step"] for row in history]
            for term in history[0]["evaluation"]["fit"]["weighted"]:
                values = [row["evaluation"]["fit"]["weighted"][term] for row in history]
                axis.plot(steps, values, label=term)
            axis.plot(
                steps,
                [row["evaluation"]["fit"]["total"] for row in history],
                label="FIT total",
                linestyle="--",
            )
            axis.set(
                xlabel="Completed full-FIT updates",
                ylabel="Weighted FIT loss",
                title=f"{labels[variant]}: terms and total | seed {seed}",
            )
            axis.set_yscale("log")
            axis.legend(fontsize=9)
            axis.grid(alpha=0.2)
            figure.tight_layout()
            figure.savefig(output / f"{seed}_{variant}_weighted_terms.png", dpi=180)
            figure.savefig(output / f"{seed}_{variant}_weighted_terms.pdf")
            plt.close(figure)
            figure, axis = plt.subplots(figsize=(8.4, 4.5))
            for split in ("fit", "tune"):
                axis.plot(
                    steps,
                    [row["evaluation"][split]["response_subtotal"] for row in history],
                    label=split.upper(),
                )
            axis.set(
                xlabel="Completed full-FIT updates",
                ylabel="Active response subtotal (no teacher term)",
                title=f"{labels[variant]}: response loss | seed {seed}",
            )
            axis.legend(fontsize=9)
            axis.grid(alpha=0.2)
            figure.tight_layout()
            figure.savefig(output / f"{seed}_{variant}_response_loss.png", dpi=180)
            figure.savefig(output / f"{seed}_{variant}_response_loss.pdf")
            plt.close(figure)
            trace_steps = [0, 8, 32, 64]
            packets = [read(path / "traces" / f"{step}.json")["fit"] for step in trace_steps]
            for view in ("weighted_gradient_norms", "term_PD_alignment"):
                figure, axis = plt.subplots(figsize=(8.4, 4.5))
                terms = list(packets[0]["global_weighted_gradient_norms"])
                if view == "term_PD_alignment":
                    terms.append("joint")
                for term in terms:
                    values = []
                    for packet in packets:
                        if view == "weighted_gradient_norms":
                            value = packet["global_weighted_gradient_norms"][term]
                        else:
                            value = packet["gene_metric_gradient"]["alignments"][term]["cosine"]
                        values.append(np.nan if value is None else float(value))
                    axis.plot(trace_steps, values, marker="o", linestyle="none", label=term)
                if view == "weighted_gradient_norms":
                    axis.set_yscale("log")
                    ylabel = "Weighted full-parameter gradient norm"
                else:
                    axis.set_ylim(-1, 1)
                    axis.axhline(0, linewidth=0.6)
                    ylabel = "Cosine with same-state FIT PD-loss gradient"
                axis.set(
                    xlabel="Completed full-FIT updates",
                    ylabel=ylabel,
                    title=f"{labels[variant]} | seed {seed}",
                    xticks=trace_steps,
                )
                axis.legend(fontsize=8)
                axis.grid(alpha=0.2)
                figure.tight_layout()
                figure.savefig(output / f"{seed}_{variant}_{view}.png", dpi=180)
                figure.savefig(output / f"{seed}_{variant}_{view}.pdf")
                plt.close(figure)
        for field, title in [
            ("teacher_response_norm_ratio", "Teacher / response gradient norm"),
            ("teacher_vs_PD_loss_cosine", "Teacher gradient alignment with FIT PD loss"),
        ]:
            figure, axis = plt.subplots(figsize=(8.4, 4.5))
            for selected, history, path in runs:
                steps = [0, 8, 32, 64]
                values = [
                    gradient_summary(read(path / "traces" / f"{step}.json")["fit"]).get(field)
                    for step in steps
                ]
                axis.plot(
                    steps,
                    np.asarray(
                        [np.nan if value is None else float(value) for value in values], dtype=float
                    ),
                    marker="o",
                    linestyle="none",
                    label=labels[selected["variant"]],
                )
            axis.set(
                xlabel="Completed full-FIT updates",
                ylabel=title,
                title=f"{title} | seed {seed}",
                xticks=[0, 8, 32, 64],
            )
            if field.endswith("ratio"):
                axis.set_yscale("log")
            else:
                axis.set_ylim(-1, 1)
                axis.axhline(0, linewidth=0.6)
            axis.legend(fontsize=9)
            axis.grid(alpha=0.2)
            figure.tight_layout()
            figure.savefig(output / f"{seed}_{field}.png", dpi=180)
            figure.savefig(output / f"{seed}_{field}.pdf")
            plt.close(figure)


def main() -> None:
    """Export completed-run observations and separate static diagnostic figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.runs, args.out)
    figures(args.runs, args.out)


if __name__ == "__main__":
    main()
