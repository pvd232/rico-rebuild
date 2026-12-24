"""Score exact historical G graph probes and independently archived donor replay."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import yaml
from viper import api, execution
from viper.artifact_values import Readable
from viper.authoring import input, plan, stage
from viper.config import DiagnosticConfig
from viper.metrics import FloatComparator, MetricDependency, measure, metric
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, diagnostic

from rico.domain.mil.graph_diagnostics import (
    GraphDiagnostics,
    crossfit_omission,
    pearson,
    unit_rows,
)
from rico.experiments.graph_donor_replay import CHECKPOINTS, MANIFEST, SEEDS, digest

BANK_SHA = "7dab1ba94a31e0e93893df8b750907ad81213156ca7d743eb924b985aa9688d0"
RECORD_SHA = "bfe520051c8f369392ab6c160b35a29570222b15c84e0c8d5d4c57769d039329"
TRUTH_SHA = "85287feac39b377e99c8edc303e3a369f1e502471d6a64b9805d37a3d333cf21"
MANIFEST_SHA = "20aedde10a1739a1756dab36bdb7e222105b3c43a811261302c4a7bf7438ea14"
ORIGINAL_RUNS = (
    "01MAGV40GSBQW0C0PRG0WJ770P",
    "01MAGV47VZFY8S6WY1QESBKH9R",
    "01MAGV4DHWY23X4J7WEF8X9NFE",
)
UPSTREAM = (
    "cis_edges",
    "contact_present_fraction",
    "published_abc_fraction",
    "measured_dhs_h3k27ac_fraction",
    "ccre_fraction",
    "alphagenome_available_fraction",
    "occupancy_edges",
    "region_log_length_z",
    "dhs_z",
    "h3k27ac_z",
    "occupancy_fit_edges",
)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def extract_upstream(bank: Path, dest: Path) -> None:
    """Read only existing FIT targets and exact graph metadata; never a checkpoint."""
    if digest(bank) != BANK_SHA:
        raise ValueError("Original response graph bank differs")
    data = torch.load(bank, map_location="cpu", mmap=True, weights_only=True)["data"]
    e = data["episodes"]
    a = {
        k: v.numpy() for k, v in e["regulatory"].items() if isinstance(v, torch.Tensor)
    }
    assert set(np.unique(a["edge_features"][:, 4] > 0)) == {False, True}
    assert set(np.unique(a["edge_features"][:, 5] > 0)) == {False, True}
    feature = []
    links = []
    for root in e["roots"]["tune"].numpy():
        ix = np.where(a["edge_genes"] == root)[0]
        regs = a["edge_regions"][ix]
        f = a["edge_features"][ix]
        m = a["measured"][regs]
        if not len(ix):
            raise ValueError("Unexpected query without cis region")
        occ = np.isin(a["occupancy_region"], regs)
        feature.append(
            [
                len(ix),
                np.mean(f[:, 4] > 0),
                np.mean(f[:, 5] > 0),
                np.mean(m[:, 2]),
                np.mean(m[:, 3]),
                np.mean(a["availability"][regs]),
                int(occ.sum()),
                np.mean(a["region_log_length"][regs]),
                np.mean(m[:, 0]),
                np.mean(m[:, 1]),
                int(np.isin(a["occupancy_gene"][occ], e["roots"]["fit"].numpy()).sum()),
            ]
        )
        links.append(
            dict(
                region_ids=regs.tolist(),
                standardized_link_features=f.tolist(),
                measured_dhs_and_h3k27ac=m.tolist(),
                alphagenome_available=a["availability"][regs].tolist(),
            )
        )
    np.savez_compressed(
        dest / "upstream.npz",
        ids=np.asarray(data["perturbations"]["tune"]),
        fit_ids=np.asarray(data["perturbations"]["fit"]),
        fit_truth=data["fit_truth"].numpy(),
        matched=data["response_deltas"].numpy(),
        features=np.asarray(feature),
        feature_names=np.asarray(UPSTREAM),
    )
    (dest / "upstream.json").write_text(
        json.dumps(
            dict(
                bank_sha256=BANK_SHA,
                ids=data["perturbations"]["tune"],
                links=links,
                notes="FIT target and response projections already present on local scorer; no model or HOLD outcomes read",
                edge_feature_columns=[
                    "log_distance_z",
                    "log_contact_z",
                    "abc_z",
                    "promoter_z",
                    "contact_present_z",
                    "published_abc_z",
                ],
                region_columns=[
                    "dhs_z",
                    "h3k27ac_z",
                    "measured_present",
                    "ccre_present",
                ],
            ),
            indent=2,
        )
        + "\n"
    )


def bundle(root: Path, base: Path, folder: Path, donor_folder: Path | None) -> Path:
    """Bundle existing source evidence, exact native receipts and compact new replay."""
    folder.mkdir(parents=True, exist_ok=True)
    bank = (
        base.parent
        / "string112-1221-2106/string/work/sensitivity/independent/response_data.pt"
    )
    extract_upstream(bank, folder)
    paths = {
        k: base / "staging" / k for k in ("truth.npz", "source.json", "manifest.sha")
    }
    paths.update(
        {
            "native_results.json": base / "region/results.json",
            "records.tgz": base / "records.tgz",
            "upstream.npz": folder / "upstream.npz",
            "upstream.json": folder / "upstream.json",
            "probe.py": base / "staging/probe.py",
            "affine.py": base / "region/affine.py",
            "magnitude.py": base / "magnitude/replay.py",
        }
    )
    for seed in SEEDS:
        for tag in ("epoch16", "predictions", "probe"):
            k = f"{tag}_{seed}.npz"
            paths[k] = base / "staging" / k
        paths[f"affine_{seed}.json"] = base / "region" / f"affine{seed}.json"
        paths[f"magnitude_{seed}.npz"] = base / "magnitude" / f"{seed}.npz"
        if donor_folder is not None:
            for ext in ("npz", "json", "sha"):
                k = f"donor_{seed}.{ext}"
                paths[k] = donor_folder / k
    index = {
        k: dict(sha256=digest(p), bytes=p.stat().st_size) for k, p in paths.items()
    }
    out = folder / "diagnostic_packet.tgz"
    with tarfile.open(out, "w:gz", compresslevel=1) as stream:
        for name, p in paths.items():
            stream.add(p, arcname=name, recursive=False)
        encoded = json.dumps(index, indent=2).encode()
        info = tarfile.TarInfo("input_index.json")
        info.size = len(encoded)
        stream.addfile(info, io.BytesIO(encoded))
    return out


def open_npz(raw: bytes) -> dict[str, np.ndarray]:
    """NumPy preserves the original exact binary32 input arrays."""
    with np.load(io.BytesIO(raw), allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def packet(source: Readable) -> dict[str, bytes]:
    with source.open() as stream, tarfile.open(fileobj=stream, mode="r:gz") as archive:
        data = {}
        for item in archive:
            if (
                not item.isfile()
                or "/" in item.name
                or item.name in data
                or item.size > 100_000_000
            ):
                raise ValueError("Unexpected diagnostic packet member")
            s = archive.extractfile(item)
            if s is None:
                raise ValueError("Missing packet member")
            data[item.name] = s.read()
    index = json.loads(data.pop("input_index.json"))
    if set(index) != set(data) or any(
        index[k] != dict(sha256=sha(v), bytes=len(v)) for k, v in data.items()
    ):
        raise ValueError("Diagnostic packet hash differs")
    return data


def old_native_records(raw: bytes, native: Mapping[str, Any]) -> dict[str, Any]:
    """Reconstruct the retained native attempt and certified scalar measurement."""
    if sha(raw) != RECORD_SHA:
        raise ValueError("Original native record archive differs")
    results = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as a:

        def get(name: str) -> bytes:
            f = a.extractfile(name)
            if f is None:
                raise ValueError(name)
            return f.read()

        for seed, run in zip(SEEDS, ORIGINAL_RUNS, strict=True):
            base = f"experiments/graph_contribution_{run.lower()}/runs/baseline/{run}"
            terminal = get(base + "/resolved.yaml")
            term = yaml.safe_load(terminal)
            attempt = get(base + "/attempts/1/resolved.yaml")
            att = yaml.safe_load(attempt)
            measure_file = get(
                base
                + "/attempts/1/measurements/graph_contribution.mean_graph_contribution.jsonl"
            )
            if (
                term["status"] != "succeeded"
                or att["status"] != "succeeded"
                or sha(attempt) != term["attempts"][0]["sha256"]
                or sha(measure_file) != att["measurement_files"][0]["sha256"]
            ):
                raise ValueError("Archived native run receipt differs")
            row = json.loads(measure_file)
            ev = json.loads(row["producer"]["evidence"])
            if (
                ev["ref"]["digest"] != native[str(seed)]["metric"]
                or row["producer"]["run_id"] != run
            ):
                raise ValueError("Archived scalar identity differs")
            results[str(seed)] = dict(
                run=run,
                measurement_sha256=sha(measure_file),
                terminal_sha256=sha(terminal),
                attempt_sha256=sha(attempt),
                metric_ref=ev["ref"]["digest"],
                certified=ev["observation"]["status"] == "certified",
            )
    return results


def verify_source_inputs(raw: Mapping[str, bytes]) -> None:
    if sha(raw["manifest.sha"]) != MANIFEST_SHA or sha(raw["truth.npz"]) != TRUTH_SHA:
        raise ValueError("Source target or manifest differs")
    for row in raw["manifest.sha"].decode().splitlines():
        digest_, name = row.split()
        if sha(raw[name]) != digest_:
            raise ValueError("Source mismatch " + name)


def verified_seed(
    raw: Mapping[str, bytes],
    seed: int,
    source: Mapping[str, Any],
    native: Mapping[str, Any],
    names: np.ndarray,
    target: np.ndarray,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
]:
    old = open_npz(raw[f"epoch16_{seed}.npz"])
    pred = open_npz(raw[f"predictions_{seed}.npz"])
    ref = source["runs"][f"G{seed}"]
    # Staging manifest authenticates the compact TUNE-only extracts. Their
    # ZIP bytes intentionally differ from the original full checkpoint
    # prediction archives, which also contained other arrays.
    if ref["files"]["model.pt"] != CHECKPOINTS[seed] or ref["manifest"] != MANIFEST:
        raise ValueError("Checkpoint prediction provenance differs")
    np.testing.assert_array_equal(names, pred["tune_names"])
    np.testing.assert_array_equal(old["adjusted"], pred["tune"])
    on = pearson(old["adjusted"], target)
    zero = pearson(old["zero"], target)
    np.testing.assert_allclose(
        on, np.asarray(native[str(seed)]["adjusted"]) / 1e12, atol=1.1e-12, rtol=0
    )
    np.testing.assert_allclose(
        zero, np.asarray(native[str(seed)]["zero"]) / 1e12, atol=1.1e-12, rtol=0
    )
    probe = open_npz(raw[f"probe_{seed}.npz"])
    np.testing.assert_array_equal(names, probe["ids"])
    full = pearson(probe["full"], target)
    off = pearson(probe["zero"], target)
    max_drift = float(max(abs(full - on).max(), abs(off - zero).max()))
    if max_drift >= 5e-5:
        raise ValueError("Historical CPU probe parity differs")
    return old, probe, on, zero, full, max_drift


def verify_arrays(raw: Mapping[str, bytes]) -> dict[str, Any]:
    verify_source_inputs(raw)
    source = json.loads(raw["source.json"])
    native = json.loads(raw["native_results.json"])
    receipts = old_native_records(raw["records.tgz"], native)
    truth = open_npz(raw["truth.npz"])
    names = truth["perts"]
    target = truth["historical"]
    if target.shape != (82, 5000):
        raise ValueError("Unexpected TUNE axis")
    scores = []
    features = {}
    omissions = {}
    magn = {}
    drift = {}
    for seed in SEEDS:
        old, probe, on, zero, full, max_drift = verified_seed(
            raw, seed, source, native, names, target
        )
        scores.append((on, zero))
        drift[str(seed)] = max_drift
        for k in (
            "entropy",
            "relations",
            "relative_norm",
            "cosine",
            "nodes",
            "missing",
            "annotations",
            "tv",
            "overlap",
        ):
            features.setdefault(k, []).append(probe[k])
        features.setdefault("imputed_fraction", []).append(
            probe["missing"] / np.maximum(probe["nodes"], 1)
        )
        features.setdefault("effective_raw", []).append(old["effective"][:, 0])
        features.setdefault("effective_adjusted", []).append(old["effective"][:, 1])
        for k in probe:
            if k.startswith("omit_"):
                delta = pearson(probe[k], target) - full
                np.testing.assert_allclose(
                    delta,
                    -np.asarray(native[str(seed)]["probe"]["effects"][k[5:]]),
                    atol=1e-12,
                    rtol=0,
                )
                omissions.setdefault(k[5:], []).append(delta)
        affine = json.loads(raw[f"affine_{seed}.json"])
        np.testing.assert_array_equal(names, affine["ids"])
        for k in affine["rows"][0]:
            features.setdefault("region_" + k, []).append(
                np.array([r[k] for r in affine["rows"]])
            )
        m = open_npz(raw[f"magnitude_{seed}.npz"])
        np.testing.assert_array_equal(names, m["ids"])
        np.testing.assert_array_equal(m["full"], probe["full"])
        for k in ("off", "attenuate", "matched", "reverse"):
            magn.setdefault(k, []).append(pearson(m[k], target) - full)
    d = GraphDiagnostics(names, np.asarray(scores)[:, 0], np.asarray(scores)[:, 1])
    u = open_npz(raw["upstream.npz"])
    np.testing.assert_array_equal(names, u["ids"])
    upstream = json.loads(raw["upstream.json"])
    np.testing.assert_array_equal(names, upstream["ids"])
    assert upstream["bank_sha256"] == BANK_SHA
    f = {k: np.asarray(v) for k, v in features.items()}
    f.update(
        {str(k): v for k, v in zip(u["feature_names"], u["features"].T, strict=True)}
    )
    o = {k: np.asarray(v) for k, v in omissions.items()}
    # Individual candidate intervention is selected entirely out-of-query on
    # TUNE; these are descriptive, not an untouched test set.
    linked = np.stack(
        [
            f["region_" + k].mean(0)
            for k in (
                "distance",
                "contact",
                "abc",
                "promoter",
                "contact_present",
                "published",
            )
        ],
        axis=1,
    )
    learnt = np.stack(
        [
            f["region_" + k].mean(0)
            for k in (
                "degree",
                "gate",
                "concentration",
                "regulatory_weight",
                "affine_norm",
                "affine_cos",
            )
        ],
        axis=1,
    )
    learnt[:, 0] = np.log1p(learnt[:, 0])
    result = d.summarize(f, o)
    result.update(
        split="TUNE only",
        hold="not evaluated; no HOLD selection",
        seed=list(SEEDS),
        epoch=16,
        source_receipts=receipts,
        cpu_score_max_drift=drift,
        source_hashes={k: sha(v) for k, v in raw.items()},
        crossfit_region_omission={
            k: crossfit_omission(x, o["region_to_gene"])
            for k, x in (
                ("upstream", linked),
                ("learned", learnt),
                ("combined", np.column_stack((linked, learnt))),
            )
        },
        crossfit_robust_sensitivity=crossfit_omission(
            learnt, o["region_to_gene"], clip=0.01
        ),
        final_affine_variants={
            k: d.effects_by_cohort(np.asarray(v)) for k, v in magn.items()
        },
    )
    if all(f"donor_{s}.npz" in raw for s in SEEDS):
        result["donor_replay"] = donor_diagnostics(raw, d, target, u)
    return result


def verified_donor(
    raw: Mapping[str, bytes],
    seed: int,
    i: int,
    d: GraphDiagnostics,
    target: np.ndarray,
    upstream: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    name = f"donor_{seed}.npz"
    a = open_npz(raw[name])
    for line in raw[f"donor_{seed}.sha"].decode().splitlines():
        expected, member = line.split()
        if sha(raw[member]) != expected:
            raise ValueError("Replay checksum differs")
    receipt = json.loads(raw[f"donor_{seed}.json"])
    if (
        receipt["checkpoint"] != CHECKPOINTS[seed]
        or receipt["output_sha256"] != sha(raw[name])
        or str(a["checkpoint_sha256"]) != CHECKPOINTS[seed]
        or str(a["manifest_sha256"]) != MANIFEST
    ):
        raise ValueError("Replay source identity differs")
    np.testing.assert_array_equal(a["ids"], d.names)
    np.testing.assert_array_equal(a["fit_ids"], upstream["fit_ids"])
    on = pearson(a["on_prediction"], target)
    zero = pearson(a["zero_prediction"], target)
    np.testing.assert_allclose(on, d.graph_on[i], atol=5e-5, rtol=0)
    np.testing.assert_allclose(zero, d.graph_zero[i], atol=5e-5, rtol=0)
    probe = open_npz(raw[f"probe_{seed}.npz"])
    np.testing.assert_allclose(
        pearson(a["region_off_prediction"], target),
        pearson(probe["omit_region_to_gene"], target),
        atol=6e-5,
        rtol=0,
    )
    return a


def root_proxy_metrics(
    a: Mapping[str, np.ndarray],
    metrics: dict[str, dict[str, list[np.ndarray]]],
    global_quality: np.ndarray,
    fit_truth: np.ndarray,
    target: np.ndarray,
) -> None:
    indices = a["root_proxy_donor_indices"]
    p = a["root_proxy_weights"]
    if (
        indices.shape != (82, 16)
        or p.shape != indices.shape
        or (indices < 0).any()
        or (indices >= 1703).any()
    ):
        raise ValueError("Root proxy axis differs")
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6, rtol=0)
    proxy = np.zeros_like(a["on_weights"])
    np.put_along_axis(proxy, indices, p, axis=1)
    metrics.setdefault("root_proxy", {}).setdefault("donor_quality", []).append(
        (proxy * global_quality).sum(1)
    )
    metrics["root_proxy"].setdefault("mixture", []).append(
        pearson(proxy @ fit_truth, target)
    )


def donor_diagnostics(
    raw: Mapping[str, bytes],
    d: GraphDiagnostics,
    target: np.ndarray,
    upstream: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    y = unit_rows(target)
    fit_truth = np.asarray(upstream["fit_truth"], dtype=np.float64)
    matched = np.asarray(upstream["matched"], dtype=np.float64)
    global_quality = y @ unit_rows(fit_truth).T
    matched_quality = y @ unit_rows(matched).T
    metrics: dict[str, dict[str, list[np.ndarray]]] = {}
    donor_rows = []
    for i, seed in enumerate(SEEDS):
        a = verified_donor(raw, seed, i, d, target, upstream)
        for mode in ("on", "zero", "region_off"):
            w = a[mode + "_weights"]
            adj = a[mode + "_adjusted_weights"]
            for v in (w, adj):
                if v.shape != global_quality.shape or (v < 0).any():
                    raise ValueError("Invalid donor distribution")
                np.testing.assert_allclose(v.sum(1), 1, atol=1e-5, rtol=0)
            vals = dict(
                pearson=pearson(a[mode + "_prediction"], target),
                decoder_pearson=pearson(a[mode + "_base"], target),
                raw_effective=1 / np.square(w).sum(1),
                adjusted_effective=1 / np.square(adj).sum(1),
                raw_donor_quality=(w * global_quality).sum(1),
                adjusted_donor_quality=(adj * global_quality).sum(1),
                raw_matched_quality=(w * matched_quality).sum(1),
                adjusted_matched_quality=(adj * matched_quality).sum(1),
                raw_mixture=pearson(w @ fit_truth, target),
                adjusted_mixture=pearson(adj @ fit_truth, target),
            )
            for k, v in vals.items():
                metrics.setdefault(mode, {}).setdefault(k, []).append(v)
        root_proxy_metrics(a, metrics, global_quality, fit_truth, target)
        # Exact moved probability mass and direction among actual measured FIT
        # donor responses. Record identities for largest positive/negative moves.
        for comparison in ("zero", "region_off"):
            for kind in ("weights", "adjusted_weights"):
                delta = a["on_" + kind] - a[comparison + "_" + kind]
                pos = np.maximum(delta, 0)
                neg = np.maximum(-delta, 0)
                mass = pos.sum(1)
                label = f"on_minus_{comparison}_{kind}"
                for k, v in dict(
                    tv=mass,
                    top16_overlap=np.asarray(
                        [
                            len(set(x).intersection(y))
                            for x, y in zip(
                                np.argsort(a["on_" + kind], axis=1)[:, -16:],
                                np.argsort(a[comparison + "_" + kind], axis=1)[:, -16:],
                                strict=True,
                            )
                        ]
                    ),
                    quality_change=(delta * global_quality).sum(1),
                    quality_added=(pos * global_quality).sum(1)
                    / np.maximum(mass, 1e-15),
                    quality_removed=(neg * global_quality).sum(1)
                    / np.maximum(mass, 1e-15),
                ).items():
                    metrics.setdefault(label, {}).setdefault(k, []).append(v)
                for q in range(len(d.names)):
                    order = np.argsort(delta[q])
                    names = upstream["fit_ids"]
                    donor_rows.append(
                        dict(
                            seed=seed,
                            gene=str(d.names[q]),
                            comparison=label,
                            added=[
                                dict(
                                    gene=str(names[j]),
                                    weight=float(delta[q, j]),
                                    pearson=float(global_quality[q, j]),
                                )
                                for j in order[-3:][::-1]
                            ],
                            removed=[
                                dict(
                                    gene=str(names[j]),
                                    weight=float(delta[q, j]),
                                    pearson=float(global_quality[q, j]),
                                )
                                for j in order[:3]
                            ],
                        )
                    )
    all_metrics = {
        mode: {k: np.asarray(v) for k, v in values.items()}
        for mode, values in metrics.items()
    }
    contrasts = {
        f"on_minus_{m}": {
            k: d.effects_by_cohort(all_metrics["on"][k] - all_metrics[m][k])
            for k in all_metrics["on"]
        }
        for m in ("zero", "region_off")
    }
    return dict(
        mode_summary={
            mode: {k: d.effects_by_cohort(v) for k, v in values.items()}
            for mode, values in all_metrics.items()
        },
        contrasts=contrasts,
        root_proxy_association={
            k: d.feature_by_cohort(v) for k, v in all_metrics["root_proxy"].items()
        },
        per_query={
            mode: {k: v.tolist() for k, v in values.items()}
            for mode, values in all_metrics.items()
        },
        largest_donor_moves=donor_rows,
    )


@metric(metric_id="g_graph_contribution_tune")
def graph_contribution(report: Readable) -> float:
    return float(json.loads(report.read_bytes())["effect"]["all"]["mean"])


@diagnostic(config=DiagnosticConfig)
def analyze(context: StageContext[DiagnosticConfig]) -> None:
    report = verify_arrays(packet(context.input_file("packet")))
    context.outputs["report"].write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


def run(root: Path, folder: Path) -> Path:
    comp = measure(
        graph_contribution,
        dependencies=(
            MetricDependency(source="artifact", name="report", data_role=DataRole.TUNE),
        ),
        comparator=FloatComparator(mode="exact"),
    )
    decl = stage(
        analyze,
        stage_id="g_graph_diagnostic",
        inputs={
            "packet": input(
                "packet",
                path=(folder / "diagnostic_packet.tgz").as_posix(),
                data_role=DataRole.TUNE,
            )
        },
        outputs={
            "report": output(relative_path="report.json", data_role=DataRole.TUNE)
        },
        computations=(comp,),
        file_access="declared",
        reuse="never",
    )
    result = execution.run(
        plan(stage=decl, output="report", framework="numpy", seed=123465), root=root
    )
    print(result.path, api.verify_run(run=result.path), flush=True)
    return result.path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folder", type=Path, default=Path("inputs/recovered/graph_diagnostics")
    )
    parser.add_argument("--donor-folder", type=Path, default=None)
    parser.add_argument("--bundle-only", action="store_true")
    args = parser.parse_args()
    base = Path.home() / "Library/Application Support/RICO/barrio-diagnostics-11b02529"
    bundle(Path.cwd(), base, args.folder, args.donor_folder)
    if not args.bundle_only:
        run(Path.cwd(), args.folder)
