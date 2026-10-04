"""Read-only evidence registry, computation parity, and checkpoint interventions."""

import argparse
import gc
import gzip
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from probe_shared_process_programs import (
    ProcessPrograms,
    ProgramSharedDecoder,
    evaluate,
    load_arm,
    load_environment,
    prepare,
    sha,
)

from rico.domain.regulatory_response_graph import RELATIONS


def graph_audit(graph, ep, a):
    records = []
    summaries = {}
    output_sets = {}
    gene_sets = {}

    def add_table(
        component, relation, source, target, weight, source_axis, target_axis
    ):
        keys = source.astype(np.int64) * len(target_axis) + target
        unique, counts = np.unique(keys, return_counts=True)
        summaries[component + "/" + relation] = dict(
            edges=len(keys),
            unique_pairs=len(unique),
            duplicate_rows=int(len(keys) - len(unique)),
            max_pair_multiplicity=int(counts.max()) if len(counts) else 0,
        )
        for s, t, w in zip(source, target, weight):
            records.append(
                dict(
                    component=component,
                    relation=relation,
                    source=str(source_axis[s]),
                    target=str(target_axis[t]),
                    weight=float(w),
                )
            )
        return set(zip(map(str, source_axis[source]), map(str, target_axis[target])))

    for i, name in enumerate(graph["relation_names"].astype(str)):
        ix = graph[f"edge_{i}_index"]
        add_table(
            "activity",
            name,
            ix[0],
            ix[1],
            graph[f"edge_{i}_weight"],
            graph["state_ids"],
            graph["state_ids"],
        )
    for i, name in enumerate(graph["output_relations"].astype(str)):
        ix = graph[f"output_{i}_index"]
        output_sets[name] = add_table(
            "terminal",
            name,
            ix[0],
            ix[1],
            graph[f"output_{i}_weight"],
            graph["state_ids"],
            graph["output_hgnc"],
        )
    ids = ep.regulatory["hgnc_ids"].astype(str)
    assert len(ids) == ep.gene_count
    axis = np.concatenate(
        (ids, np.array([f"region:{i}" for i in range(ep.region_count)]))
    )
    for relation, name in enumerate(RELATIONS):
        src = []
        dst = []
        weight = []
        for v, edges in enumerate(ep.adjacency):
            s, w, _ = edges[relation]
            src.extend(s)
            dst.extend([v] * len(s))
            weight.extend(w)
        gene_sets[name] = add_table(
            "heterogeneous",
            name,
            np.array(src, np.int64),
            np.array(dst, np.int64),
            np.array(weight),
            axis,
            axis,
        )
    overlap = []
    names = list(output_sets)
    for i, x in enumerate(names):
        for y in names[i + 1 :]:
            common = output_sets[x] & output_sets[y]
            if common:
                overlap.append(
                    dict(
                        left=x,
                        right=y,
                        shared_pairs=len(common),
                        examples=sorted(common)[:3],
                    )
                )
    cross = []
    for x in ("activation_up", "repression_up", "unsigned_up"):
        for y in names:
            common = gene_sets[x] & output_sets[y]
            if common:
                cross.append(
                    dict(
                        heterogeneous=x, terminal=y, shared_canonical_pairs=len(common)
                    )
                )
    witnesses = Counter()
    path = a.graph_run / "route_witnesses.jsonl.gz"
    with gzip.open(path, "rt") as handle:
        for line in handle:
            row = json.loads(line)
            witnesses[
                (row["source"], row["target"], row["relation"], row["output"])
            ] += 1
    typed = [
        (r["source"], r["target"], r["relation"], r["component"] == "terminal")
        for r in records
        if r["component"] in ("activity", "terminal")
    ]
    missing = Counter(
        r["component"] + "/" + r["relation"]
        for r in records
        if r["component"] in ("activity", "terminal")
        and (r["source"], r["target"], r["relation"], r["component"] == "terminal")
        not in witnesses
    )
    with gzip.open(a.out / "evidence_registry.jsonl.gz", "wt") as handle:
        for row in records:
            key = (
                row["source"],
                row["target"],
                row["relation"],
                row["component"] == "terminal",
            )
            row["witness_records"] = (
                witnesses.get(key, 0) if row["component"] != "heterogeneous" else None
            )
            row["asset"] = (
                (
                    "interaction_graph.pt"
                    if row["relation"] == "interaction"
                    else (
                        "relations.pt"
                        if row["relation"] in RELATIONS[:8]
                        else "regulatory_features.npz"
                    )
                )
                if row["component"] == "heterogeneous"
                else "mechanism_graph.npz"
            )
            handle.write(json.dumps(row) + "\n")
    seeds = np.stack((graph["seed_query"], graph["seed_node"], graph["seed_role"]), 1)
    return dict(
        tables=summaries,
        seed_rows=len(seeds),
        unique_typed_seeds=len(np.unique(seeds, axis=0)),
        terminal_cross_relation_overlap=overlap,
        heterogeneous_terminal_overlap=cross,
        signed_target_conflicts=len(
            output_sets.get("curated_signed_positive", set())
            & output_sets.get("curated_signed_negative", set())
        ),
        witness_file_sha256=sha(path),
        compiled_records_without_local_witness=dict(missing),
        repeated_witness_keys=sum(v > 1 for v in witnesses.values()),
        witness_note="Missing local witness does not mean no provenance: graph_receipt.json pins inherited source graphs. The final witness archive is not a complete per-edge provenance index.",
        canonical_gene_axis="Existing pinned HGNC axes; no symbol/alias resolution introduced. Region IDs are indices scoped to the hashed AG asset.",
        source_reuse=[
            dict(
                source="HGNC family/CORUM/GO",
                roles=[
                    "Family64 identity and fallback similarity",
                    "process/complex assignments where compiled",
                ],
            ),
            dict(
                source="Curated TF targets",
                roles=["response-message relations", "activity terminal targets"],
            ),
            dict(
                source="AG",
                roles=[
                    "region/occupancy/cis context encoders",
                    "compiled proximal/distal terminal links",
                ],
            ),
        ],
        mutation="No edges, weights, normalization, mappings, or source assets changed.",
        registry_sha256=sha(a.out / "evidence_registry.jsonl.gz"),
    )


def parity_and_speed(model, queries):
    p = model.activity
    params = [v for v in p.parameters() if v.requires_grad]
    p.execution = "separate"
    left = p(queries)
    weight = torch.linspace(-0.3, 0.7, left.numel(), device="cuda").reshape_as(left)
    gl = torch.autograd.grad(
        (left * weight).sum() / left.numel(), params, allow_unused=True
    )
    p.execution = "batched"
    right = p(queries)
    gr = torch.autograd.grad(
        (right * weight).sum() / right.numel(), params, allow_unused=True
    )
    torch.testing.assert_close(left, right, rtol=2e-5, atol=1e-7)
    errors = []
    for x, y in zip(gl, gr):
        assert (x is None) == (y is None)
        if x is not None:
            torch.testing.assert_close(x, y, rtol=2e-4, atol=1e-7)
            errors.append(float((x - y).abs().max()))
    result = dict(
        value_max_abs=float((left - right).abs().max()),
        gradient_max_abs=max(errors),
        gradient_parameters=len(errors),
    )
    del left, right, gl, gr, weight
    for mode in ("separate", "batched"):
        p.execution = mode
        for _ in range(2):
            value = p(queries)
            torch.autograd.grad(value.square().mean(), params, allow_unused=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for _ in range(5):
            value = p(queries)
            torch.autograd.grad(value.square().mean(), params, allow_unused=True)
        torch.cuda.synchronize()
        result[mode] = dict(
            forward_backward_seconds=(time.perf_counter() - started) / 5,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        )
    result["scope"] = (
        "Activity branch only, 32-query forward/backward; no optimizer updates or end-to-end speed claim."
    )
    result["selected_execution"] = (
        "batched"
        if result["batched"]["forward_backward_seconds"]
        < 0.95 * result["separate"]["forward_backward_seconds"]
        else "separate"
    )
    p.execution = result["selected_execution"]
    return result


def load_program(a, env, label, training, receipt):
    model, cfg, opt, gain_opt, source = load_arm(a, env, label, training)
    model.shared_decoder = ProgramSharedDecoder.expand(model.shared_decoder)
    model.activity = ProcessPrograms(
        model.activity, env[1], receipt["capacity"]["rank"]
    )
    path = a.completed_run / (label + ".pt")
    assert sha(path) == receipt["arms"][label]["checkpoint_sha256"]
    model.load_state_dict(
        torch.load(path, map_location="cuda", weights_only=True)["state_dict"],
        strict=True,
    )
    del opt, gain_opt
    return model, cfg


def main():
    ap = argparse.ArgumentParser()
    for name in (
        "run",
        "graph-run",
        "regulatory-assets",
        "checkpoints",
        "completed-run",
        "out",
    ):
        ap.add_argument("--" + name, type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    env = load_environment(a, "integration.json")
    inputs, graph, ctx, fit, ep, keys, shift, truth, offsets = env
    training = json.loads((a.checkpoints / "fresh_training.json").read_text())
    receipt = json.loads((a.completed_run / "program_probe.json").read_text())
    idx = torch.randperm(
        len(keys),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(142161),
    )[:128]
    monitor = (idx, prepare(ep, ep.roots["fit"][idx]))
    all_arrays = {}
    result = dict(
        status="running",
        revision=os.environ["GITHUB_SHA"],
        run_id=os.environ["GITHUB_RUN_ID"],
        graph_sha256=inputs["graph_sha256"],
        AG_sha256=sha(a.regulatory_assets / "regulatory_features.npz"),
        parent_checkpoints={
            s: receipt["arms"][s]["checkpoint_sha256"]
            for s in ("program_real", "program_rewired")
        },
        protocol="Checkpoint interventions; zero training updates. TUNE/HOLD descriptive development evidence, no checkpoint or gain selection. Direct-only changes the added program propagation depth from 12 to 0 and keeps its learned maps/calibration. It is not a matched retraining of a seed-only model.",
        arms={},
    )

    def write():
        (a.out / "cleanup_audit.json").write_text(json.dumps(result, indent=2) + "\n")

    result["archive/evidence"] = graph_audit(graph, ep, a)
    write()
    print("EVIDENCE_AUDIT", json.dumps(result["archive/evidence"]), flush=True)
    for label in ("program_real", "program_rewired"):
        model, cfg = load_program(a, env, label, training, receipt)
        arm = result["arms"][label] = {}
        cache = {}
        arm["reference"], reference = evaluate(
            model, ctx, keys, shift, truth, monitor, offsets, cache=cache
        )
        assert (
            max(
                abs(arm["reference"][k] - receipt["arms"][label]["after"][k])
                for k in arm["reference"]
            )
            < 3e-7
        )
        arm["saved_checkpoint_replay"] = True
        if label == "program_real":
            result["computation_cleanup"] = parity_and_speed(model, idx[:32])
            check, arr = evaluate(
                model, ctx, keys, shift, truth, monitor, offsets, cache=cache
            )
            result["computation_cleanup"]["score_max_abs"] = max(
                abs(check[k] - arm["reference"][k]) for k in check
            )
            assert result["computation_cleanup"]["score_max_abs"] < 3e-7
            del arr
            result["active_model"] = dict(
                core=type(model.core).__name__,
                activity=type(model.activity).__name__,
                activity_engine=type(model.activity.base).__name__,
                decoder=type(model.shared_decoder).__name__,
                gene_relations=list(RELATIONS),
                terminal_channels=list(model.activity.base.outputs),
                AG_route=[getattr(x, "ag_route", None) for x in model.core.layers],
                activity_depth=model.activity.base.depth,
                program_groups=len(model.activity.pool_count),
                program_rank=model.activity.U.shape[1],
                parameter_counts={
                    prefix: sum(
                        p.numel()
                        for n, p in model.named_parameters()
                        if n.startswith(prefix)
                    )
                    for prefix in (
                        "core.",
                        "activity.base.",
                        "activity.U",
                        "activity.V",
                        "shared_decoder.",
                    )
                },
                frozen_parameter_names=[
                    n for n, p in model.named_parameters() if not p.requires_grad
                ],
                obsolete_readout_instantiated=any(
                    type(m).__name__ == "JointGeneReadout" for m in model.modules()
                ),
            )
        model.activity.execution = result["computation_cleanup"]["selected_execution"]
        context_cache = {}
        arm["interventions"] = {}
        active = list(model.core.active)
        reference_scale = float(model.shared_decoder.response_rms)
        names = (
            "program_off",
            "terminals_off",
            "both_activity_readouts_off",
            "program_direct_only",
            "direct_program_terminals_off",
            "AG_context_off",
            "AG_terminals_off",
            "AG_both_off",
        )
        off_predictions = {}
        for name in names:
            p = model.activity
            p.enabled = True
            p.program_enabled = True
            p.base.enabled = True
            p.program_depth = None
            p.output_mask = None
            model.core.active = list(active)
            if name in ("program_off", "both_activity_readouts_off"):
                p.program_enabled = False
            if name in (
                "terminals_off",
                "both_activity_readouts_off",
                "direct_program_terminals_off",
            ):
                p.base.enabled = False
            if name in ("program_direct_only", "direct_program_terminals_off"):
                p.program_depth = 0
            if name in ("AG_context_off", "AG_both_off"):
                model.core.active[8:] = [False] * 4
            if name in ("AG_terminals_off", "AG_both_off"):
                p.output_mask = torch.tensor(
                    [float("ag_" not in s) for s in p.outputs], device="cuda"
                )
            scores, arr = evaluate(
                model,
                ctx,
                keys,
                shift,
                truth,
                monitor,
                offsets,
                cache=context_cache
                if name in ("AG_context_off", "AG_both_off")
                else cache,
            )
            row = dict(
                scores=scores,
                prediction_change_RMS_in_FIT_reference_units={},
                paired_change={},
            )
            for split in truth:
                d = arr[split]["pd"] - reference[split]["pd"]
                ix = torch.randint(
                    len(d),
                    (1000, len(d)),
                    device="cuda",
                    generator=torch.Generator(device="cuda").manual_seed(77812),
                )
                row["paired_change"][split] = dict(
                    mean=float(d.mean()),
                    conditional_CI95=torch.quantile(
                        d[ix].mean(1), d.new_tensor([0.025, 0.975])
                    )
                    .cpu()
                    .tolist(),
                )
                row["prediction_change_RMS_in_FIT_reference_units"][split] = float(
                    (arr[split]["prediction"] - reference[split]["prediction"])
                    .square()
                    .mean()
                    .sqrt()
                    / reference_scale
                )
                all_arrays[label + "_" + name + "_" + split] = (
                    arr[split]["pd"].cpu().numpy()
                )
            arm["interventions"][name] = row
            if name in ("program_off", "program_direct_only"):
                off_predictions[name] = {s: arr[s]["prediction"].clone() for s in truth}
            del arr
        arm["direct_vs_propagated_program_effect_RMS"] = {
            s: dict(
                propagated=float(
                    (reference[s]["prediction"] - off_predictions["program_off"][s])
                    .square()
                    .mean()
                    .sqrt()
                    / reference_scale
                ),
                direct=float(
                    (
                        off_predictions["program_direct_only"][s]
                        - off_predictions["program_off"][s]
                    )
                    .square()
                    .mean()
                    .sqrt()
                    / reference_scale
                ),
            )
            for s in truth
        }
        p.program_enabled = True
        p.base.enabled = True
        p.program_depth = None
        p.output_mask = None
        model.core.active = active
        replay, _ = evaluate(
            model, ctx, keys, shift, truth, monitor, offsets, cache=cache
        )
        assert max(abs(replay[k] - arm["reference"][k]) for k in replay) < 3e-7
        arm["restored_after_interventions"] = True
        for s in truth:
            all_arrays[label + "_reference_" + s] = reference[s]["pd"].cpu().numpy()
        write()
        print("CLEANUP_ARM", label, json.dumps(arm), flush=True)
        del model, reference, off_predictions, cache, context_cache
        gc.collect()
        torch.cuda.empty_cache()
    result.update(
        status="complete", seconds=time.perf_counter() - started, training_updates=0
    )
    np.savez_compressed(a.out / "intervention_scores.npz", **all_arrays)
    write()
    print("CLEANUP_RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
