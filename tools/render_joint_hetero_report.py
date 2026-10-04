"""Render the paired graph experiment report and evaluated-candidate manifest."""

import argparse
import json
import statistics as st
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    args = p.parse_args()
    folder = args.repo / "archive/reports/direct_mil_gap/joint_hetero"
    d = json.loads((folder / "analysis.json").read_text())
    a = d["aggregate"]
    b = d["baseline_mean"]
    rows = d["rows"]
    grads = d["gradient_profiles"]
    assert a["interaction"]["n"] == a["hetero"]["n"] == 3
    complete = [v for v in rows if not v.get("failed")]
    assert len(complete) == 8 and all(v["verification"]["verified"] for v in d["runs"])
    report = [
        "# Joint heterogeneous response graph — matched results",
        "",
        f"Full heterogeneous mean HOLD PD: **{a['hetero']['hold_PD']:.9f}**, +{a['hetero']['hold_delta_baseline']:.9f} over the original Interaction112 baseline. Three independent students, fixed teacher 123460; no prediction ensemble.",
        "",
        "Historical treated cells, current 5-MAD controls, expanded 1,703 FIT / 82 TUNE / 272 HOLD, 5,000 genes. RICO CP10K/log1p/global-control Pearson delta.",
        "",
        "## Mean scores",
        "",
        "| Architecture | Students | TUNE PD | HOLD PD | HOLD change vs original |",
        "|---|---:|---:|---:|---:|",
        f"| Original Interaction112 baseline |3|{b['tune_PD']:.9f}|{b['hold_PD']:.9f}|—|",
        "| Previous frozen residual GRN+DepMap+AG candidate |3|0.661306951|0.618535222|+0.000113589|",
    ]
    for arm, label in [
        ("interaction", "Joint operator, Interaction112 only"),
        ("hetero", "Joint operator, Interaction112+GRN+DepMap"),
    ]:
        v = a[arm]
        report.append(
            f"|{label}|3|{v['tune_PD']:.9f}|{v['hold_PD']:.9f}|{v['hold_delta_baseline']:+.9f}|"
        )
    report += [
        "",
        "The previous residual candidate used an eight-epoch frozen-backbone continuation. Its row is historical context, not a matched isolation of residual versus nonresidual parameterization. The current controlled comparisons use fresh 16-epoch students.",
        "",
        f"The full graph improves HOLD over the new Interaction112-only operator in all three seeds (mean +{a['hetero']['hold_PD'] - a['interaction']['hold_PD']:.9f}). Interaction112-only leads mean TUNE by {a['interaction']['tune_PD'] - a['hetero']['tune_PD']:.9f}; this exceeds the predeclared 1e-5 tie band. Both improve TUNE over the original baseline. HOLD has been used during development, and this result is not an untouched-test or external-paper SOTA claim.",
        "",
        "Both confirmed variants are retained as evaluated candidates. No production pointer was changed. Under the declared mean-validation policy, Interaction112-only is preferred; the full heterogeneous graph is the HOLD leader and exceeds 0.620.",
        "",
        "## Canonical seed scores",
        "",
        "| Student seed | Original HOLD | Joint Interaction HOLD | Full heterogeneous HOLD | Full minus original |",
        "|---|---:|---:|---:|---:|",
    ]
    for seed in (123460, 123461, 123462):
        rr = {v["arm"]: v for v in rows if v["seed"] == seed}
        old = d["baseline"][str(seed)]["hold_PD"]
        report.append(
            f"|{seed}|{old:.9f}|{rr['interaction']['hold_PD']:.9f}|{rr['hetero']['hold_PD']:.9f}|{rr['hetero']['hold_PD'] - old:+.9f}|"
        )
    ag = a["hetero_ag"]
    ag_diff = next(
        v for v in d["paired_differences"] if v["contrast"] == "hetero_ag minus hetero"
    )
    ag_grad = next(v for v in grads if v["arm"] == "hetero_ag")
    report += [
        "",
        "## AlphaGenome",
        "",
        f"Seed 123460: AG TUNE {ag['tune_PD']:.9f}, HOLD {ag['hold_PD']:.9f}. Increment over the same full graph: TUNE {ag_diff['tune']:+.9f}, HOLD {ag_diff['hold']:+.9f}. This is near-neutral and was not expanded into further seed or wrong-TF sweeps. The full graph's three-seed result does not include AG.",
        "",
        f"Eta ended at {ag_grad['final']['eta']:.6f}; maximum logged edge multiplier {ag_grad['AG_max_multiplier']:.6f}. All weighted final-probe eta gradients have the same sign; the alignment contribution is largest. Larger alignment gradients do not establish conflicting optimization.",
        "",
        "## Initialization and comparison controls",
        "",
        "- All arms had identical student/scorer/GenePT/graph-interface tensors and bitwise-identical initial queries at each seed. Named component RNG streams were isolated from construction order.",
        "- The original zero graph-interface initialization was common to all arms. Inner graph, GenePT and AG gradients were zero on the first step and nonzero on the second, as expected behind the common zero graph interface.",
        "- Relation value/self maps began as identities, with small nonzero attention/gate parameters, normalized relation mixing and the original 0.38 neighbor blend. No new LayerNorm or response-amplitude removal was introduced.",
        "- AG/no-AG graph outputs were bitwise identical at eta = 0. AG modulation remains effective for singleton edges.",
        "- Fresh legacy seed 123460 reproduced archived TUNE and HOLD predictions bitwise after the full training budget. Input order, donor masks and noise-RNG hashes agree across all compared arms within each seed.",
        "- Direct masked-KNN and poisoned-response checks passed. Compact two-hop output and gradients matched an independent full-global-graph calculation; chunked output/gradient parity also passed.",
        "- Teacher, population, prior assets, reconstruction loss, optimizer schedule and scorer were fixed. The complete FIT leave-one-out reconstruction was retained, with checkpointing only for memory management.",
        "- Training gain 1 / shift ridge 10,000 / temperature multiplier 1 and inference gain 2 / shift ridge 100 / temperature multiplier 0.975 were explicitly held common. There was no calibration or checkpoint-selection sweep.",
        "- Full heterogeneous trainable parameters: 465,541 versus 292,613 in the new Interaction112-only operator. This tests the complete relation-aware architecture; it does not isolate extra capacity from biological edge information or attribute a standalone lift to DepMap.",
        "",
        "## Gradients and magnitudes",
        "",
        f"Across eight fits, largest total gradient L2 was {max(g['max_gradient_norm'] for g in grads):.6f}; {sum(g['clipped_steps'] for g in grads)} steps clipped at 5. No nonfinite or guard stops occurred. Largest full-heterogeneous graph RMS was {max(g['max_graph_rms'] for g in grads if g['arm'] == 'hetero'):.6f}; largest GenePT-addition RMS was {max(g['max_GenePT_rms'] for g in grads if g['arm'] == 'hetero'):.6f}.",
        "",
        "Final FIT-probe means for the full heterogeneous graph; loss gradients include their actual training weights. Cosines compare combined coefficient/gene retrieval gradients against alignment gradients.",
        "",
        "| Parameter group | Alignment L2 | Gene loss L2 | Total gradient / parameter norm | Retrieval–alignment cosine |",
        "|---|---:|---:|---:|---:|",
    ]
    full = [g["final"] for g in grads if g["arm"] == "hetero"]
    keys = ["GenePT", "graph_to_student"] + [
        k for k in full[0]["total"]["groups"] if "/messages/" in k
    ]
    for key in keys:
        al = st.mean(v["per_loss"]["alignment"]["groups"][key]["norm"] for v in full)
        ge = st.mean(
            v["per_loss"]["gene_correlation"]["groups"][key]["norm"] for v in full
        )
        rel = st.mean(v["total"]["groups"][key]["relative_norm"] for v in full)
        cos = st.mean(v["retrieval_gradient_cosines"][key]["alignment"] for v in full)
        report.append(f"|{key}|{al:.6g}|{ge:.6g}|{rel:.6g}|{cos:.4f}|")
    grouped = {}
    for entry in d["error_profiles"]:
        if entry["arm"] != "hetero":
            continue
        for row in entry["profiles"]["hold"]:
            grouped.setdefault(row["group"], []).append(row)
    report += [
        "",
        "## Error profile",
        "",
        "HOLD response bands use FIT-derived cutpoints, so their HOLD counts are unequal. Family groups overlap. These are descriptive profiles, not independent significance tests.",
        "",
        "| Group | Perturbations | Mean HOLD PD | Mean change vs original |",
        "|---|---:|---:|---:|",
    ]
    names = [k for k in grouped if k.startswith("FIT_")] + sorted(
        k for k, v in grouped.items() if k.startswith("HGNC:") and v[0]["n"] >= 10
    )
    for name in names:
        rr = grouped[name]
        report.append(
            f"|{name}|{rr[0]['n']}|{st.mean(v['PD'] for v in rr):.6f}|{st.mean(v['delta_baseline'] for v in rr):+.6f}|"
        )
    report += [
        "",
        "## Replay and archive",
        "",
        "All eight trained checkpoints and saved predictions replayed exactly in separate processes. Every archive file was verified in Viper. Full parameter/feature gradients, magnitudes, per-channel AG sensitivities, profiles and initialization receipts are retained.",
        "",
        "| Run | Purpose | Code revision | Viper snapshot |",
        "|---|---|---|---|",
    ]
    run_by_path = {v["path"]: v for v in d["runs"]}
    for i, run in enumerate(d["runs"]):
        rid = Path(run["path"]).name.split("-")[0]
        report.append(
            f"|[{rid}](https://github.com/pvd232/rico-rebuild/actions/runs/{rid})|{'One-seed screen' if i == 0 else 'Canonical seed confirmation'}|{run['source_commit']}|{run['cloud']['snapshot']['revision']}|"
        )
    report += [
        "",
        "Machine-readable summary: [analysis.json](analysis.json). Design: [PROTOCOL.md](PROTOCOL.md). Evaluated manifest: [evaluated_mil_joint_hetero_2026-09-30.json](../../../configs/evaluated_mil_joint_hetero_2026-09-30.json).",
        "",
    ]
    (folder / "RESULTS.md").write_text("\n".join(report))
    candidates = {}
    for arm in ("interaction", "hetero", "hetero_ag"):
        members = []
        for row in rows:
            if row["arm"] != arm or row.get("failed"):
                continue
            run = run_by_path[row["run"]]
            rid = Path(row["run"]).name.split("-")[0]
            prefix = f"experiments/direct_mil_press_graph/{rid}/"
            members.append(
                dict(
                    student_seed=row["seed"],
                    teacher_seed=123460,
                    checkpoint_sha256=row["checkpoint_sha256"],
                    snapshot=run["cloud"]["snapshot"],
                    checkpoint_path=prefix + f"{arm}/s{row['seed']}/model.pt",
                    input_references_path=prefix + "input_references.json",
                    relation_assets_path=prefix + "assets/relations.pt",
                    training_stream_sha256=row["training_stream_sha256"],
                    tune_PD=row["tune_PD"],
                    hold_PD=row["hold_PD"],
                )
            )
        candidates[arm] = dict(aggregate=a[arm], models=members)
    manifest = dict(
        schema="rico.evaluated_joint_heterogeneous_mil.v1",
        base_revision="a0ef30197b45a083c8fcf04c95be16ad10779bf9",
        code_revision=d["runs"][0]["source_commit"],
        status="evaluated; not a production-pointer change",
        architecture="response64/GenePT64, two joint relation-aware 64D layers, identity176, learned C304 scorer",
        split=dict(fit=1703, tune=82, hold=272, genes=5000),
        population="historical treated/current 5-MAD controls",
        inference_policy=dict(
            response_gain=2.0, shift_ridge=100.0, temperature_multiplier=0.975
        ),
        training_readout=dict(
            response_gain=1.0, shift_ridge=10000.0, temperature_multiplier=1.0
        ),
        validation_preferred="interaction",
        HOLD_leader="hetero",
        HOLD_is_development=True,
        no_ensemble=True,
        all_eight_checkpoints_replayed_exactly=True,
        candidates=candidates,
    )
    (args.repo / "configs/evaluated_mil_joint_hetero_2026-09-30.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "report": str(folder / "RESULTS.md"),
                "HOLD_mean": a["hetero"]["hold_PD"],
                "validation_preferred": "interaction",
            }
        )
    )


if __name__ == "__main__":
    main()
