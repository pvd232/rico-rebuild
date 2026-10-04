"""One descriptive joint FIT-mean context lesion per selected new repair/AG model."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_context_repair_panel as runner
from rico.experiments.archive import direct_mil_context_diagnostics_core as core

base, panel, frozen = runner.base, runner.panel, runner.frozen
PINS = {runner: "ab56378205468792e40029bd6349c34edb0b61014679602b9ab3bdfef7468a97",
        core: "7b9b2c5537609430c9f13b54dc085b44b65a90c933a770e62db39ee688909183"}


def plain(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy().tolist()
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    return value


def write(path, value):
    path.write_text(json.dumps(plain(value), indent=2, sort_keys=True, allow_nan=False) + "\n")


def setup(args):
    hashes = {}
    for module, digest in PINS.items():
        runner.check_file(Path(module.__file__), digest, hashes)
    manifest = runner.checked_run(args.run, args.manifest_sha, hashes)
    receipt = args.run / "runner_verification.json"
    verification = panel.read_json(receipt)
    runner.require(verification["verified"] is True and verification["exact_replay"] is True
                   and verification["github_sha"] == manifest["github_sha"], "Unverified source run")
    hashes[str(receipt)] = base.sha(receipt)
    policy = panel.read_json(args.run / "predeclared_policy.json")
    prepare = argparse.Namespace(phase=policy["phase"], out=args.run, decision=None, mechanism=None,
        mechanism_sha=None, repair_manifest_sha=None, original=frozen.control.ORIGINAL, cache=panel.CACHE,
        stack=panel.SOURCE / "stack", freeze=Path("configs/frozen_direct_mil_1500_clean_2026-09-25.json"),
        assets=frozen.control.ORIGINAL / "assets/assets.npz", asset_metadata=frozen.control.ORIGINAL / "assets/metadata.json",
        deg=base.EXP / "sparse_hetero_inputs/deg_assets.npz", deg_metadata=base.EXP / "sparse_hetero_inputs/metadata.json")
    runner.require(prepare.phase in ("repairs", "ag"), "Unknown source phase")
    name = "direct_mil_context_repair_decision_2026-09-25.json" if prepare.phase == "repairs" else "repair_selection.ref.json"
    paths = [Path(p) for p in manifest["files_sha256"] if Path(p).name == name]
    runner.require(len(paths) == 1, "Ambiguous or missing source decision")
    if prepare.phase == "repairs":
        prepare.decision = paths[0]
    else:
        prepare.mechanism, prepare.mechanism_sha = paths[0], manifest["files_sha256"][str(paths[0])]
        prepare.repair_manifest_sha = panel.read_json(paths[0])["manifest_sha256"]
    raw, datasets, specs, _, _ = runner.prepare(prepare, verification=True)
    for path, digest in raw["hashes"].items():
        runner.require(manifest["files_sha256"].get(path) == digest, "Source input contract changed: " + path)
    summary = panel.read_json(args.run / "summary.json")
    selection = panel.read_json(args.run / "repair_selection.json")
    runner.require(summary["selection"] == selection and selection["specs"] == specs == policy["arms"], "Frozen arm selection changed")
    runner.require(policy["seeds"] == list(runner.SEEDS), "Paired seed contract changed")
    with np.load(raw["scoring"], allow_pickle=False) as z, np.load(prepare.stack / "response_target_bundle.npz", allow_pickle=False) as bundle:
        np.testing.assert_array_equal(z["response_gene_ids"].astype(str), bundle["response_gene_ids"].astype(str))
        np.testing.assert_array_equal(z["perts_hold"].astype(str), raw["perts"]["hold"])
        truth = {"tune": raw["truth_tune"], "hold": np.asarray(z["global_delta_hold"], np.float32)}
    hashes[str(Path(__file__))] = base.sha(Path(__file__))
    return raw, datasets, specs, selection, summary, truth, hashes


def artifact_arrays(values, data):
    """Historical NumPy decode at the artifact boundary permits exact replay."""
    outputs = {}
    for split in runner.SPLITS:
        rows = data["indices"][split]
        item = {k: v[rows].detach().cpu().numpy() for k, v in values.items() if not k.startswith("_")}
        item["perts"] = data["perts"][split]
        if split != "fit":
            item["gene_delta"] = np.asarray(item["coefficients"] @ data["decoder"].T + data["shifts"][split], np.float32)
        runner.require(all(np.isfinite(v).all() for k, v in item.items() if k != "perts"), "Nonfinite diagnostic prediction")
        outputs[split] = item
    return outputs


@torch.no_grad()
def diagnose(model, spec, data, folder, truth):
    model.eval()
    result = frozen.forward(model, spec["base_arm"], data, torch.arange(data["n_nodes"], device=data["device"]))
    node, context = result["node_embeddings"], result["context"]
    baseline = core.readout(model, node, context, data)
    arrays = artifact_arrays(baseline, data)
    replay = runner.compare_saved(arrays, folder)
    fit_mean = context[data["indices"]["fit"]].mean(0, keepdim=True).expand_as(context)
    lesion = core.readout(model, node, fit_mean, data)  # Rebuilds both query and FIT donor identities.
    lesioned = artifact_arrays(lesion, data)
    scores = core.score_matrix(model.context_selector, node, data["genept"])
    weight = model.delta_projection.weight.detach().cpu().contiguous().numpy()
    report = {"baseline_exact_replay": replay, "context": {}, "node_layer4": {}, "scores": {},
              "pre_Gumbel": core.score_decomposition(scores),
              "actual_signed_target_projection": core.geometry(model.project_delta(data["signed_deg"])),
              "alignment_weight_sha256": hashlib.sha256(weight.tobytes()).hexdigest(),
              "alignment_equals_paired_initial_map": True if spec["freeze_delta_projection"] else None}
    saved = {}
    for split in runner.SPLITS:
        rows = data["indices"][split]
        report["context"][split] = core.geometry(context[rows])
        report["node_layer4"][split] = core.geometry(node[rows])
        if split == "fit":
            continue
        before, after = (panel.pearson_rows(x[split]["gene_delta"], truth[split]) for x in (arrays, lesioned))
        relative = (lesion["coefficients"][rows] - baseline["coefficients"][rows]).norm(dim=1) / baseline["coefficients"][rows].norm(dim=1).clamp_min(1e-30)
        saved.update({split + "_perts": data["perts"][split], split + "_baseline_PearsonDelta": before,
                      split + "_lesion_PearsonDelta": after, split + "_paired_delta": after - before,
                      split + "_coefficient_relative_change": relative.cpu().numpy()})
        report["scores"][split] = {"baseline_mean": float(before.mean()), "lesion_mean": float(after.mean()),
            "paired_delta_mean": float((after - before).mean()),
            "coefficients": core.difference(lesion["coefficients"][rows], baseline["coefficients"][rows])}
    return plain(report), saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--manifest-sha", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    runner.require(args.out.resolve() != args.run.resolve(), "Diagnostic output must be separate")
    if args.verify:
        stored = panel.read_json(args.out / "manifest.json")
        runner.require(stored["source_manifest_sha256"] == args.manifest_sha, "Verification source changed")
        for path, digest in {**stored["files_sha256"], **stored["outputs_sha256"]}.items():
            runner.require(base.sha(Path(path)) == digest, "Diagnostic input/output changed: " + path)
    else:
        runner.require(not args.out.exists() or not any(args.out.iterdir()), "Fresh diagnostic directory required")
        args.out.mkdir(parents=True, exist_ok=True)
    raw, datasets, specs, selection, summary, truth, hashes = setup(args)
    reports = {}
    for arm, spec in specs.items():
        epoch = selection["epochs"][arm]
        for seed in runner.SEEDS:
            row = summary["all_checkpoints"][arm][str(seed)][str(epoch)]
            checkpoint = args.run / "runs" / arm / str(seed) / str(epoch) / "model.pt"
            runner.require(row["checkpoint"] == str(checkpoint) and row["repair_config"] == spec
                           and row["seed"] == seed and row["epoch"] == epoch, "Selected checkpoint identity changed")
            runner.require(hashes.get(str(checkpoint)) == row["checkpoint_sha256"], "Selected checkpoint lacks manifest identity")
            model = runner.initialize(seed, spec, raw)
            runner.load_weights(model, spec, checkpoint, raw["device"], expect_repair=True)
            key = arm + "_" + str(seed)
            report, values = diagnose(model, spec, datasets[spec["node_initializer"]], checkpoint.parent, truth)
            report.update(arm=arm, seed=seed, epoch=epoch, repair_config=spec)
            if args.verify:
                with np.load(args.out / (key + ".npz"), allow_pickle=False) as saved:
                    runner.require(set(saved.files) == set(values), "Diagnostic field coverage changed")
                    for name, value in values.items():
                        np.testing.assert_array_equal(saved[name], value, err_msg=key + "/" + name)
                runner.require(panel.read_json(args.out / (key + ".json")) == report, "Diagnostic geometry/score replay changed")
            else:
                np.savez_compressed(args.out / (key + ".npz"), **values)
                write(args.out / (key + ".json"), report)
            reports[key] = report
            print("CONTEXT_FOLLOWUP", key, json.dumps(report["scores"]), flush=True)
            del model
    if args.verify:
        write(args.out / "runner_verification.json", {"verified": True, "models": len(reports), "exact_replay": True,
              "manifest_sha256": base.sha(args.out / "manifest.json"), "github_sha": os.environ.get("GITHUB_SHA")})
    else:
        write(args.out / "summary.json", {"models": reports, "source_run": str(args.run), "source_manifest_sha256": args.manifest_sha,
              "selection": "none; descriptive only, selected new arms only", "new_fits": 0,
              "lesion": "Replace every query and FIT donor context by the FIT mean, jointly", "MC_draws": 0, "gradients": False})
        outputs = {str(f): base.sha(f) for f in args.out.iterdir() if f.is_file()}
        write(args.out / "manifest.json", {"files_sha256": hashes, "outputs_sha256": outputs,
              "source_manifest_sha256": args.manifest_sha, "github_sha": os.environ.get("GITHUB_SHA")})


if __name__ == "__main__":
    main()
