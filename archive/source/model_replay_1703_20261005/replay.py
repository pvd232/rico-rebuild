"""Replay completed original-source checkpoints against their retained predictions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from viper.repository import read_source

from archive.source.model_replay_1703_20261005.measurement import (
    FileInput,
    Request,
    measure,
)
from rico.domain.mil.serialization import file_sha256
from tools.check_model_parity import compare_arrays

ROOT = Path.cwd().resolve()
HOP_DATA = (
    ROOT
    / "experiments/model_hopfield_1703_source_rebuild/runs/canonical/01M46T08AKJ774F7EC5EX660JC"
)
MIL_DATA = (
    ROOT
    / "experiments/model_mil_1703_source_rebuild/runs/canonical/01M46TDNSYX05KZTXE98E1FBM7"
)
RUNS = {
    123457: "01M46TDWWND5HKB08NTKQPRD4D",
    123458: "01M46TDWT3GCF4E8BCN2AZ953B",
    123459: "01M46TDWT5GHCQ23XD1QNRQAGT",
    123464: "01M46TPS957B7SS4A81H7B1Y40",
}


def unique(base: Path, filename: str) -> Path:
    """Require a single exact output in the selected producing run."""
    matches = list((base / "artifacts").rglob(filename))
    if len(matches) != 1:
        raise ValueError((base, filename, matches))
    return matches[0]


def main() -> None:
    """Bind original inputs, replay each selected model once and compare TUNE."""
    runtime = ROOT / ".viper/runtime/parity-1703"
    runtime.mkdir(parents=True, exist_ok=True)
    source = read_source(ROOT)
    hashes = {
        str(path.relative_to(ROOT)): file_sha256(path)
        for path in sorted((ROOT / "src/rico").rglob("*.py"))
    }
    for seed, run_id in RUNS.items():
        family = "mil" if seed == 123464 else "hopfield"
        experiment = f"{family}_original_sources_1703_20261005_s{seed}"
        variant = experiment if family == "mil" else "expanded"
        candidate = ROOT / "experiments" / experiment / "runs" / variant / run_id
        destination = (
            ROOT
            / "experiments"
            / "model_replay_1703_20261005"
            / "runs"
            / family
            / str(seed)
        )
        inputs = {
            "model": unique(candidate, "model.pt"),
            "hold_membership": unique(HOP_DATA, "hold_split.npz"),
            "hold_truth": unique(HOP_DATA, "hold.npz"),
        }
        truth = runtime / f"{family}-{seed}-tune-truth.npz"
        membership = runtime / f"{family}-{seed}-tune-membership.npz"
        if family == "hopfield":
            inputs |= {
                "fit_data": unique(candidate, "fit.pt"),
                "keys": unique(candidate, "keys.pt"),
                "queries": unique(candidate, "queries.pt"),
            }
            validation = torch.load(
                unique(HOP_DATA, "validation.pt"), map_location="cpu", weights_only=True
            )
            queries = torch.load(
                inputs["queries"], map_location="cpu", weights_only=True
            )
            if validation["ids"] != queries["ids_tune"]:
                raise ValueError("TUNE identities differ")
            np.savez_compressed(
                truth,
                historical=validation["truth"].numpy(),
                perts=np.asarray(validation["ids"]),
                genes=np.asarray(queries["gene_ids"]),
            )
            perts = np.asarray(validation["ids"])
        else:
            inputs |= {
                "response_data": unique(MIL_DATA, "response_data.pt"),
                "manifest": unique(MIL_DATA, "manifest.json"),
            }
            truth = unique(MIL_DATA, "tune_truth.npz")
            with np.load(truth, allow_pickle=False) as saved_truth:
                perts = saved_truth["perts"].copy()
        np.savez_compressed(membership, rows=np.arange(len(perts)), perts=perts)
        inputs |= {"tune_truth": truth, "tune_membership": membership}
        request = Request(
            family=family,
            mode="replay",
            source_commit=source.commit,
            source_root=ROOT,
            source_files=hashes,
            run_id=f"{family}-1703-replay-{seed}",
            run_root=destination,
            inputs={
                name: FileInput(path=path, sha256=file_sha256(path))
                for name, path in inputs.items()
            },
            configuration={"seed": seed},
            metrics={},
        )
        request_path = runtime / f"{family}-{seed}-request.json"
        request_path.write_text(request.model_dump_json(indent=2) + "\n")
        measure(request_path)
        comparison = compare_arrays(
            unique(candidate, "tune_predictions.npz"),
            destination / "artifacts/evaluate_tune/predictions/predictions.npz",
        )
        report = {
            "family": family,
            "seed": seed,
            "run_id": run_id,
            "checkpoint_sha256": file_sha256(inputs["model"]),
            "training_vs_tune_replay": comparison,
        }
        (destination / "comparison.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
