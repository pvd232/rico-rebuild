"""Two paired fresh-start arms: KL3 and KL10, after the initial fresh panel."""
from __future__ import annotations

import argparse
import platform
import shutil
from pathlib import Path

import torch

from rico.experiments import direct_mil_metric_fresh as fresh

PREVIOUS = fresh.base.EXP / "metric_fresh/36361914830-1"
ARMS = {
    "fresh_dense_kl3": dict(architecture="dense", initialization="fresh", kl=3., epochs=24),
    "fresh_dense_kl10": dict(architecture="dense", initialization="fresh", kl=10., epochs=24),
}


def check_control(out):
    for name in ("results.json", "protocol.json", "model_manifest.json", "runner_verification.json"):
        if fresh.panel.read_json(PREVIOUS / name) != fresh.panel.read_json(Path("reports/metric_fresh_20260927") / name):
            raise RuntimeError("Fresh control receipt mismatch: " + name)
    if fresh.base.sha(Path(fresh.__file__)) != fresh.base.sha(PREVIOUS / "code/src/rico/experiments/direct_mil_metric_fresh.py"):
        raise RuntimeError("Fresh architecture or training implementation changed")
    if not out.exists():
        return
    for name in ("graph/graph_tensors.pt", "readout_parameters.npz", "parent_student.pt"):
        if fresh.base.sha(out / name) != fresh.base.sha(PREVIOUS / name):
            raise RuntimeError("Fresh control input mismatch: " + name)
    left = torch.load(out / "fresh_initial_state.pt", map_location="cpu", weights_only=True)
    right = torch.load(PREVIOUS / "fresh_initial_state.pt", map_location="cpu", weights_only=True)
    if left.keys() != right.keys() or any(not torch.equal(left[name], right[name]) for name in left):
        raise RuntimeError("Fresh stronger KL initial weights are not matched")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if platform.node() != "mantra-rico-l4" or not torch.cuda.is_available():
        raise RuntimeError("Authorized L4 required")
    fresh.ARMS = ARMS
    fresh.EXPECTED_CHECKPOINTS = 11
    torch.set_num_threads(1)
    fresh.metric.reference.set_seed(fresh.SEED)
    check_control(args.out)
    if args.phase == "run":
        fresh.run(args.out)
        check_control(args.out)
        for name in ("results.json", "protocol.json", "model_manifest.json", "runner_verification.json", "cloud_results.ref.json"):
            shutil.copyfile(PREVIOUS / name, args.out / ("fresh_control_" + name))
        contract = fresh.panel.read_json(args.out / "comparison_contract.json")
        contract.update(fresh_control_run="36361914830", fresh_control_source="81583c9dbc07f9428fac8b6970843af279cbf126",
                        fresh_initial_state_exactly_equal=True, fresh_training_source_unchanged=True,
                        changed="Only fixed fresh KL strength:3 and10 instead of1",
                        unchanged="Random inference initialization, full matrix, minibatches, LR schedule, epochs, all teacher/upstream/readout inputs")
        fresh.base.write_json(args.out / "comparison_contract.json", contract)
    else:
        fresh.verify(args.out)
        result = fresh.panel.read_json(args.out / "runner_verification.json")
        result["fresh_control_verified"] = True
        fresh.base.write_json(args.out / "runner_verification.json", result)


if __name__ == "__main__":
    main()
