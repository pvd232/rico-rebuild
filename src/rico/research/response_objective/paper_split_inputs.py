"""Rebuild RICO's supervised inputs under the released TxPert membership.

This is a split-only replay on RICO's canonical CP10K assay, not a claim of
native CP4000/cell-eval equivalence or recovered AdaPert author membership.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rico.config import ControlStateProjectionConfig, MatchedControlTransportConfig
from rico.domain.control_state import (
    PerturbationSplitOrder,
    build_control_state_projection,
    write_control_state_projection,
)
from rico.domain.ctrl19_holdout import (
    Ctrl19HoldoutConfig,
    build_ctrl19_holdout,
    write_ctrl19_holdout,
)
from rico.domain.hopfield.model import configure_reproducible_torch
from rico.domain.response_targets import _ridge_predict
from rico.domain.transport_residuals import build_matched_control_residuals
from rico.experiments import direct_mil_1500_clean_recovery as base
from rico.research.architecture_sweep.io import read, sha, write

from .crossfit import raw_sources
from .ranking_reversal import correlation
from .strength_confirmation import fitted_features
from .study import array_sha

ATLAS = Path(
    "/home/machina/rico-paper-direct-svd/inputs/atlas/K562_essential_slim_log1p.h5ad"
)
INPUTS = ATLAS.parent.parent
PARENT = base.EXP / "response_objective/36203989308"
MANIFEST = Path("provenance/response_objective/validation82/native_splits.json")
MANIFEST_SHA = "6490a6658cbd407c28bf7a781904a21f5b3ebf5a41b7a44e0621ce4441e7224b"


def released_partition(manifest: dict[str, list[str]]) -> PerturbationSplitOrder:
    """Separate shared controls from unique, explicitly listed treated genes."""
    result = {}
    for source, dest in [("train", "fit"), ("val", "tune"), ("test", "hold")]:
        labels = []
        for condition in manifest[source]:
            if condition == "ctrl":
                if source != "train":
                    raise ValueError("Control entry outside training")
                continue
            pieces = condition.split("+")
            if len(pieces) != 2 or pieces.count("ctrl") != 1:
                raise ValueError("Not a single-gene condition: " + condition)
            labels.append(next(x for x in pieces if x != "ctrl"))
        result[dest] = tuple(labels)
    return PerturbationSplitOrder(**result)


def scoring_union() -> dict[str, Any]:
    """Read an immutable assay target axis; no fitted transformation is computed."""
    path = base.BASE_ROOT / "global_control_scoring_truth.npz"
    if sha(path) != "cab3e8d540bd9f7f17d32047de896fa4ebe00387efae98277b468995f41cad66":
        raise ValueError("Canonical scoring source changed")
    with np.load(path, allow_pickle=False) as z:
        return {
            "ids": np.concatenate(
                [z["perts_" + s] for s in ("fit", "tune", "hold")]
            ).tolist(),
            "truth": np.concatenate(
                [z["global_delta_" + s] for s in ("fit", "tune", "hold")]
            ),
            "counts": np.concatenate(
                [z["counts_" + s] for s in ("fit", "tune", "hold")]
            ),
            "genes": z["response_gene_ids"].astype(str),
            "sha256": sha(path),
        }


def expanded_partition(
    released: PerturbationSplitOrder, universe: list[str]
) -> tuple[PerturbationSplitOrder, list[str]]:
    """Append every omitted target in source order; preserve validation/test exactly."""
    if len(universe) != len(set(universe)) or "ctrl" in universe:
        raise ValueError("Universe must contain unique treated perturbations")
    used = set(released.fit + released.tune + released.hold)
    if not used.issubset(universe):
        raise ValueError("Released membership is not contained in the source universe")
    added = [name for name in universe if name not in used]
    result = PerturbationSplitOrder(
        fit=released.fit + tuple(added), tune=released.tune, hold=released.hold
    )
    if set(result.fit + result.tune + result.hold) != set(universe):
        raise ValueError("Expanded partition does not exhaust the source universe")
    return result, added


def prepare(out: Path, *, add_omitted: bool = False) -> dict[str, Any]:
    """Refit supervised producers on the declared training membership only."""
    if sha(MANIFEST) != MANIFEST_SHA:
        raise ValueError("Released split JSON changed")
    partition = released_partition(read(MANIFEST))
    if tuple(len(getattr(partition, s)) for s in ("fit", "tune", "hold")) != (
        733,
        82,
        272,
    ):
        raise ValueError("Unexpected released split cardinalities")
    original = torch.load(PARENT / "data.pt", map_location="cpu", weights_only=True)
    if sha(PARENT / "data.pt") != read(PARENT / "spec.json")["dataset_sha256"]:
        raise ValueError("Parent source identity changed")
    universe = sum([original["ids_" + s] for s in ("fit", "tune", "hold")], [])
    added: list[str] = []
    if add_omitted:
        partition, added = expanded_partition(partition, universe)
        if len(universe) != 2057 or len(added) != 970 or len(partition.fit) != 1703:
            raise ValueError(
                "Expanded cardinality differs from the registered 1703/82/272"
            )
    axes = {s: list(getattr(partition, s)) for s in ("fit", "tune", "hold")}
    out.mkdir(parents=True, exist_ok=False)
    write(out / "splits.json", partition.model_dump(mode="json"))
    write(
        out / "membership_contract.json",
        {
            "add_omitted": add_omitted,
            "native_manifest_sha256": MANIFEST_SHA,
            "added_train": added,
            "added_order": "original FIT then TUNE then HOLD source order; native TRAIN prefix preserved",
            "validation_test_changed": False,
            "source_universe_size": len(universe),
        },
    )
    raw, widths, sources = raw_sources(
        base.EXP / "direct_mil_1500_clean_recovery", original
    )
    universe = sum([original["ids_" + s] for s in axes], [])
    lookup = {name: i for i, name in enumerate(universe)}
    new_ids = sum(list(axes.values()), [])
    missing = sorted(set(new_ids) - lookup.keys())
    if missing:
        raise ValueError("Released perturbations missing from priors: " + str(missing))
    raw = raw[[lookup[name] for name in new_ids]]
    configure_reproducible_torch(123457, torch.device("cuda"), fast_cuda=False)
    state = build_control_state_projection(
        ATLAS,
        INPUTS / "programs/control_program_bank.npz",
        INPUTS / "programs/control_program_bank.json",
        out / "splits.json",
        ControlStateProjectionConfig(max_iterations=1500),
        device="cuda",
    )
    write_control_state_projection(
        out / "control_state.npz", out / "control_state.json", state
    )
    del state
    print("PAPER_STATE_READY", flush=True)
    matched = build_matched_control_residuals(
        ATLAS,
        out / "control_state.npz",
        out / "control_state.json",
        INPUTS / "panels/response_program_gene_panel.json",
        out / "splits.json",
        MatchedControlTransportConfig(),
        device="cuda",
    )
    np.testing.assert_array_equal(
        matched.perturbation_labels, axes["fit"] + axes["tune"]
    )
    write(out / "transport.json", matched.metadata.model_dump(mode="json"))
    nf, nv, nh = (len(axes[s]) for s in axes)
    response = np.concatenate([matched.residuals, np.zeros((nh, 5000), np.float32)])
    np.savez_compressed(
        out / "matched_targets.npz",
        values=matched.residuals,
        control_means=matched.matched_control_means,
        treated_means=matched.treated_means,
        ids=matched.perturbation_labels,
        genes=matched.response_gene_ids,
    )
    truth = scoring_union()
    np.testing.assert_array_equal(truth["genes"], matched.response_gene_ids)
    del matched
    gc.collect()
    torch.cuda.empty_cache()
    rows = {
        "fit": np.arange(nf),
        "tune": np.arange(nf, nf + nv),
        "hold": np.arange(nf + nv, nf + nv + nh),
    }
    features = fitted_features(raw, response, rows, widths)
    np.savez_compressed(out / "feature_transforms.npz", allow_pickle=False, **features)
    family = {s: features["family_" + s] for s in axes}
    np.savez_compressed(
        out / "family64.npz",
        family64_fit=family["fit"],
        family64_tune=family["tune"],
        family64_hold_proxy=family["hold"],
        perts_fit=axes["fit"],
        perts_tune=axes["tune"],
        perts_hold=axes["hold"],
    )
    ctrl = build_ctrl19_holdout(
        control_state=out / "control_state.npz",
        perturbation_splits=out / "splits.json",
        family64=out / "family64.npz",
        config=Ctrl19HoldoutConfig(refit_scope="fit_only", device="cuda", clusters=64),
    )
    write_ctrl19_holdout(out / "ctrl19.npz", out / "ctrl19.json", ctrl)
    control = {"fit": ctrl.arrays["ctrl19_fit"]}
    for s in ("tune", "hold"):
        control[s] = (
            ctrl.arrays["cluster_probability_" + s] @ ctrl.arrays["cluster_decoder"]
        ).astype(np.float32)
    truth_lookup = {name: i for i, name in enumerate(truth["ids"])}
    targets = {s: truth["truth"][[truth_lookup[x] for x in axes[s]]] for s in axes}
    shift_fit = targets["fit"] - response[rows["fit"]]
    shift_tune = targets["tune"] - response[rows["tune"]]
    candidates = []
    for penalty in (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0):
        estimated = _ridge_predict(control["fit"], shift_fit, control["tune"], penalty)
        candidates.append(
            {
                "penalty": penalty,
                "tune_corr": float(correlation(estimated, shift_tune).mean()),
            }
        )
    penalty = max(candidates, key=lambda x: x["tune_corr"])["penalty"]
    shifts = {
        s: _ridge_predict(control["fit"], shift_fit, control[s], penalty) for s in axes
    }
    write(
        out / "shift_contract.json",
        {
            "candidates": candidates,
            "penalty": penalty,
            "fit_control": "observed train mean",
            "validation_test_control": "predicted cluster mixture",
            "fit_shift_targets": "observed train global-minus-matched",
            "refit_on_validation": False,
        },
    )
    data: dict[str, Any] = {
        "values": torch.from_numpy(response[rows["fit"]]),
        "decoder": torch.from_numpy(features["decoder"]),
        "keys": {"observed_effect_svd64": torch.from_numpy(features["key"])},
        "gene_ids": truth["genes"].tolist(),
        "policies": original["policies"],
    }
    for s in axes:
        data["ids_" + s] = axes[s]
        data["family_" + s] = torch.from_numpy(family[s])
        data["shift_" + s] = torch.from_numpy(shifts[s])
        if s != "hold":
            data["coefficient_" + s] = torch.from_numpy(features["coefficient_" + s])
            data["matched_" + s] = torch.from_numpy(response[rows[s]])
            data["truth_" + s] = torch.from_numpy(targets[s])
    torch.save(data, out / "data.pt")
    np.savez_compressed(
        out / "test_truth.npz",
        truth=targets["hold"],
        ids=axes["hold"],
        genes=truth["genes"],
    )
    sources.update(
        {
            str(path): sha(path)
            for path in (
                ATLAS,
                MANIFEST,
                INPUTS / "programs/control_program_bank.npz",
                INPUTS / "programs/control_program_bank.json",
                INPUTS / "panels/response_program_gene_panel.json",
            )
        }
    )
    contract = {
        "schema": "rico.paper-split-only.v1",
        "dataset_sha256": sha(out / "data.pt"),
        "test_truth_sha256": sha(out / "test_truth.npz"),
        "sources": sources,
        "canonical_truth_sha256": truth["sha256"],
        "counts": {s: len(v) for s, v in axes.items()},
        "train_ids_sha256": array_sha(np.asarray(axes["fit"])),
        "response_supervised_fits": "expanded TRAIN only"
        if add_omitted
        else "released TRAIN only",
        "added_training_perturbations": len(added),
        "validation_ids_sha256": array_sha(np.asarray(axes["tune"])),
        "test_ids_sha256": array_sha(np.asarray(axes["hold"])),
        "response_coordinates": "linear centered-decoder ridge of perturbation mean; not cellwise rounding",
        "validation_access": "checkpoint selection and diagnostic targets only",
        "test_access": "identity and external priors before frozen predictions; response only for scoring",
        "assay": "RICO canonical log1p CP10K, step-1500 control state, OT targets, global-control PD",
        "native_assay_equivalence": False,
        "adapert_author_membership_verified": False,
    }
    write(out / "spec.json", contract)
    print("PAPER_DATA_READY", json.dumps(contract["counts"]), flush=True)
    return contract
