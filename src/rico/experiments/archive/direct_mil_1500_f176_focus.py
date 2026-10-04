"""Focused Direct-MIL recovery around the 176-D student axis.

Reuses the already-built and hash-pinned 1500-step clean stack from the broad
recovery run.  No upstream refit/search is repeated.  FIT trains; TUNE selects
student checkpoint, inference scorer and Step03; HOLD opens only after the
complete TUNE ranking is persisted.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from rico.eval.metrics import pearson_delta
from rico.experiments.archive import direct_mil_1500_clean_recovery as base

EXP = Path("/home/machina/rico-controlstate-stopping-experiment")
SOURCE = EXP / "direct_mil_1500_clean_recovery"
OUT = EXP / "direct_mil_1500_f176_focus"

EXPECTED = {
    "family64": "121e48b76ca786b906c94988ad9df47a2ea0655519f96b168eb736d1dbf91c30",
    "ctrl19": "08207159fa838d793d05702b3578446fa018c4f950bb45f2bca1bd45edbd887f",
    "response": "ca774eef180eeb5f906d454adfa09a3a3b37a19b4b569dc95c8bfcdb64845a7c",
}
MAX_EPOCHS = 36
EVAL_EVERY = 2
PATIENCE_EVALS = 6

INFER_TEMPS = (0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.28, 0.32)
INFER_FAMILY = (0.0, 2.0, 4.0, 6.0, 8.0)
INFER_SUPPORT = (0, 1024, 1280)


@dataclass(frozen=True)
class Arm:
    name: str
    train_family_weight: float
    train_temperature: float


ARMS = tuple(
    Arm(f"f176_raw_fw{int(fw)}_t{str(temp).replace('.', '')}", fw, temp)
    for fw in (0.0, 2.0, 4.0)
    for temp in (0.04, 0.05, 0.06, 0.08, 0.10)
)


def _verify_source() -> None:
    paths = {
        "family64": SOURCE / "stack/family64.npz",
        "ctrl19": SOURCE / "stack/ctrl19_holdout.npz",
        "response": SOURCE / "stack/response_target_bundle.npz",
    }
    for name, p in paths.items():
        if not p.is_file():
            raise FileNotFoundError(p)
        got = base.sha(p)
        if got != EXPECTED[name]:
            raise RuntimeError(f"{name} source drift: {got} != {EXPECTED[name]}")
    if not (SOURCE / "sources/ppi_union.npz").is_file():
        raise FileNotFoundError(SOURCE / "sources/ppi_union.npz")
    if not (SOURCE / "teacher1500").is_dir():
        raise FileNotFoundError(SOURCE / "teacher1500")


def _grid(
    model: base.DirectMILStudent,
    features: dict[str, np.ndarray],
    family: dict[str, np.ndarray],
    keys: torch.Tensor,
    memory: torch.Tensor,
    data: Any,
    *,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    q = torch.as_tensor(features["tune"], device=device)
    qfam = torch.as_tensor(family["tune"], device=device)
    kfam = torch.as_tensor(family["fit"], device=device)
    with torch.no_grad():
        ident = model(q)
    rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for temp in INFER_TEMPS:
        for fw in INFER_FAMILY:
            logits = base.logits(
                ident, keys, qfam, kfam, temperature=temp, family_weight=fw
            )
            for support in INFER_SUPPORT:
                with torch.no_grad():
                    pred = base.readout(logits, memory, support)
                cp = pred.cpu().numpy().astype(np.float32)
                gene = (cp @ data.decoder.T + data.shift_tune_pred).astype(np.float32)
                row = {
                    "temperature": float(temp),
                    "family_weight": float(fw),
                    "support": int(support),
                    "tune_coeff_rowcorr": base.rowcorr_np(cp, data.coeff["tune"]),
                    "tune_PearsonDelta": float(pearson_delta(gene, data.truth_tune)),
                }
                rows.append(row)
                if best is None or row["tune_PearsonDelta"] > best["tune_PearsonDelta"]:
                    best = dict(row)
    assert best is not None
    return best, rows


def _train(
    arm: Arm,
    features: dict[str, np.ndarray],
    family: dict[str, np.ndarray],
    teacher_keys_np: np.ndarray,
    data: Any,
    *,
    device: torch.device,
) -> dict[str, Any]:
    base.seed_all(base.SEED + 23)
    model = base.DirectMILStudent(features["fit"].shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD, fused=True)
    x = torch.as_tensor(features["fit"], device=device)
    fam = torch.as_tensor(family["fit"], device=device)
    keys = torch.as_tensor(teacher_keys_np, device=device)
    coeff = torch.as_tensor(data.coeff["fit"], device=device)
    memory_np = np.asarray(data.coeff["fit"], np.float32)
    memory = torch.as_tensor(memory_np, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(base.SEED + 29)
    n = x.shape[0]
    best: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    evals_without_improve = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(n, generator=gen, device=device)
        running = 0.0
        for st in range(0, n, base.BATCH):
            idx = order[st : st + base.BATCH]
            ident = model(x[idx])
            logits = base.logits(
                ident,
                keys,
                fam[idx],
                fam,
                temperature=arm.train_temperature,
                family_weight=arm.train_family_weight,
                self_idx=idx,
            )
            pred = base.readout(logits, memory)
            loss_mse = F.mse_loss(pred, coeff[idx])
            loss_corr = 1.0 - base.rowcorr_t(pred, coeff[idx]).mean()
            loss_id = 1.0 - F.cosine_similarity(ident, keys[idx], dim=1).mean()
            loss = loss_mse + 0.20 * loss_corr + loss_id
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite {arm.name}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), base.GRAD_CLIP)
            opt.step()
            running += float(loss.detach().cpu())

        if epoch != 1 and epoch % EVAL_EVERY:
            continue
        tune, grid = _grid(model, features, family, keys, memory, data, device=device)
        row = {
            "epoch": int(epoch),
            "loss": running / max(math.ceil(n / base.BATCH), 1),
            **tune,
        }
        history.append(row)
        print("F176_FOCUS_STUDENT", json.dumps({"arm": arm.name, **row}, sort_keys=True), flush=True)
        if best is None or tune["tune_PearsonDelta"] > best["tune_PearsonDelta"] + 1e-7:
            best = {
                **tune,
                "epoch": int(epoch),
                "state": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}),
                "grid": grid,
            }
            evals_without_improve = 0
        else:
            evals_without_improve += 1
        if epoch >= 16 and evals_without_improve >= PATIENCE_EVALS:
            print("F176_FOCUS_EARLY_STOP", json.dumps({"arm": arm.name, "epoch": epoch}, sort_keys=True), flush=True)
            break

    assert best is not None
    return {
        "arm": asdict(arm),
        "best": {k: v for k, v in best.items() if k not in ("state", "grid")},
        "state": best["state"],
        "grid": best["grid"],
        "history": history,
        "memory": memory_np,
    }


def _predict(
    result: dict[str, Any],
    split: str,
    features: dict[str, np.ndarray],
    family: dict[str, np.ndarray],
    teacher_keys_np: np.ndarray,
    *,
    device: torch.device,
) -> np.ndarray:
    model = base.DirectMILStudent(features["fit"].shape[1]).to(device)
    model.load_state_dict(result["state"])
    model.eval()
    keys = torch.as_tensor(teacher_keys_np, device=device)
    memory = torch.as_tensor(result["memory"], device=device)
    with torch.no_grad():
        ident = model(torch.as_tensor(features[split], device=device))
        logits = base.logits(
            ident,
            keys,
            torch.as_tensor(family[split], device=device),
            torch.as_tensor(family["fit"], device=device),
            temperature=float(result["best"]["temperature"]),
            family_weight=float(result["best"]["family_weight"]),
            self_idx=torch.arange(len(features["fit"]), device=device) if split == "fit" else None,
        )
        pred = base.readout(logits, memory, int(result["best"]["support"]))
    return pred.cpu().numpy().astype(np.float32)


def execute() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    _verify_source()

    stack = SOURCE / "stack"
    data = base._load_data(
        stack_root=stack,
        scoring_path=base.BASE_ROOT / "global_control_scoring_truth.npz",
        teacher_root=SOURCE / "teacher1500",
        max_cells=base.MAX_CELLS,
        device=device,
    )
    family = {s: np.asarray(data.identity[s], np.float32) for s in ("fit", "tune", "hold")}
    ppi = base.ppi112_features(stack / "family64.npz", SOURCE / "sources/ppi_union.npz")
    features = {
        s: np.concatenate((family[s], ppi[s]), axis=1).astype(np.float32)
        for s in ("fit", "tune", "hold")
    }
    assert features["fit"].shape[1] == 176

    _, teacher_keys, teacher_meta = base.teacher_bank(data, device)
    print("F176_FOCUS_TEACHER", json.dumps(teacher_meta, sort_keys=True), flush=True)

    with np.load(stack / "ctrl19_holdout.npz", allow_pickle=False) as z:
        decoder = np.asarray(z["cluster_decoder"], np.float32)
        ctrl = {
            "fit": np.asarray(z["ctrl19_fit"], np.float32),
            "tune": np.asarray(z["cluster_probability_tune"], np.float32) @ decoder,
            "hold": np.asarray(z["cluster_probability_hold"], np.float32) @ decoder,
        }

    with np.load(base.BASE_ROOT / "global_control_scoring_truth.npz", allow_pickle=False) as z:
        truth_fit = np.asarray(z["global_delta_fit"], np.float32)
        truth_tune = np.asarray(z["global_delta_tune"], np.float32)

    results = []
    for arm in ARMS:
        trained = _train(arm, features, family, teacher_keys, data, device=device)
        coeff = {
            s: _predict(trained, s, features, family, teacher_keys, device=device)
            for s in ("fit", "tune", "hold")
        }
        base_gene = {
            "fit": np.asarray(coeff["fit"] @ data.decoder.T + data.shift_fit, np.float32),
            "tune": np.asarray(coeff["tune"] @ data.decoder.T + data.shift_tune_pred, np.float32),
            "hold": np.asarray(coeff["hold"] @ data.decoder.T + data.shift_hold_pred, np.float32),
        }
        step02_tune = float(pearson_delta(base_gene["tune"], data.truth_tune))
        step03, corrected = base.step03_select(
            coeff, base_gene, family, ppi, ctrl, truth_fit, truth_tune
        )
        rec = {
            "arm": asdict(arm),
            "student_best": trained["best"],
            "step02_tune_PearsonDelta": step02_tune,
            "step03": step03,
            "base": base_gene,
            "corrected": corrected,
        }
        results.append(rec)
        print(
            "F176_FOCUS_ARM_TUNE",
            json.dumps(
                {
                    "arm": arm.name,
                    "student_best": trained["best"],
                    "step02_tune": step02_tune,
                    "step03": step03,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    ranking = sorted(
        [
            {
                "arm": r["arm"]["name"],
                "step02_tune_PearsonDelta": r["step02_tune_PearsonDelta"],
                "step03": r["step03"],
                "student_best": r["student_best"],
            }
            for r in results
        ],
        key=lambda x: x["step03"]["tune_PearsonDelta"],
        reverse=True,
    )
    for i, row in enumerate(ranking, 1):
        row["rank"] = i
    base.write_json(OUT / "tune_ranking.json", ranking)
    print("F176_FOCUS_TUNE_FREEZE", json.dumps(ranking, sort_keys=True), flush=True)

    # First HOLD truth read.
    with np.load(base.BASE_ROOT / "global_control_scoring_truth.npz", allow_pickle=False) as z:
        truth_hold = np.asarray(z["global_delta_hold"], np.float32)
    by_name = {r["arm"]["name"]: r for r in results}
    hold_rows = []
    for row in ranking:
        r = by_name[row["arm"]]
        h = {
            "rank": row["rank"],
            "arm": row["arm"],
            "step02_hold_PearsonDelta": float(pearson_delta(r["base"]["hold"], truth_hold)),
            "step03_hold_PearsonDelta": float(pearson_delta(r["corrected"]["hold"], truth_hold)),
            "step03_tune_PearsonDelta": float(r["step03"]["tune_PearsonDelta"]),
            "student_best": r["student_best"],
            "step03": r["step03"],
        }
        hold_rows.append(h)
        print("F176_FOCUS_HOLD", json.dumps(h, sort_keys=True), flush=True)

    summary = {
        "schema_version": 1,
        "experiment": "direct_mil_1500_f176_focus",
        "source_run": 36129729981,
        "source_hashes": EXPECTED,
        "selection": "176D/raw-memory focused TUNE sweep; HOLD after ranking freeze",
        "teacher": teacher_meta,
        "tune_ranking": ranking,
        "hold_results": hold_rows,
        "selected": hold_rows[0],
        "historical_target": {"step02": 0.5924883417873266, "step03": 0.6025499488874759},
    }
    base.write_json(OUT / "summary.json", summary)
    print("F176_FOCUS_FINAL", json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    execute()
