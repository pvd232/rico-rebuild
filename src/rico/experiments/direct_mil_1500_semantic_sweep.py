"""Broad, fast 176-D Direct-MIL semantic recovery sweep.

The upstream stack is immutable and reused from run 36129729981:
- exact 1500-step control state;
- cleaned four-source Family64;
- rebuilt ctrl19 / response bundle;
- corrected PPI-union PCA112 interaction tail;
- historical self-attention privileged teacher.

This sweep changes only unresolved student-training semantics. FIT trains, TUNE
selects checkpoint / scorer / Step03, and HOLD is opened only after the full
TUNE ranking is frozen.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from rico.eval.metrics import pearson_delta
from rico.experiments import direct_mil_1500_clean_recovery as base

EXP = Path("/home/machina/rico-controlstate-stopping-experiment")
SOURCE = EXP / "direct_mil_1500_clean_recovery"
OUT = EXP / "direct_mil_1500_semantic_sweep"

EXPECTED = {
    "family64": "121e48b76ca786b906c94988ad9df47a2ea0655519f96b168eb736d1dbf91c30",
    "ctrl19": "08207159fa838d793d05702b3578446fa018c4f950bb45f2bca1bd45edbd887f",
    "response": "ca774eef180eeb5f906d454adfa09a3a3b37a19b4b569dc95c8bfcdb64845a7c",
}

MAX_EPOCHS = 24
EVAL_EVERY = 4
PATIENCE_EVALS = 3

INFER_TEMPS = (0.10, 0.14, 0.16, 0.18, 0.22, 0.28)
INFER_FAMILY = (0.0, 2.0, 4.0, 8.0, 12.0)
INFER_SUPPORT = (0, 1024, 1280)


@dataclass(frozen=True)
class Arm:
    name: str
    train_family_weight: float
    train_temperature: float
    memory: Literal["raw", "historical"]
    identity_loss: Literal["mse", "cosine"]
    corr_weight: float
    identity_weight: float = 1.0
    prototypes: int = 1
    aligned_inference: bool = False
    joint_teacher: bool = False


# Broad but intentionally sparse: isolate the historical semantics and the
# strongest raw-memory axis without a Cartesian explosion.
ARMS: tuple[Arm, ...] = (
    # Exact historical student objective/scorer semantics.
    Arm("hist_exact", 12.0, 0.06, "historical", "mse", 0.0),

    # Strong raw-memory axis with historical MSE identity objective.
    Arm("mse_raw_fw0_t006", 0.0, 0.06, "raw", "mse", 0.0),
    Arm("mse_raw_fw4_t006", 4.0, 0.06, "raw", "mse", 0.0),
    Arm("mse_raw_fw8_t006", 8.0, 0.06, "raw", "mse", 0.0),
    Arm("mse_raw_fw12_t006", 12.0, 0.06, "raw", "mse", 0.0),
    Arm("mse_raw_fw0_t004", 0.0, 0.04, "raw", "mse", 0.0),
    Arm("mse_raw_fw0_t010", 0.0, 0.10, "raw", "mse", 0.0),

    # Isolate memory and recent-objective changes.
    Arm("mse_histmem_fw0_t006", 0.0, 0.06, "historical", "mse", 0.0),
    Arm("mse_raw_corr02", 0.0, 0.06, "raw", "mse", 0.20),
    Arm("cos_raw_corr0", 0.0, 0.06, "raw", "cosine", 0.0),
    Arm("cos_raw_corr02", 0.0, 0.06, "raw", "cosine", 0.20),
    Arm("mse_raw_id025", 0.0, 0.06, "raw", "mse", 0.0, 0.25),
    Arm("mse_raw_id200", 0.0, 0.06, "raw", "mse", 0.0, 2.0),

    # Student prototype/slot count K. K=1 is mse_raw_fw0_t006 above.
    Arm("k2_mse_raw", 0.0, 0.06, "raw", "mse", 0.0, prototypes=2),
    Arm("k4_mse_raw", 0.0, 0.06, "raw", "mse", 0.0, prototypes=4),
    Arm("k8_mse_raw", 0.0, 0.06, "raw", "mse", 0.0, prototypes=8),
    Arm("k11_mse_raw", 0.0, 0.06, "raw", "mse", 0.0, prototypes=11),

    # Fully aligned scorer: train == inference, no family side-channel, full support.
    Arm("aligned_fw0_t006", 0.0, 0.06, "raw", "mse", 0.0, aligned_inference=True),
    Arm("aligned_fw0_t010", 0.0, 0.10, "raw", "mse", 0.0, aligned_inference=True),
    Arm("aligned_fw0_t016", 0.0, 0.16, "raw", "mse", 0.0, aligned_inference=True),

    # One controlled moving-teacher test under the corrected historical MSE objective.
    Arm("joint_teacher_student", 0.0, 0.06, "raw", "mse", 0.0, joint_teacher=True),
)



class MultiPrototypeStudent(torch.nn.Module):
    """Historical student generalized to K routed prototypes."""

    def __init__(self, input_dim: int, prototypes: int) -> None:
        super().__init__()
        self.prototypes = int(prototypes)
        self.body = torch.nn.Sequential(
            torch.nn.Linear(int(input_dim), base.HIDDEN),
            torch.nn.SiLU(),
            torch.nn.LayerNorm(base.HIDDEN),
            torch.nn.Linear(base.HIDDEN, base.HIDDEN),
            torch.nn.SiLU(),
        )
        self.proto = torch.nn.Linear(base.HIDDEN, self.prototypes * base.LATENT)
        self.weight = torch.nn.Linear(base.HIDDEN, self.prototypes)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        hidden = self.body(value)
        proto = self.proto(hidden).reshape(-1, self.prototypes, base.LATENT)
        proto = F.normalize(proto, dim=2)
        route = torch.softmax(self.weight(hidden), dim=1)
        pooled = torch.sum(route[:, :, None] * proto, dim=1)
        return F.normalize(pooled, dim=1)


def verify_source() -> None:
    paths = {
        "family64": SOURCE / "stack/family64.npz",
        "ctrl19": SOURCE / "stack/ctrl19_holdout.npz",
        "response": SOURCE / "stack/response_target_bundle.npz",
    }
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        got = base.sha(path)
        if got != EXPECTED[name]:
            raise RuntimeError(f"{name} source drift: {got} != {EXPECTED[name]}")
    for path in (SOURCE / "sources/ppi_union.npz", SOURCE / "teacher1500"):
        if not path.exists():
            raise FileNotFoundError(path)


def inference_grid(
    model: torch.nn.Module,
    features: dict[str, np.ndarray],
    family: dict[str, np.ndarray],
    keys: torch.Tensor,
    memory: torch.Tensor,
    data: Any,
    *,
    device: torch.device,
    aligned: tuple[float, float] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    q = torch.as_tensor(features["tune"], device=device)
    qfam = torch.as_tensor(family["tune"], device=device)
    kfam = torch.as_tensor(family["fit"], device=device)
    with torch.no_grad():
        ident = model(q)
    rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    temp_grid = (aligned[0],) if aligned is not None else INFER_TEMPS
    family_grid = (aligned[1],) if aligned is not None else INFER_FAMILY
    support_grid = (0,) if aligned is not None else INFER_SUPPORT
    for temp in temp_grid:
        for fw in family_grid:
            logits = base.logits(
                ident, keys, qfam, kfam,
                temperature=float(temp), family_weight=float(fw),
            )
            for support in support_grid:
                with torch.no_grad():
                    pred = base.readout(logits, memory, int(support))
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


def train_arm(
    arm: Arm,
    features: dict[str, np.ndarray],
    family: dict[str, np.ndarray],
    teacher_keys_np: np.ndarray,
    data: Any,
    *,
    device: torch.device,
) -> dict[str, Any]:
    base.seed_all(base.SEED + 23)
    model = MultiPrototypeStudent(features["fit"].shape[1], arm.prototypes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD, fused=True)

    x = torch.as_tensor(features["fit"], device=device)
    fam = torch.as_tensor(family["fit"], device=device)
    keys = torch.as_tensor(teacher_keys_np, device=device)
    coeff = torch.as_tensor(data.coeff["fit"], device=device)
    memory_np = (
        np.asarray(data.coeff["fit"], np.float32)
        if arm.memory == "raw"
        else base.ridge_whiten_teacher_smooth(data.coeff["fit"], teacher_keys_np)
    )
    memory = torch.as_tensor(memory_np, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(base.SEED + 29)

    n = x.shape[0]
    best: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    stale = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(n, generator=gen, device=device)
        running = 0.0
        for st in range(0, n, base.BATCH):
            idx = order[st : st + base.BATCH]
            ident = model(x[idx])
            logit = base.logits(
                ident,
                keys,
                fam[idx],
                fam,
                temperature=float(arm.train_temperature),
                family_weight=float(arm.train_family_weight),
                self_idx=idx,
            )
            pred = base.readout(logit, memory)
            coeff_mse = F.mse_loss(pred, coeff[idx])
            coeff_corr = 1.0 - base.rowcorr_t(pred, coeff[idx]).mean()
            if arm.identity_loss == "mse":
                identity = F.mse_loss(ident, keys[idx])
            else:
                identity = 1.0 - F.cosine_similarity(ident, keys[idx], dim=1).mean()
            loss = coeff_mse + float(arm.corr_weight) * coeff_corr + float(arm.identity_weight) * identity
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss for {arm.name}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), base.GRAD_CLIP)
            opt.step()
            running += float(loss.detach().cpu())

        if epoch != 1 and epoch % EVAL_EVERY:
            continue

        tune, grid = inference_grid(
            model, features, family, keys, memory, data, device=device,
            aligned=(arm.train_temperature, arm.train_family_weight)
            if arm.aligned_inference else None,
        )
        row = {
            "epoch": int(epoch),
            "loss": running / max(math.ceil(n / base.BATCH), 1),
            **tune,
        }
        history.append(row)
        print("SEMANTIC_SWEEP_STUDENT", json.dumps({"arm": arm.name, **row}, sort_keys=True), flush=True)
        if best is None or tune["tune_PearsonDelta"] > best["tune_PearsonDelta"] + 1e-7:
            best = {
                **tune,
                "epoch": int(epoch),
                "state": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}),
                "grid": grid,
            }
            stale = 0
        else:
            stale += 1
        if epoch >= 12 and stale >= PATIENCE_EVALS:
            print("SEMANTIC_SWEEP_EARLY_STOP", json.dumps({"arm": arm.name, "epoch": epoch}, sort_keys=True), flush=True)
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



def train_joint_arm(
    arm: Arm,
    features: dict[str, np.ndarray],
    family: dict[str, np.ndarray],
    pretrained_teacher: torch.nn.Module,
    data: Any,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Jointly fine-tune teacher and student under one coefficient-MSE geometry."""
    base.seed_all(base.SEED + 23)
    teacher = copy.deepcopy(pretrained_teacher).to(device)
    teacher.train()
    student = MultiPrototypeStudent(features["fit"].shape[1], arm.prototypes).to(device)
    opt = torch.optim.AdamW(
        list(student.parameters()) + list(teacher.parameters()),
        lr=base.LR,
        weight_decay=base.WD,
        fused=True,
    )

    x = torch.as_tensor(features["fit"], device=device)
    fam = torch.as_tensor(family["fit"], device=device)
    identity = torch.as_tensor(data.identity["fit"], device=device)
    bags = torch.as_tensor(data.bags_fit, device=device)
    masks = torch.as_tensor(data.masks_fit, device=device)
    coeff = torch.as_tensor(data.coeff["fit"], device=device)
    memory_np = np.asarray(data.coeff["fit"], np.float32)
    memory = torch.as_tensor(memory_np, device=device)
    gen = torch.Generator(device=device); gen.manual_seed(base.SEED + 29)
    n = x.shape[0]
    best = None
    history = []
    stale = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        # Lagged full teacher bank; current batch teacher keys still receive gradients.
        teacher.eval()
        with torch.no_grad():
            chunks = []
            for st in range(0, n, 256):
                en = min(st + 256, n)
                k, _ = teacher(identity[st:en], bags[st:en], masks[st:en])
                chunks.append(k)
            bank = torch.cat(chunks).detach()
        teacher.train(); student.train()
        order = torch.randperm(n, generator=gen, device=device)
        running = 0.0

        for st in range(0, n, base.BATCH):
            idx = order[st:st + base.BATCH]
            student_id = student(x[idx])
            teacher_id, _ = teacher(identity[idx], bags[idx], masks[idx])

            student_logits = base.logits(
                student_id, bank, fam[idx], fam,
                temperature=arm.train_temperature,
                family_weight=arm.train_family_weight,
                self_idx=idx,
            )
            teacher_logits = base.logits(
                teacher_id, bank, fam[idx], fam,
                temperature=arm.train_temperature,
                family_weight=arm.train_family_weight,
                self_idx=idx,
            )
            student_pred = base.readout(student_logits, memory)
            teacher_pred = base.readout(teacher_logits, memory)

            student_mse = F.mse_loss(student_pred, coeff[idx])
            teacher_mse = F.mse_loss(teacher_pred, coeff[idx])
            align_mse = F.mse_loss(student_id, teacher_id)
            loss = student_mse + teacher_mse + align_mse
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite joint loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(student.parameters()) + list(teacher.parameters()), base.GRAD_CLIP
            )
            opt.step()
            running += float(loss.detach().cpu())

        if epoch != 1 and epoch % EVAL_EVERY:
            continue

        teacher.eval()
        with torch.no_grad():
            chunks = []
            for st in range(0, n, 256):
                en = min(st + 256, n)
                k, _ = teacher(identity[st:en], bags[st:en], masks[st:en])
                chunks.append(k)
            current_keys = torch.cat(chunks)
        tune, grid = inference_grid(
            student, features, family, current_keys, memory, data, device=device
        )
        row = {
            "epoch": int(epoch),
            "loss": running / max(math.ceil(n / base.BATCH), 1),
            **tune,
        }
        history.append(row)
        print("SEMANTIC_SWEEP_STUDENT", json.dumps({"arm": arm.name, **row}, sort_keys=True), flush=True)
        if best is None or tune["tune_PearsonDelta"] > best["tune_PearsonDelta"] + 1e-7:
            best = {
                **tune,
                "epoch": int(epoch),
                "state": copy.deepcopy({k: v.detach().cpu() for k, v in student.state_dict().items()}),
                "teacher_state": copy.deepcopy({k: v.detach().cpu() for k, v in teacher.state_dict().items()}),
                "teacher_keys": current_keys.detach().cpu().numpy().astype(np.float32),
                "grid": grid,
            }
            stale = 0
        else:
            stale += 1
        if epoch >= 12 and stale >= PATIENCE_EVALS:
            print("SEMANTIC_SWEEP_EARLY_STOP", json.dumps({"arm": arm.name, "epoch": epoch}, sort_keys=True), flush=True)
            break

    assert best is not None
    return {
        "arm": asdict(arm),
        "best": {k: v for k, v in best.items() if k not in ("state", "teacher_state", "teacher_keys", "grid")},
        "state": best["state"],
        "teacher_state": best["teacher_state"],
        "teacher_keys": best["teacher_keys"],
        "grid": best["grid"],
        "history": history,
        "memory": memory_np,
    }


def predict_coeff(
    result: dict[str, Any],
    split: str,
    features: dict[str, np.ndarray],
    family: dict[str, np.ndarray],
    teacher_keys_np: np.ndarray,
    *,
    device: torch.device,
) -> np.ndarray:
    arm = Arm(**result["arm"])
    model = MultiPrototypeStudent(features["fit"].shape[1], arm.prototypes).to(device)
    model.load_state_dict(result["state"])
    model.eval()
    active_keys_np = result.get("teacher_keys", teacher_keys_np)
    keys = torch.as_tensor(active_keys_np, device=device)
    memory = torch.as_tensor(result["memory"], device=device)
    with torch.no_grad():
        ident = model(torch.as_tensor(features[split], device=device))
        logit = base.logits(
            ident,
            keys,
            torch.as_tensor(family[split], device=device),
            torch.as_tensor(family["fit"], device=device),
            temperature=float(result["best"]["temperature"]),
            family_weight=float(result["best"]["family_weight"]),
            self_idx=torch.arange(len(features["fit"]), device=device) if split == "fit" else None,
        )
        pred = base.readout(logit, memory, int(result["best"]["support"]))
    return pred.cpu().numpy().astype(np.float32)


def execute() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    verify_source()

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
    if features["fit"].shape[1] != 176:
        raise RuntimeError(features["fit"].shape)

    teacher_model, teacher_keys, teacher_meta = base.teacher_bank(data, device)
    print("SEMANTIC_SWEEP_TEACHER", json.dumps(teacher_meta, sort_keys=True), flush=True)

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
        if arm.joint_teacher:
            trained = train_joint_arm(
                arm, features, family, teacher_model, data, device=device
            )
        else:
            trained = train_arm(
                arm, features, family, teacher_keys, data, device=device
            )
        coeff = {
            s: predict_coeff(trained, s, features, family, teacher_keys, device=device)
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
        record = {
            "arm": asdict(arm),
            "student_best": trained["best"],
            "step02_tune_PearsonDelta": step02_tune,
            "step03": step03,
            "base": base_gene,
            "corrected": corrected,
        }
        results.append(record)
        print(
            "SEMANTIC_SWEEP_ARM_TUNE",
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
    print("SEMANTIC_SWEEP_TUNE_FREEZE", json.dumps(ranking, sort_keys=True), flush=True)

    # First HOLD-truth read.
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
        print("SEMANTIC_SWEEP_HOLD", json.dumps(h, sort_keys=True), flush=True)

    summary = {
        "schema_version": 1,
        "experiment": "direct_mil_1500_semantic_sweep",
        "source_run": 36129729981,
        "selection": "176D semantic sweep; FIT train, TUNE select, HOLD after freeze",
        "teacher": teacher_meta,
        "tune_ranking": ranking,
        "hold_results": hold_rows,
        "selected": hold_rows[0],
        "historical_target": {"step02": 0.5924883417873266, "step03": 0.6025499488874759},
    }
    base.write_json(OUT / "summary.json", summary)
    print("SEMANTIC_SWEEP_FINAL", json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    execute()
