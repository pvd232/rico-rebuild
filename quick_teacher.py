"""Two matched seeds for four cell encoders with a common ridge retrieval student."""

import hashlib
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any, override

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

WORK = Path("frozen/work")
OUT = Path("quick_results")
MODES = ("attention", "mean", "moments", "hybrid")
SEEDS = (123464, 123465)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def standardize(x: Tensor) -> Tensor:
    return (x - x.mean(0)) / x.std(0, unbiased=False).clamp_min(1e-6)


class Encoder(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        teacher = importlib.import_module("rico.domain.mil.teacher")
        base = teacher.PrivilegedTeacher(112, 128)
        base.coeff_head[-1] = nn.Linear(256, 128)
        self.mode = mode
        self.summary: nn.Module = nn.Identity()
        if mode == "hybrid":
            base.response_encoder = nn.Sequential(
                nn.Linear(64, 192), nn.SiLU(), nn.LayerNorm(192), nn.Linear(192, 128)
            )
            self.summary = nn.Sequential(
                nn.Linear(129, 48), nn.SiLU(), nn.Linear(48, 128)
            )
        if mode in ("attention", "hybrid"):
            self.attention = base
        else:
            self.query = base.identity_query
            self.head = base.coeff_head
            size, width = (64, 682) if mode == "mean" else (129, 511)
            self.summary = nn.Sequential(
                nn.Linear(size, width),
                nn.SiLU(),
                nn.LayerNorm(width),
                nn.Linear(width, 128),
            )

    @override
    def forward(
        self, identity: Tensor, bag: Tensor, mask: Tensor, stats: Tensor
    ) -> tuple[Tensor, Tensor]:
        if self.mode == "attention":
            return self.attention(identity, bag, mask)
        if self.mode == "hybrid":
            a = self.attention
            h = (
                a.response_encoder(bag)
                + (a.identity_query(identity) + self.summary(stats))[:, None]
            )
            context, _ = a.cell_self_attn(
                h, h, h, key_padding_mask=~mask, need_weights=False
            )
            h = a.cell_attn_norm(h + context)
            logits = a.attn_w(torch.tanh(a.attn_v(h))).squeeze(-1)
            pooled = (
                F.softmax(logits.masked_fill(~mask, -1e9), 1)[:, :, None] * h
            ).sum(1)
            return F.normalize(pooled), a.coeff_head(pooled)
        pooled = self.query(identity) + self.summary(
            stats[:, :64] if self.mode == "mean" else stats
        )
        return F.normalize(pooled), self.head(pooled)


def sample(pool: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    offsets = pool["offsets"].numpy()
    count = np.diff(offsets)
    rng = np.random.default_rng(1226)
    order = np.lexsort((rng.random(offsets[-1]), np.repeat(np.arange(1703), count)))
    valid = np.arange(32) < count[:, None]
    indices = np.where(valid, offsets[:-1, None] + np.arange(32), 0)
    selected = np.where(valid, order[indices], -1)
    assert np.all(
        (selected[valid] >= np.repeat(offsets[:-1], valid.sum(1)))
        & (selected[valid] < np.repeat(offsets[1:], valid.sum(1)))
    )
    mask = torch.from_numpy(valid)
    bag = pool["values"][selected.clip(0)] * mask[..., None]
    n = mask.sum(1, keepdim=True)
    mean = bag.sum(1) / n
    var = ((bag - mean[:, None]).square() * mask[..., None]).sum(1) / (n - 1).clamp_min(
        1
    )
    stats = torch.cat(
        [standardize(mean), standardize(var), standardize(n.float().log())], 1
    )
    return bag.cuda(), mask.cuda(), stats.cuda(), torch.from_numpy(selected)


def fit(
    mode: str, seed: int, tensors: tuple[Tensor, ...], target: Tensor, batches: Tensor
) -> tuple[Tensor, dict[str, Any]]:
    torch.manual_seed(seed)
    model = Encoder(mode).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    torch.cuda.synchronize()
    start = time.monotonic()
    for ids in batches:
        optimizer.zero_grad(set_to_none=True)
        _, y = model(*(v[ids] for v in tensors))
        loss = F.mse_loss(y, target[ids])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    model.eval()
    with torch.no_grad():
        keys = torch.cat(
            [model(*(v[s : s + 128] for v in tensors))[0] for s in range(0, 1703, 128)]
        )
    name = f"{mode}_{seed}"
    torch.save(model.state_dict(), OUT / f"{name}.pt")
    return keys, dict(
        seconds=seconds, parameters=sum(p.numel() for p in model.parameters())
    )


def main() -> None:
    torch.use_deterministic_algorithms(True)
    sys.path.insert(0, str((WORK / "sensitivity/lib").resolve()))
    OUT.mkdir(exist_ok=True)
    folder = WORK / "sensitivity/independent"

    def load(key: str) -> dict[str, Any]:
        return torch.load(
            folder / f"{key}.pt", weights_only=True, map_location="cpu", mmap=True
        )

    pool, dep, data = (
        load("cell_pool"),
        load("dependency"),
        load("response_data")["data"],
    )
    bag, mask, stats, selected = sample(pool)
    identity = data["identity"][:1703].cuda()
    assert identity.shape == (1703, 112)
    assert torch.equal(
        torch.cat([data["split_rows"][k] for k in ("fit", "tune", "hold")]),
        torch.arange(2057),
    )
    target = standardize(dep["memory"].cuda())
    bank = data["fit_truth"].cuda()
    z = (
        torch.from_numpy(np.load(WORK / "priors.npz")["modern_annotations"])
        .cuda()
        .float()
    )
    spread = z[:1703].std(0, unbiased=False)
    z = ((z - z[:1703].mean(0)) / spread.clamp_min(1e-6))[:, spread > 0]
    gram = z @ z[:1703].T
    gram /= gram[:1703].diag().mean()
    ridge = torch.linalg.solve(
        gram[:1703] + torch.eye(1703, device="cuda"), gram[1703:].T
    ).T
    np.savez(
        OUT / "axes.npz",
        selected=selected.numpy(),
        genes=data["gene_ids"],
        tune=data["perturbations"]["tune"],
        hold=data["perturbations"]["hold"],
    )
    records = {}
    for seed in SEEDS:
        batches = torch.randint(
            1703, (224, 64), generator=torch.Generator().manual_seed(seed)
        ).cuda()
        for mode in MODES:
            name = f"{mode}_{seed}"
            file = OUT / f"{name}.npy"
            record = OUT / f"{name}.json"
            if not record.exists():
                keys, meta = fit(
                    mode, seed, (identity, bag, mask, stats), target, batches
                )
                queries = F.normalize(ridge @ (keys - keys.mean(0)) + keys.mean(0))
                pred = F.softmax((queries @ keys.T) / 0.1, dim=1) @ bank
                assert pred.shape == (354, 5000) and torch.isfinite(pred).all()
                np.save(file, pred.cpu().numpy())
                meta.update(
                    batch_sha=hashlib.sha256(
                        batches.cpu().numpy().tobytes()
                    ).hexdigest(),
                    prediction_sha=digest(file),
                    model_sha=digest(OUT / f"{name}.pt"),
                )
                record.write_text(json.dumps(meta))
            records[name] = json.loads(record.read_text())
            print(
                name, records[name]["seconds"], records[name]["parameters"], flush=True
            )
    files = [folder / f"{k}.pt" for k in ("dependency", "cell_pool", "response_data")]
    files.extend(
        [WORK / "priors.npz", WORK / "sensitivity/lib/rico/domain/mil/teacher.py"]
    )
    receipt = dict(
        records=records,
        inputs={str(f): digest(f) for f in files},
        source=digest(Path(__file__)),
        axes=digest(OUT / "axes.npz"),
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
    )
    (OUT / "receipt.json").write_text(json.dumps(receipt))


if __name__ == "__main__":
    main()
