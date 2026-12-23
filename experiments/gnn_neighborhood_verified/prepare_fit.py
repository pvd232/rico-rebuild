"""Rebuild a fresh FIT candidate bank for the first VIPER validation stage."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize


def checked(path: Path, digest: str) -> Path:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(path)
    return path


def main() -> None:
    torch.set_num_threads(2)
    root = Path.home() / "Library/Application Support/RICO/string112-1221-2106"
    out = Path("inputs/gnn_fresh")
    out.mkdir(parents=True, exist_ok=True)
    source = "7dab1ba94a31e0e93893df8b750907ad81213156ca7d743eb924b985aa9688d0"
    prior = "112f962344d880ee80acf1e623aa5c7374a9560956fedda9be207e6536a8ff94"
    path = checked(
        root / "string/work/sensitivity/independent/response_data.pt", source
    )
    data = torch.load(path, weights_only=True, mmap=True, map_location="cpu")["data"]
    y = data["fit_truth"].float()
    ids = list(data["perturbations"]["fit"])
    if (
        len(set(ids)) != 1703
        or y.shape != (1703, 5000)
        or not torch.equal(data["split_rows"]["fit"], torch.arange(1703))
    ):
        raise ValueError("FIT order")
    with np.load(checked(root / "frozen/work/priors.npz", prior)) as archive:
        x = torch.tensor(archive["modern_annotations"][:1703], dtype=torch.float64)
    sd = x.std(0, unbiased=False)
    x = (x - x.mean(0)) / sd.clamp_min(
        (0.01 * sd.square().mean().sqrt()).clamp_min(1e-6)
    )
    x -= x.mean(0)
    if x.shape != (1703, 6766) or int((sd == 0).sum()) != 403:
        raise ValueError("annotation support")
    x[:, sd == 0] = 0
    eigen, u = torch.linalg.eigh(x @ x.T)
    if not eigen[-256] > eigen[-257] > 0:
        raise ValueError("ambiguous SVD boundary")
    v = (x.T @ u[:, -256:].flip(1)) / eigen[-256:].flip(0).sqrt()
    v *= v.gather(0, v.abs().argmax(0, keepdim=True)).sign()
    v[sd == 0] = 0
    w = (v * 6766**0.5 / (x @ v).std(0, unbiased=False)).float()
    z = (x / 6766**0.5).float() @ w
    z = (z - z.mean(0)) / z.std(0, unbiased=False).clamp_min(1e-6)
    scores = normalize(y, dim=1) @ normalize(y, dim=1).T
    vals, targets = scores.fill_diagonal_(-torch.inf).topk(97, dim=1)
    if (vals[:, 95] == vals[:, 96]).any() or not torch.isfinite(vals).all():
        raise ValueError("invalid FIT neighborhood")
    sim = normalize(z, dim=1) @ normalize(z, dim=1).T
    if not torch.isfinite(sim).all():
        raise ValueError("invalid projected features")
    proposed = sim.fill_diagonal_(-torch.inf).topk(16, dim=1).indices
    bank = dict(targets=targets[:, :96].tolist(), proposed=proposed.tolist())
    payload = json.dumps(bank, separators=(",", ":")).encode()
    (out / "bank.json").write_bytes(payload)
    print(
        json.dumps(
            dict(
                response=source,
                annotations=prior,
                bank=hashlib.sha256(payload).hexdigest(),
                order=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                probabilities=hashlib.sha256(
                    (vals[:, :96] / 0.2).softmax(1).numpy().tobytes()
                ).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    main()
