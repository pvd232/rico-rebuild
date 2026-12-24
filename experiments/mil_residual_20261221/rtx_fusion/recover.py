"""Cold-start link prediction on FIT. Neither hidden STRING axis reaches the encoder."""

import hashlib
import json
from pathlib import Path
from typing import Any, override

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

N = 1703
SEEDS = (123464, 123465, 123466)
PINS = {
    "source.npz": "2defcd1ce3869f98a02d62807be205a8f70d4418257c39e71e60f6fed517476d",
    "physical.npz": "85094d32b03228ec3c39e141b420009343f0cd8e76c7ec80d87981c6197105cc",
    "availability.npz": "ff6c1db3f024c9b7b5b0455f46ad739b3f36781090688a9f796d2a37b6d92ea9",
    "../frozen/work/priors.npz": "112f962344d880ee80acf1e623aa5c7374a9560956fedda9be207e6536a8ff94",
}


def load() -> tuple[Tensor, Tensor, Tensor]:
    for name, sha in PINS.items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == sha
    ids = np.load("availability.npz")["ids"][:N].tolist()
    assert len(set(ids)) == N

    def read(path: str, width: int) -> Tensor:
        z = np.load(path)
        loc = {v: i for i, v in enumerate(z["hgnc_ids"].tolist())}
        pos = np.array([loc[i] for i in ids])
        assert len(loc) == 2057
        x = torch.tensor(
            np.stack([z["E"][np.ix_(pos, pos + 2057 * r)] for r in range(width)]),
            device="cuda",
        )
        assert torch.equal(x, x.mT) and not x.diagonal(dim1=1, dim2=2).any()
        return x

    y = read("source.npz", 1)[0]
    assert int((y > 0).sum()) == 49260 and int(y.any(1).sum()) == 1526
    phys = read("physical.npz", 6).log1p()
    anno = torch.tensor(
        np.load("../frozen/work/priors.npz")["modern_annotations"][:N], device="cuda"
    )
    return y, phys, anno


def channels(
    q: Tensor, v: Tensor, graph: Tensor, p: Tensor, a: Tensor
) -> tuple[Tensor, Tensor]:
    """Propagate visible STRING partner profiles via seven non-STRING relations."""
    assert graph.shape == (len(v), len(v)) and not torch.isin(q, v).any()
    w = ((1 + len(v)) / (1 + a[v].sum(0))).log() * a[v].any(0)
    x = F.normalize(a * w, dim=1)
    cos = x[q] @ x[v].T
    physical = p[:, q][:, :, v]
    degree = (graph > 0).float().sum(0).log1p().expand(len(q), -1)
    direct = torch.cat((degree[None], cos[None] * 5, physical), dim=0)
    adj = torch.cat((cos[None].pow(4), physical), dim=0)
    # A relation-specific graph convolution. Each visible node sends its observed
    # STRING profile. The learned transforms mix the seven aggregated channels.
    adj = adj / adj.sum(2, keepdim=True).clamp_min(1e-12)
    messages = adj @ graph
    return direct.movedim(0, 2).contiguous(), messages.movedim(0, 2).contiguous()


class Ranker(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.direct = nn.Linear(8, 32)
        self.relations = nn.Linear(7, 32, bias=False)
        self.out = nn.Sequential(
            nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    @override
    def forward(self, d: Tensor, m: Tensor, enabled: bool) -> Tensor:
        h = self.direct(d)
        if enabled:
            h = h + self.relations((m * 100).log1p())
        return self.out(h).squeeze(-1)


def train(
    episodes: list[tuple[Tensor, Tensor, Tensor]], seed: int, enabled: bool
) -> Ranker:
    torch.manual_seed(seed)
    net = Ranker().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for step in range(160):
        d, m, y = episodes[step % len(episodes)]
        rows = torch.randint(len(d), (96,), device=d.device)
        pred = net(d[rows], m[rows], enabled)
        loss = -(pred.log_softmax(1) * y[rows]).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 159 and enabled:
            grad = net.relations.weight.grad
            assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0
        opt.step()
    return net.eval()


def measure(scores: Tensor, target: Tensor, keep: Tensor) -> Tensor:
    """Group exact ties for AP and split credit uniformly at the top-four boundary."""
    s = scores.masked_fill(~keep, -torch.inf).double()
    label = (target & keep).double()
    order = s.argsort(dim=1, descending=True)
    sorted_s = s.gather(1, order)
    pos = label.gather(1, order)
    tp = pos.cumsum(1)
    end = torch.ones_like(pos, dtype=torch.bool)
    end[:, :-1] = sorted_s[:, :-1] != sorted_s[:, 1:]
    rank = torch.arange(1, s.shape[1] + 1, device=s.device)
    # Move the cumulative precision at each threshold back to its tied positives.
    idx = (
        rank.expand_as(pos)
        .masked_fill(~end, s.shape[1] + 1)
        .flip(1)
        .cummin(1)
        .values.flip(1)
        - 1
    )
    n = pos.sum(1)
    ap = ((tp / rank).gather(1, idx) * pos).sum(1) / n.clamp_min(1)
    cut = sorted_s[:, 3:4]
    above = s > cut
    equal = s == cut
    hits = (label * above).sum(1) + (4 - above.sum(1)) * (label * equal).sum(
        1
    ) / equal.sum(1)
    return torch.stack((n, ap, hits / 4, hits / n.clamp_min(1)), 1)


def fold(
    f: int, parts: list[Tensor], y: Tensor, p: Tensor, a: Tensor
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    q = parts[f]
    v = torch.cat([r for i, r in enumerate(parts) if i != f])
    visible = y[v][:, v]
    d, m = channels(q, v, visible, p, a)
    # No response data, labels for the test rows, STRING PCA or fitted graph embeddings.
    episodes = []
    for inner in v.tensor_split(4):
        train_v = v[~torch.isin(v, inner)]
        di, mi = channels(inner, train_v, y[train_v][:, train_v], p, a)
        labels = (y[inner][:, train_v] > 0).float()
        has = labels.any(1)
        episodes.append((di[has], mi[has], F.normalize(labels[has], p=1, dim=1)))
    scores = {
        "degree": d[:, :, 0],
        "annotations": d[:, :, 1],
        "physical": d[:, :, 2:].sum(2),
        "diffusion": m.mean(2),
    }
    states: dict[str, Any] = {}
    for enabled in (False, True):
        name = "gnn" if enabled else "mlp"
        for seed in SEEDS:
            model = train(episodes, seed, enabled)
            states[f"{name}_{seed}"] = model.state_dict()
            with torch.no_grad():
                scores[f"{name}_{seed}"] = model(d, m, enabled)
                if enabled:
                    scores[f"no_messages_{seed}"] = model(d, m, False)
    test = y[q][:, v] > 0
    tests = {"all": torch.ones_like(test), "unsupported": d[:, :, 2:].sum(2) == 0}
    output = {"row": q, "full_degree": (y[q] > 0).sum(1)}
    for group, mask in tests.items():
        assert mask.sum(1).min() >= 4
        for key, score in scores.items():
            assert torch.isfinite(score).all()
            output[group + "_" + key] = measure(score, test, mask)
    return output, states


def summarize(out: dict[str, Tensor]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for group in ("all", "unsupported"):
        pos = out[group + "_degree"][:, 0]
        for scope, sel in (
            ("eligible", pos > 0),
            ("sparse", (pos > 0) & (pos <= 4)),
            ("dense", pos > 4),
        ):
            table: dict[str, Any] = {"n": int(sel.sum())}
            for key in (
                "degree",
                "annotations",
                "physical",
                "diffusion",
                "mlp",
                "gnn",
                "no_messages",
            ):
                names = (
                    [key + "_" + str(seed) for seed in SEEDS]
                    if key in ("mlp", "gnn", "no_messages")
                    else [key]
                )
                result = torch.stack(
                    [out[group + "_" + name][sel, 1:] for name in names]
                )
                table[key] = result.mean((0, 1)).tolist()
                if key == "gnn":
                    table["gnn_by_seed"] = result.mean(1).tolist()
            report[group + "_" + scope] = table
    return report


def main() -> None:
    torch.use_deterministic_algorithms(True)
    y, p, a = load()
    parts = list(
        torch.randperm(
            N, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1221)
        ).tensor_split(5)
    )
    records = []
    for i in range(5):
        rec, states = fold(i, parts, y, p, a)
        torch.save(states, f"weights{i}.pt")
        records.append({k: v.cpu() for k, v in rec.items()})
        print("FOLD", i, summarize(records[-1])["all_eligible"], flush=True)
    joined = {k: torch.cat([r[k] for r in records]) for k in records[0]}
    assert torch.equal(joined["row"].sort().values, torch.arange(N))
    np.savez(
        "queries.npz", allow_pickle=False, **{k: v.numpy() for k, v in joined.items()}
    )
    report = summarize(joined)
    report["inputs"] = PINS
    report["columns"] = ["AP", "precision@4", "recall@4"]
    Path("recovery.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("RECOVERED", flush=True)


if __name__ == "__main__":
    main()
