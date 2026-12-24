"""Prepare a FIT-only interaction matrix and separate replay-only query oracle."""

import hashlib
from pathlib import Path

import numpy as np
import torch


def verify(path: str, expected: str) -> None:
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected


def main() -> None:
    verify(
        "source.npz", "2defcd1ce3869f98a02d62807be205a8f70d4418257c39e71e60f6fed517476d"
    )
    verify(
        "physical.npz",
        "85094d32b03228ec3c39e141b420009343f0cd8e76c7ec80d87981c6197105cc",
    )
    verify(
        "availability.npz",
        "ff6c1db3f024c9b7b5b0455f46ad739b3f36781090688a9f796d2a37b6d92ea9",
    )
    priors = "frozen/work/priors.npz"
    verify(priors, "112f962344d880ee80acf1e623aa5c7374a9560956fedda9be207e6536a8ff94")
    ids = np.load("availability.npz")["ids"].tolist()
    assert len(set(ids)) == 2057

    def gather(path: str, channels: int) -> torch.Tensor:
        raw = np.load(path)
        loc = {v: i for i, v in enumerate(raw["hgnc_ids"].tolist())}
        index = np.array([loc[g] for g in ids])
        assert len(loc) == 2057
        return torch.tensor(
            np.stack(
                [
                    raw["E"][np.ix_(index, index[:1703] + 2057 * r)]
                    for r in range(channels)
                ]
            )
        )

    y = gather("source.npz", 1)[0]
    fit = y[:1703].clone()
    assert (
        torch.equal(fit, fit.T)
        and int((fit > 0).sum()) == 49260
        and not fit.diagonal().any()
    )
    assert [int(z.any(1).sum()) for z in (y[:1703], y[1703:1785], y[1785:])] == [
        1526,
        80,
        267,
    ]
    physical = gather("physical.npz", 6).log1p()
    assert torch.equal(physical[:, :1703], physical[:, :1703].mT)
    a = torch.tensor(np.load(priors)["modern_annotations"], dtype=torch.float32)
    count = a[:1703].sum(0)
    a = torch.nn.functional.normalize(
        a * ((1704 / (1 + count)).log() * (count > 0)), dim=1
    )
    cos = a @ a[:1703].T
    torch.save(dict(y=fit, p=physical, cos=cos), "train.pt")
    torch.save(y[1703:].clone(), "oracle.pt")
    print(
        "FIT",
        fit.shape,
        "SHA",
        hashlib.sha256(Path("train.pt").read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
