"""Independent checks of response PC fitting and the U/G pairing contract."""

import json
from pathlib import Path

import pytest
import torch

from .monitor import match
from .response_init import fit_projection


def test_fit_projection() -> None:
    g = torch.Generator().manual_seed(123464)
    x = torch.randn(42, 63, generator=g, dtype=torch.float64)
    x[:, 4] = 0
    y = torch.randn(42, 81, generator=g, dtype=torch.float64)
    state = torch.get_rng_state()
    got = fit_projection(x, y, 7)
    assert torch.equal(state, torch.get_rng_state())
    assert not got[4].count_nonzero()
    u, s, _ = torch.linalg.svd(y - y.mean(0), full_matrices=False)
    scores = u[:, :7] * s[:7]
    scores *= scores.gather(0, scores.abs().argmax(0, keepdim=True)).sign()
    a = x / torch.linalg.matrix_norm(x, ord=2)
    expected = a.T @ (2 * scores - a @ (a.T @ scores))
    expected /= (x @ expected).std(0, unbiased=False)
    torch.testing.assert_close(got, expected, atol=1e-9, rtol=1e-9)


def test_only_projection_changes(tmp_path: Path) -> None:
    for arm in ("U", "G"):
        p = tmp_path / arm
        p.mkdir()
        (p / "init.json").write_text(
            json.dumps({"initial": {"step_weight": arm, "matrix": 1}})
        )
        row = dict(
            hidden_retrieval_max=0,
            n=1,
            rows=1,
            hidden=1,
            noise=1,
            rng=1,
            rng_end=1,
            lr=1,
            branches=dict[str, float](),
        )
        (p / "steps.jsonl").write_text(
            "".join(json.dumps(dict(row, step=i + 1)) + "\n" for i in range(14))
        )
    match("G", tmp_path / "U", tmp_path / "G", 1)
    (tmp_path / "G" / "init.json").write_text(
        json.dumps({"initial": {"step_weight": "G", "matrix": 2}})
    )
    with pytest.raises(AssertionError):
        match("G", tmp_path / "U", tmp_path / "G", 1)
