"""Plot semantics and export tests; use an isolated noninteractive backend."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from rico.visualization import (
    agreement,
    heatmap,
    learning_curve,
    paired_effects,
    paper_style,
    save_figure,
    scores,
)


def test_scores_split_pending_and_mean() -> None:
    with paper_style():
        fig, ax = plt.subplots()
        scores(ax, {"A": {"TUNE": [0.5, 0.7]}, "B": {"TUNE": [0.6], "HOLD": [0.4]}})
        assert [text.get_text() for text in ax.texts] == ["HOLD pending"]
        np.testing.assert_allclose(
            np.asarray(ax.collections[1].get_offsets(), dtype=np.float64)[0, 0], 0.6
        )
        assert ax.get_legend_handles_labels()[1] == ["TUNE", "HOLD"]
        plt.close(fig)


def test_paired_effects_reject_mismatched_ids() -> None:
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="same observation IDs"):
        paired_effects(ax, {"gene_a": 0.1}, {"gene_b": 0.2})
    paired_effects(ax, {"a": 0.1, "b": 0.3}, {"a": 0.2, "b": 0.1})
    np.testing.assert_allclose(
        np.asarray(ax.collections[0].get_offsets(), dtype=np.float64)[:, 1], [-0.2, 0.1]
    )
    plt.close(fig)


def test_learning_curve_uses_measured_x_and_mean() -> None:
    fig, ax = plt.subplots()
    learning_curve(ax, {"MIL": {100: [0.3, 0.5], 50: [0.2, 0.4]}}, log_x=True)
    np.testing.assert_allclose(
        np.asarray(ax.lines[0].get_xdata(), dtype=np.float64), [50, 100]
    )
    np.testing.assert_allclose(
        np.asarray(ax.lines[0].get_ydata(), dtype=np.float64), [0.3, 0.4]
    )
    assert ax.get_xscale() == "log"
    with pytest.raises(ValueError, match="positive"):
        learning_curve(ax, {"bad": {0: [1]}}, log_x=True)
    plt.close(fig)


def test_agreement_heatmap_and_export(tmp_path: Path) -> None:
    before = matplotlib.rcParams["font.size"]
    with paper_style():
        fig, axes = plt.subplots(1, 2)
        agreement(axes[0], [1, 2], [1, 2.1])
        img = heatmap(axes[1], [[-0.2, 0.1]], ["G"], ["FIT", "TUNE"], center=0)
        assert img.get_clim() == (-0.2, 0.2)
        pdf, png = save_figure(fig, tmp_path / "figure")
        assert pdf.read_bytes().startswith(b"%PDF")
        assert png.read_bytes().startswith(b"\x89PNG")
        plt.close(fig)
    assert matplotlib.rcParams["font.size"] == before
