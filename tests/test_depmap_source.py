"""Observe pairwise-complete Pearson behavior with independently missing gene values."""

from pathlib import Path

import numpy as np
import pytest
from viper.config import BuildConfig
from viper.stages import StageContext

from rico.priors.depmap import pairwise_complete_pearson
from rico.stages.priors import depmap


def test_pairwise_complete_pearson_matches_shared_observations():
    """Missing values select observations per pair; constant profiles emit zero."""
    raw = np.array(
        [
            [1.0, 8.0, 2.0, 5.0],
            [2.0, np.nan, 3.0, 5.0],
            [np.nan, 6.0, 5.0, 5.0],
            [4.0, 4.0, np.nan, 5.0],
            [5.0, 2.0, 6.0, 5.0],
            [6.0, 1.0, 8.0, 5.0],
        ]
    )
    correlation, counts = pairwise_complete_pearson(raw)
    for i in range(4):
        for j in range(4):
            keep = np.isfinite(raw[:, i]) & np.isfinite(raw[:, j])
            assert counts[i, j] == keep.sum()
            if i == 3 or j == 3:
                assert correlation[i, j] == 0
            else:
                expected = np.corrcoef(raw[keep, i], raw[keep, j])[0, 1]
                assert correlation[i, j] == pytest.approx(expected, abs=1e-12)


def test_stage_routes_separately_declared_output_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Viper's independently allocated output directories reach the builder intact."""
    calls = []

    def record_outputs(
        source: Path, catalog: Path, relation: Path, metadata: Path
    ) -> None:
        """Observe the stage boundary without fitting another measurement."""
        calls.append((source, catalog, relation, metadata))

    monkeypatch.setattr(depmap, "build_depmap_relation", record_outputs)
    context = StageContext(
        run_id="test-run",
        attempt_id=1,
        stage_id="depmap",
        config=BuildConfig(),
        inputs={"source": tmp_path / "source.csv", "catalog": tmp_path / "genes.json"},
        outputs={
            "relation": tmp_path / "relation" / "depmap_relation.npz",
            "metadata": tmp_path / "metadata" / "depmap_metadata.json",
        },
        metrics={},
        numpy_generators={},
    )
    depmap.depmap_relation(context)
    assert calls == [
        (
            context.inputs["source"],
            context.inputs["catalog"],
            context.outputs["relation"],
            context.outputs["metadata"],
        )
    ]
