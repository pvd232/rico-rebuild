"""Observe FIT-only track normalization and invalid raw-profile rejection."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rico.priors.regulatory_evidence import _abc_links, _ccre_support
from rico.priors.regulatory_profiles import standardize_profiles
from tests.stage_inputs import LocalInput


def test_query_profiles_cannot_change_fitted_track_statistics():
    """Changing query-region evidence leaves FIT means, scales and features identical."""
    raw = np.arange(1, 25, dtype=np.float32).reshape(4, 3, 2)
    fit = np.asarray([0, 2], dtype=np.int64)
    expected, mean, scale = standardize_profiles(raw, fit)
    changed = raw.copy()
    changed[[1, 3]] *= 100
    actual, actual_mean, actual_scale = standardize_profiles(changed, fit)
    np.testing.assert_array_equal(mean, actual_mean)
    np.testing.assert_array_equal(scale, actual_scale)
    np.testing.assert_array_equal(expected[fit], actual[fit])
    assert not np.array_equal(expected[[1, 3]], actual[[1, 3]])


@pytest.mark.parametrize("invalid", [-1.0, np.nan, np.inf])
def test_invalid_raw_profiles_are_rejected(invalid: float):
    """Negative or nonfinite source values fail before log transformation."""
    raw = np.ones((2, 3, 2), dtype=np.float32)
    raw[1, 0, 0] = invalid
    with pytest.raises(ValueError, match="finite and nonnegative"):
        standardize_profiles(raw, np.asarray([0], dtype=np.int64))


def test_gzipped_regulatory_inputs_join_without_filenames(tmp_path: Path) -> None:
    """VIPER returns binary streams for both ENCODE files, without a .gz suffix."""
    hgnc = tmp_path / "hgnc"
    hgnc.write_text(
        json.dumps(
            {
                "response": {
                    "docs": [
                        {"hgnc_id": "HGNC:1", "symbol": "A", "ensembl_gene_id": "ENSG1"}
                    ]
                }
            }
        )
    )
    abc = tmp_path / "abc"
    abc.write_bytes(
        gzip.compress(b"#chr\tTargetGene\tTargetGeneEnsembl_ID\nchr1\tA\tENSG1.2\n")
    )
    links = _abc_links(LocalInput(abc), LocalInput(hgnc), np.array(["HGNC:1"]))
    assert links.gene_index.tolist() == [0]
    ccre = tmp_path / "ccre"
    ccre.write_bytes(gzip.compress(b"chr1\t10\t20\n"))
    regions = pd.DataFrame(
        {"chr": ["chr1", "chr1"], "start": [12, 20], "end": [18, 25], "region": [0, 1]}
    )
    np.testing.assert_array_equal(
        _ccre_support(LocalInput(ccre), regions), [True, False]
    )
