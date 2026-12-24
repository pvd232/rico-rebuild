import numpy as np
import pytest

from rico.experiments.p7_gocam_native_merge import reconcile


def fixture():
    old = {
        "hgnc_ids": np.array(["HGNC:1"]),
        "state_ids": np.array(["a", "dormant"]),
        "process_ids": np.array(["a", "dormant"]),
        "process_group": np.array([7, -1]),
        "seed_node": np.array([0]),
        "seed_query": np.array([0]),
        "seed_role": np.array([4]),
        "seed_value": np.array([1], dtype=np.float32),
    }
    expanded = {
        "hgnc_ids": old["hgnc_ids"],
        "state_ids": np.array(["new", "a"]),
        "process_ids": np.array(["new", "a"]),
        "process_group": np.array([2, 4]),
        "seed_node": np.array([1, 0]),
        "seed_query": np.array([0, 0]),
        "seed_role": np.array([4, 0]),
        "seed_value": np.array([1, 1], dtype=np.float32),
        "edge_source": np.array([0]),
        "edge_target": np.array([1]),
        "edge_relation": np.array(["RO_0002629"]),
        "edge_sign": np.array([1]),
        "edge_witness": np.array(["raw"]),
    }
    return old, expanded


def test_preserve_dormant_original_and_remap_expansion():
    old, expanded = fixture()
    graph, audit = reconcile(old, expanded)
    assert graph["state_ids"].tolist() == ["a", "dormant", "new"]
    assert graph["process_group"].tolist() == [7, -1, 8]
    assert graph["seed_node"].tolist() == [0, 2]
    assert graph["edge_source"].tolist() == [2]
    assert graph["edge_target"].tolist() == [0]
    assert audit["original_only_unseeded_states"] == ["dormant"]
    for name, array in old.items():
        assert np.array_equal(graph[name][: len(array)], array)


def test_reject_incidence_mutation():
    old, expanded = fixture()
    expanded["seed_role"][0] = 3
    with pytest.raises(ValueError, match="incidence"):
        reconcile(old, expanded)
