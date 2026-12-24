import numpy as np

from rico.experiments.txpert_topology import substitute_edges


def test_projection_preserves_outside_and_restores_missing_incoming() -> None:
    base = np.array([[0, 1, 3, 1, 2], [1, 2, 0, 3, 1]])
    projection = {
        "publisher_gene_nodes": 4,
        "mapped": [0, 1, 2],
        "edges": [[0, 1], [1, 0]],
        "split_indices": {"fit": [0], "tune": [1], "hold": [2]},
    }
    output, report = substitute_edges(base, projection)
    edges = set(map(tuple, output.T))
    assert edges == {(3, 0), (1, 3), (0, 1), (1, 0), (1, 2)}
    assert report["retained_outside_induced"] == 2
    assert report["fallback_nodes"] == 1
    assert report["removed"] == 1
    assert report["added"] == 1
