import numpy as np
import pytest

from whydra.algorithms.multisite._graph import (
    co_observed,
    endpoint_to_graph,
    local_pc_graphs,
    meek_close,
    vote_graphs,
)
from whydra.algorithms.multisite._validation import validate_multisite
from whydra.evaluation.graph_utils import get_adj_matrix


def test_validate_multisite_normalizes_arrays_views_and_names():
    datasets, variables, names = validate_multisite(
        [[[1, 2], [3, 4]], np.array([[5.0], [7.0]])],
        [(1, 0), [1]],
        node_names=["a", "b"],
    )
    assert names == ["a", "b"]
    assert variables == [[1, 0], [1]]
    assert all(isinstance(data, np.ndarray) for data in datasets)
    assert datasets[0].shape == (2, 2)


@pytest.mark.parametrize(
    ("datasets", "variables", "match"),
    [
        ([np.ones((2, 2))], [[0, 0]], "unique"),
        ([np.ones((2, 2))], [[0, 1, 2]], "columns"),
        ([np.ones((2, 1))], [[]], "nonempty"),
        ([np.ones((2, 1))], [[0, 1]], "columns"),
        ([np.ones((2, 1))], [[1]], "columns"),
        ([np.array([[1.0, np.nan], [2.0, 3.0]])], [[0, 1]], "finite"),
        ([np.ones((2, 1))], [[0], [1]], "length"),
        ([np.ones((2, 1))], [[0]], "zero variance"),
    ],
)
def test_validate_multisite_rejects_invalid_inputs(datasets, variables, match):
    with pytest.raises(ValueError, match=match):
        validate_multisite(datasets, variables)


def test_co_observed_and_endpoint_graph_round_trip():
    co = co_observed([[0, 1], [1, 2]], 3)
    expected_co = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=bool)
    assert np.array_equal(co, expected_co)
    endpoint = np.array([[0, 1, 0], [-1, 0, -1], [0, -1, 0]])
    graph = endpoint_to_graph(endpoint, ["A", "B", "C"], graph_kind="pdag")
    assert graph.graph_kind == "pdag"
    assert np.array_equal(get_adj_matrix(graph), endpoint)


def test_vote_graphs_preserves_a_majority_direction():
    directed = np.array([[0, 1], [-1, 0]])
    undirected = np.array([[0, -1], [-1, 0]])
    voted = vote_graphs([directed, undirected], [[0, 1], [0, 1]], 2)
    assert np.array_equal(voted, directed)


def test_meek_close_orients_a_noncollider():
    endpoint = np.zeros((3, 3), dtype=int)
    endpoint[0, 1], endpoint[1, 0] = 1, -1
    endpoint[1, 2] = endpoint[2, 1] = -1
    closed = meek_close(endpoint)
    assert closed[1, 2] == 1
    assert closed[2, 1] == -1


def test_local_pc_vote_handles_independent_data():
    rng = np.random.default_rng(4)
    data = rng.normal(size=(200, 2))
    graphs = local_pc_graphs([data], [[0, 1]], 2)
    voted = vote_graphs(graphs, [[0, 1]], 2)
    assert not voted.any()
