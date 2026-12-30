import numpy as np
import pytest

from tests.test_lazy_imports import fresh_python
from tests.test_multisite_c1 import AllEdgesClassifier
from tests.test_multisite_covariance import VIEWS, A, B
from whydra.algorithms.multisite import H2Search, h2_search
from whydra.algorithms.multisite.h2 import (
    assemble_h2,
    never_share,
    tiers_station,
)
from whydra.evaluation.graph_utils import get_adj_matrix


def _chain_co():
    return np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=bool)


def test_never_share_and_station_tiers_match_reference_rules():
    co = _chain_co()
    assert never_share([0, 1, 2], co) == 1.0
    assert never_share([0, -1, -1], co) == 0.0
    assert tiers_station([[0, 1], [1, 2]], 3) == [0, 0, 1]


def test_assemble_selects_grasp_kernel_for_distant_never_pairs():
    c1 = np.zeros((3, 3), dtype=int)
    c1[0, 2] = c1[2, 0] = -1
    kernel = np.zeros((3, 3), dtype=int)
    result, basis = assemble_h2(c1, _chain_co(), [0, 1, 2], kernel)
    assert basis == "GRaSP max-det"
    assert not result.any()


def test_assemble_keeps_c1_when_stage_evidence_is_unknown():
    c1 = np.zeros((3, 3), dtype=int)
    c1[0, 2] = c1[2, 0] = -1
    result, basis = assemble_h2(c1, _chain_co(), [0, -1, -1], None)
    assert basis == "C1"
    assert np.array_equal(result, c1)


def test_tier_orientation_and_station_pruning():
    c1 = np.zeros((3, 3), dtype=int)
    c1[0, 1] = c1[1, 0] = -1
    c1[0, 2] = c1[2, 0] = -1
    result, basis = assemble_h2(c1, _chain_co(), [0, 1, 1], c1, mode="station")
    assert basis == "GRaSP max-det"
    assert result[0, 1] == 1
    assert result[1, 0] == -1
    assert result[0, 2] == result[2, 0] == 0
    assert not np.any((result == 1) & (result.T == 1))


def test_h2_rejects_invalid_design_and_stage_contracts():
    with pytest.raises(ValueError, match="design"):
        h2_search([A], [[0, 1]], design="unknown")
    with pytest.raises(ValueError, match="stages"):
        h2_search([A], [[0, 1]], design="ionc")
    with pytest.raises(ValueError, match="stages"):
        h2_search([A], [[0, 1]], design="ionc", stages=[0])


def test_h2_single_variable_has_no_edges_and_skips_c1_pairs():
    data = np.array([[0.0], [1.0], [2.0], [4.0], [3.0], [6.0]])
    graph = h2_search([data], [[0]], stages=[0])
    assert graph.graph_kind == "pdag"
    assert not get_adj_matrix(graph).any()
    assert graph.metadata["basis"] == "C1"
    assert graph.metadata["c1_n_pairs"] == 0


def test_h2_chain_end_to_end_returns_general_graph():
    graph = h2_search(
        [A, B],
        VIEWS,
        node_names=["A", "B", "C"],
        design="chain",
        seed=3,
    )
    endpoint = get_adj_matrix(graph)
    assert [node.get_name() for node in graph.get_nodes()] == ["A", "B", "C"]
    assert graph.graph_kind == "pdag"
    assert graph.metadata["algorithm"] == "H2"
    assert graph.metadata["experimental"] is True
    assert graph.metadata["design"] == "chain"
    assert graph.metadata["basis"] == "GRaSP max-det"
    assert graph.metadata["n_eff"] == 8
    assert np.array_equal(graph.metadata["co_observed"], _chain_co())
    expected = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, 0]])
    assert np.array_equal(endpoint, expected)
    assert not np.any((endpoint == 1) & (endpoint.T == 1))


def test_h2_ionc_matches_the_reference_fixture():
    graph = h2_search([A, B], VIEWS, stages=[0, 1, 2], seed=3)
    expected = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 0]])
    assert np.array_equal(get_adj_matrix(graph), expected)
    assert graph.metadata["basis"] == "GRaSP max-det"


def test_multisite_export_loads_h2_lazily_without_sklearn():
    fresh_python("""
        import sys
        from whydra.algorithms import multisite
        assert 'whydra.algorithms.multisite.h2' not in sys.modules
        assert set(multisite.__all__) <= set(dir(multisite))
        assert multisite.h2_search is multisite.h2_search
        assert multisite.H2Search is multisite.H2Search
        assert 'whydra.algorithms.multisite.h2' in sys.modules
        assert 'sklearn' not in sys.modules
    """)


def test_h2_chain_never_constructs_or_calls_c1_classifier():
    classifier = AllEdgesClassifier()
    graph = h2_search(
        [A, B],
        VIEWS,
        design="chain",
        seed=3,
        c1_classifier=classifier,
    )
    assert graph.metadata["basis"] == "GRaSP max-det"
    assert graph.metadata["c1_classifier_used"] is False
    assert not classifier.inputs


def test_h2_c1_fallback_can_run_without_a_classifier():
    graph = h2_search([A, B], VIEWS, stages=[0, -1, -1], seed=3)
    assert graph.metadata["basis"] == "C1"
    assert graph.metadata["c1_classifier_used"] is False
    assert graph.metadata["c1_n_added"] == 0


def test_h2_c1_fallback_uses_the_supplied_classifier():
    classifier = AllEdgesClassifier()
    graph = h2_search(
        [A, B],
        VIEWS,
        stages=[0, -1, -1],
        seed=3,
        c1_classifier=classifier,
    )
    assert graph.metadata["basis"] == "C1"
    assert graph.metadata["c1_classifier_used"] is True
    assert graph.metadata["c1_n_added"] == 1
    assert len(classifier.inputs) == 1


def test_h2_oop_api_matches_the_function_facade():
    oop = H2Search(seed=3).run([A, B], VIEWS, design="chain")
    facade = h2_search([A, B], VIEWS, design="chain", seed=3)
    assert np.array_equal(get_adj_matrix(oop), get_adj_matrix(facade))
    assert oop.metadata.keys() == facade.metadata.keys()
    for key in oop.metadata:
        if isinstance(oop.metadata[key], np.ndarray):
            assert np.array_equal(oop.metadata[key], facade.metadata[key])
        else:
            assert oop.metadata[key] == facade.metadata[key]
