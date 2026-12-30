"""GRaSP from a covariance matrix with the Gaussian SEM-BIC score.

Canonical graphs have known CPDAGs. The search uses only the supplied
covariance and sample size. The result is a CPDAG. GES is a different
algorithm and is not used as a stand-in.
"""

import math

import numpy as np
import pytest

from whydra.algorithms.score_based import grasp_from_covariance
from whydra.algorithms.score_based.grasp import (
    grasp_from_covariance as grasp_implementation,
)
from whydra.algorithms.score_based.pdag import (
    complete_pdag,
    dag_to_cpdag,
    pdag_to_dag,
)
from whydra.evaluation.graph_utils import get_adj_matrix
from whydra.evaluation.metrics import dag_adj_to_cpdag_endpoint_matrix

from .conftest import (
    generate_linear_sem_data,
    get_chain_graph_3nodes,
    get_collider_graph_3nodes,
    get_fork_graph_3nodes,
    get_v_structure_graph_4nodes,
)

SEEDS = (1, 2, 3, 4, 5)
DIAMOND = np.array([[0, 1.0, 1.0, 0], [0, 0, 0, 1.0], [0, 0, 0, 1.0], [0, 0, 0, 0]])


def mle_covariance(data):
    centered = np.asarray(data, dtype=float) - np.mean(data, axis=0)
    n = len(centered)
    return (centered.T @ centered) / n, n


def run_grasp(W, seed, n_samples=5000, **kwargs):
    p = W.shape[0]
    data = generate_linear_sem_data(W, n_samples=n_samples, seed=seed)
    covariance, n = mle_covariance(data)
    names = [f"X{i + 1}" for i in range(p)]
    graph = grasp_from_covariance(covariance, n, node_names=names, **kwargs)
    return get_adj_matrix(graph), graph


def true_cpdag(W):
    return dag_adj_to_cpdag_endpoint_matrix((W != 0).astype(int))


def endpoint_to_adjacency(mat):
    p = mat.shape[0]
    C = np.zeros((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            if i == j:
                continue
            if mat[i, j] == 1 and mat[j, i] == -1:
                C[i, j] = 1
            elif mat[i, j] == -1 and mat[j, i] == -1:
                C[i, j] = C[j, i] = 1
    return C


def random_dag(p, n_edges, rng):
    W = np.zeros((p, p))
    pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    for k in rng.choice(len(pairs), size=min(n_edges, len(pairs)), replace=False):
        a, b = pairs[k]
        W[a, b] = rng.uniform(0.5, 1.5) * rng.choice([-1, 1])
    return W


# ============================================================
# Input contracts
# ============================================================


def test_rejects_non_square_or_nonsymmetric_covariance():
    with pytest.raises(ValueError, match="square"):
        grasp_from_covariance(np.ones((2, 3)), 10)
    cov = np.eye(2)
    cov[0, 1] = 0.2
    with pytest.raises(ValueError, match="symmetric"):
        grasp_from_covariance(cov, 10)


def test_rejects_nonfinite_covariance_and_invalid_sample_size():
    cov = np.eye(2)
    cov[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        grasp_from_covariance(cov, 10)
    with pytest.raises(ValueError, match="sample size"):
        grasp_from_covariance(np.eye(2), 1)
    with pytest.raises(ValueError, match="sample size"):
        grasp_from_covariance(np.eye(2), 10.5)


def test_rejects_indefinite_covariance():
    with pytest.raises(ValueError, match="positive definite"):
        grasp_from_covariance(np.array([[1.0, 2.0], [2.0, 1.0]]), 100)


def test_rejects_unknown_score_and_nonpositive_penalty():
    with pytest.raises(ValueError, match="sem_bic"):
        grasp_from_covariance(np.eye(2), 20, score="local_score_BIC")
    with pytest.raises(ValueError, match="penalty"):
        grasp_from_covariance(np.eye(2), 20, penalty_discount=0.0)


def test_default_names_and_cpdag_kind():
    graph = grasp_from_covariance(np.eye(2), 40)
    assert grasp_from_covariance is grasp_implementation
    assert [node.get_name() for node in graph.get_nodes()] == ["X1", "X2"]
    assert graph.graph_kind == "cpdag"
    assert graph.metadata["score"] == "sem_bic"
    assert math.isfinite(graph.metadata["grasp_score"])


# ============================================================
# Canonical structures
# ============================================================


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(
    ("name", "W"),
    [
        ("chain", get_chain_graph_3nodes()),
        ("fork", get_fork_graph_3nodes()),
        ("collider", get_collider_graph_3nodes()),
        ("diamond", DIAMOND),
    ],
)
def test_recovers_true_cpdag_on_canonical_structures(name, W, seed):
    estimated, graph = run_grasp(W, seed)
    assert graph.graph_kind == "cpdag"
    assert np.array_equal(estimated, true_cpdag(W))


@pytest.mark.parametrize("seed", SEEDS)
def test_chain_and_centred_fork_are_indistinguishable(seed):
    chain = get_chain_graph_3nodes()
    fork_at_x2 = np.zeros((3, 3))
    fork_at_x2[1, 0] = 0.8
    fork_at_x2[1, 2] = 0.8
    assert np.array_equal(true_cpdag(chain), true_cpdag(fork_at_x2))
    assert np.array_equal(run_grasp(chain, seed)[0], run_grasp(fork_at_x2, seed)[0])


@pytest.mark.parametrize("seed", SEEDS)
def test_collider_keeps_both_arrowheads(seed):
    estimated, _ = run_grasp(get_collider_graph_3nodes(), seed)
    assert estimated[0, 1] == 1
    assert estimated[1, 0] == -1
    assert estimated[2, 1] == 1
    assert estimated[1, 2] == -1


def test_v_structure_recovered_or_matches_its_own_class():
    W = get_v_structure_graph_4nodes()
    hits = sum(np.array_equal(run_grasp(W, seed)[0], true_cpdag(W)) for seed in SEEDS)
    assert hits >= 3


def test_independent_variables_yield_an_empty_graph():
    rng = np.random.default_rng(11)
    data = rng.normal(size=(4000, 3))
    covariance, n = mle_covariance(data)
    graph = grasp_from_covariance(covariance, n)
    assert not get_adj_matrix(graph).any()


def test_search_is_deterministic_for_the_same_covariance():
    data = generate_linear_sem_data(get_chain_graph_3nodes(), n_samples=800, seed=7)
    covariance, n = mle_covariance(data)
    first = get_adj_matrix(grasp_from_covariance(covariance, n))
    second = get_adj_matrix(grasp_from_covariance(covariance, n))
    assert np.array_equal(first, second)


def test_accepts_a_correlation_matrix():
    data = generate_linear_sem_data(get_collider_graph_3nodes(), n_samples=3000, seed=2)
    covariance, n = mle_covariance(data)
    scale = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(scale, scale)
    estimated = get_adj_matrix(grasp_from_covariance(correlation, n))
    assert np.array_equal(estimated, true_cpdag(get_collider_graph_3nodes()))


def test_covariance_scaling_does_not_change_the_graph():
    covariance = np.array([[1.0, 0.8], [0.8, 1.0]])
    expected = np.array([[0, -1], [-1, 0]])
    for scale in (1.0, 1e-18):
        graph = grasp_from_covariance(scale * covariance, 100)
        assert np.array_equal(get_adj_matrix(graph), expected)


# ============================================================
# Structural invariants
# ============================================================


@pytest.mark.parametrize("seed", range(8))
def test_result_is_a_valid_cpdag(seed):
    rng = np.random.default_rng(9000 + seed)
    p = int(rng.integers(4, 8))
    W = random_dag(p, int(1.2 * p), rng)
    estimated, _ = run_grasp(W, seed, n_samples=2000)
    for i in range(p):
        for j in range(p):
            if i != j:
                assert not (estimated[i, j] == 1 and estimated[j, i] == 1)
    C = endpoint_to_adjacency(estimated)
    dag = pdag_to_dag(C)
    assert dag is not None
    assert np.array_equal(complete_pdag(C), C)
    assert np.array_equal(dag_to_cpdag(dag), C)


@pytest.mark.parametrize(
    ("depth", "uncovered_depth", "nonsingular_depth"),
    [(4, 4, 4), (-1, -1, -1)],
    ids=["bounded", "unbounded"],
)
def test_dfs_does_not_revisit_dags_on_a_path(depth, uncovered_depth, nonsingular_depth):
    graph = grasp_from_covariance(
        np.eye(3) + 1,
        100,
        depth=depth,
        uncovered_depth=uncovered_depth,
        nonsingular_depth=nonsingular_depth,
    )
    assert graph.graph_kind == "cpdag"
    assert math.isfinite(graph.metadata["grasp_score"])
