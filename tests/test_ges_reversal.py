"""GES turning phase (ges_search(..., turning=True)).

The phase is off by default, so the first check is that without it the
search is unchanged in the graph, the score, and stats. Next come properties
that do not depend on a numerical threshold: the score is never below plain
GES, the result is a valid CPDAG, the max_parents and min_delta constraints
are respected, and inner-move deltas agree (verify_deltas). Escape from
local optima is checked as a share of problems rather than a specific
instance: on 20 random graphs the phase should noticeably raise the score
on at least a few.
"""

import numpy as np
import pytest

from whydra.algorithms.score_based import ges as ges_module
from whydra.algorithms.score_based.ges import ges_search, total_score
from whydra.algorithms.score_based.pdag import dag_to_cpdag, pdag_to_dag
from whydra.algorithms.score_based.scores import LocalScoreCache
from whydra.evaluation.graph_utils import get_adj_matrix

SEEDS = range(20)


def random_dag(p, n_edges, rng):
    W = np.zeros((p, p))
    pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    for k in rng.choice(len(pairs), size=n_edges, replace=False):
        a, b = pairs[k]
        W[a, b] = rng.uniform(0.5, 2.0) * rng.choice([-1, 1])
    perm = rng.permutation(p)
    return W[np.ix_(perm, perm)]


def sample_linear_sem(W, n_samples, rng):
    p = W.shape[0]
    noise = rng.normal(size=(n_samples, p))
    out = np.zeros((n_samples, p))
    remaining = set(range(p))
    while remaining:
        v = min(v for v in remaining if not any(W[u, v] != 0 for u in remaining))
        remaining.discard(v)
        out[:, v] = noise[:, v] + out @ W[:, v]
    return out


def problem(seed, p=10, n_edges=12, n_samples=500):
    rng = np.random.default_rng(seed)
    return sample_linear_sem(random_dag(p, n_edges, rng), n_samples, rng)


def run(data, **kwargs):
    p = data.shape[1]
    graph, score = ges_search(
        data, "local_score_BIC", [f"X{i + 1}" for i in range(p)], **kwargs
    )
    return get_adj_matrix(graph), score


def plain_then_reversal(data, max_parents=None, min_delta=0.0):
    """Internal ges_search path: CPDAG matrix before and after the phase."""
    p = data.shape[1]
    cache = LocalScoreCache(data, "local_score_BIC")
    C = np.zeros((p, p), dtype=np.int8)
    C, _ = ges_module._forward_phase(C, cache, p, 3, max_parents, min_delta, False)
    C, _ = ges_module._backward_phase(C, cache, p, 3, min_delta, False)
    plain = C.copy()
    C, turns = ges_module._reversal_phase(C, cache, p, 3, max_parents, min_delta, False)
    return plain, C, turns, cache


# ============================================================
#  Compatibility: default is plain GES
# ============================================================


@pytest.mark.parametrize("seed", range(5))
def test_default_is_plain_ges(seed):
    data = problem(seed)
    stats_default, stats_off = {}, {}
    mat_default, score_default = run(data, stats=stats_default)
    for off in (False, None):
        stats_off = {}
        mat_off, score_off = run(data, turning=off, stats=stats_off)
        assert np.array_equal(mat_off, mat_default)
        assert score_off == score_default
        assert set(stats_off) == set(stats_default)
    assert "ges_turns" not in stats_default


# ============================================================
#  Phase properties
# ============================================================


@pytest.mark.parametrize("seed", SEEDS)
def test_never_scores_below_plain_ges(seed):
    data = problem(seed)
    _, plain = run(data)
    stats = {}
    _, score = run(data, turning=True, stats=stats)
    assert score >= plain - 1e-9
    assert stats["ges_score_plain"] == pytest.approx(plain)
    assert stats["ges_score"] == score
    if stats["ges_turns"] == 0:
        assert score == plain


def test_covariance_backend_scores_reversals_with_the_reference_scorer():
    data = problem(15, p=4, n_edges=4)
    data[:, 3] += 10_000
    data *= 1e6
    _, plain = run(data, bic_backend="covariance")
    stats = {}
    _, score = run(data, turning=True, bic_backend="covariance", stats=stats)
    assert score >= plain - 1e-9
    assert stats["ges_score_plain"] == pytest.approx(plain)
    if stats["ges_turns"] == 0:
        assert score == plain


def test_reoptimization_accounts_for_candidate_pool_truncation():
    data = problem(4, p=7, n_edges=10)
    p = data.shape[1]
    graph, _ = ges_search(
        data,
        "local_score_BIC",
        [f"X{i + 1}" for i in range(p)],
        turning=True,
    )
    assert graph.metadata["approximate"]
    assert graph.metadata["truncated_candidate_pools"] > 0


def test_escapes_local_optima_on_a_share_of_problems():
    """On p=10, n=500, original GES gets stuck on roughly one in four problems."""
    gains = []
    for seed in SEEDS:
        data = problem(seed)
        _, plain = run(data)
        _, score = run(data, turning=True)
        gains.append(score - plain)
    assert sum(g > 1.0 for g in gains) >= 3, gains


@pytest.mark.parametrize("seed", [2, 5, 6, 15])
def test_result_is_a_valid_cpdag(seed):
    _, C, _, cache = plain_then_reversal(problem(seed))
    dag = pdag_to_dag(C)
    assert dag is not None
    assert np.array_equal(dag_to_cpdag(dag), C)
    assert ges_module._is_acyclic(dag)
    assert total_score(C, cache) is not None


@pytest.mark.parametrize("limit", [1, 2])
def test_max_parents_is_respected(limit):
    """Reversing u -> v adds v as a parent of u — this constraint is what is checked."""
    for seed in range(8):
        data = problem(seed, n_edges=18, n_samples=800)
        _, C, _, _ = plain_then_reversal(data, max_parents=limit)
        assert pdag_to_dag(C).sum(0).max() <= limit


def test_min_delta_bounds_the_gain_of_an_accepted_reversal():
    min_delta = 10.0
    for seed in SEEDS:
        stats = {}
        run(problem(seed), turning=True, min_delta=min_delta, stats=stats)
        gain = stats["ges_score"] - stats["ges_score_plain"]
        assert stats["ges_turns"] == 0 or gain > min_delta


@pytest.mark.parametrize("seed", [2, 5])
def test_inner_moves_pass_delta_verification(seed):
    run(problem(seed), turning=True, verify_deltas=True)


def test_verbose_reports_reversals(capsys):
    run(problem(15), turning=True, verbose=True)
    assert "Reverse(" in capsys.readouterr().out
