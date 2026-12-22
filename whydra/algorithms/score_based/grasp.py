"""GRaSP: greedy relaxations of the sparsest permutation.

Lam, Andrews, and Ramsey (UAI 2022) search over permutations of the
variables. Each permutation induces a DAG: every node takes parents from
the nodes that precede it. A tuck moves a child, together with the
ancestors that sit between it and one of its parents, to just before that
parent. Depth-first search accepts a tuck when the SEM-BIC score of the
induced DAG increases, and it continues through score-preserving tucks up
to a depth limit.

The Gaussian score depends on the observations only through the covariance
and the sample size, so this module takes those two quantities as input.
The returned graph is the CPDAG of the DAG induced by the permutation
found at the end of the search.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ..graph_core.validation import validate_node_names
from .pdag import cpdag_matrix_to_general_graph, dag_to_cpdag

_SCORE_TOLERANCE = 1e-8
_DEFAULT_DEPTH = 3
_DEFAULT_UNCOVERED_DEPTH = 1
_DEFAULT_NONSINGULAR_DEPTH = 1
_DEFAULT_PENALTY = 2.0


def grasp_from_covariance(
    covariance,
    n,
    *,
    score: str = "sem_bic",
    node_names: Sequence[str] | None = None,
    depth: int = _DEFAULT_DEPTH,
    uncovered_depth: int = _DEFAULT_UNCOVERED_DEPTH,
    nonsingular_depth: int = _DEFAULT_NONSINGULAR_DEPTH,
    penalty_discount: float = _DEFAULT_PENALTY,
    verbose: bool = False,
):
    """Run GRaSP on a covariance matrix and return a CPDAG.

    Parameters
    ----------
    covariance
        Square covariance or correlation matrix. Residual variances are
        Schur complements of this matrix.
    n
        Sample size used by the SEM-BIC penalty and likelihood. Must be an
        integer of at least 2.
    score
        Score name. Only ``"sem_bic"`` is implemented.
    node_names
        Optional node labels. Defaults to ``X1 … Xp``.
    depth
        Maximum depth of score-preserving covered tucks. ``-1`` removes the
        limit.
    uncovered_depth
        Deepest search level that may tuck an uncovered edge.
    nonsingular_depth
        Deepest search level that may tuck a non-singular edge.
    penalty_discount
        Multiplier ``c`` in the SEM-BIC penalty ``c k log n``. The default
        ``2`` matches the penalty used with GRaSP on linear Gaussian data.
    verbose
        If true, print each accepted score improvement.

    Returns
    -------
    GeneralGraph
        CPDAG of the selected DAG. ``graph.metadata`` stores the SEM-BIC
        score, the permutation, and the search parameters.

    Notes
    -----
    The search starts from the order of the matrix columns and does not
    shuffle candidates, so the same covariance always yields the same
    graph. GES is a different search and is not used here.

    References
    ----------
    Lam, W. Y., Andrews, B., and Ramsey, J. (2022). Greedy relaxations of
    the sparsest permutation algorithm. UAI.
    """
    covariance = _validate_covariance(covariance)
    n = _validate_sample_size(n)
    if score != "sem_bic":
        msg = 'score must be "sem_bic"'
        raise ValueError(msg)
    depth = _validate_depth(depth, "depth")
    uncovered_depth = _validate_depth(uncovered_depth, "uncovered_depth")
    nonsingular_depth = _validate_depth(nonsingular_depth, "nonsingular_depth")
    penalty_discount = _validate_penalty(penalty_discount)
    p = covariance.shape[0]
    names = (
        [f"X{i + 1}" for i in range(p)]
        if node_names is None
        else validate_node_names(node_names, p)
    )

    scorer = _SemBic(covariance, n, penalty_discount)
    state = _PermutationState(scorer)
    state.score_order(list(range(p)))
    _grasp_search(
        state,
        depth=_unbounded(depth),
        uncovered_depth=_unbounded(uncovered_depth),
        nonsingular_depth=_unbounded(nonsingular_depth),
        verbose=verbose,
    )

    dag = np.zeros((p, p), dtype=np.int8)
    for child, parents in state.parents.items():
        for parent in parents:
            dag[parent, child] = 1
    graph = cpdag_matrix_to_general_graph(dag_to_cpdag(dag), names)
    graph.graph_kind = "cpdag"
    graph.metadata = {
        "score": score,
        "grasp_score": float(state.total_score),
        "permutation": list(state.order),
        "n": n,
        "penalty_discount": penalty_discount,
        "depth": depth,
        "uncovered_depth": uncovered_depth,
        "nonsingular_depth": nonsingular_depth,
        "n_edges": int(sum(len(parents) for parents in state.parents.values())),
    }
    return graph


def _validate_covariance(covariance):
    matrix = np.asarray(covariance, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        msg = "covariance must be a nonempty square matrix"
        raise ValueError(msg)
    if not np.isfinite(matrix).all():
        msg = "covariance must contain only finite values"
        raise ValueError(msg)
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-10):
        msg = "covariance must be symmetric"
        raise ValueError(msg)
    matrix = 0.5 * (matrix + matrix.T)
    if np.any(np.diag(matrix) <= 0.0):
        msg = "covariance diagonal must be positive"
        raise ValueError(msg)
    return matrix


def _validate_sample_size(n) -> int:
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
        msg = "sample size n must be an integer of at least 2"
        raise ValueError(msg)
    n = int(n)
    if n < 2:
        msg = "sample size n must be an integer of at least 2"
        raise ValueError(msg)
    return n


def _validate_depth(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be an integer >= -1"
        raise ValueError(msg)
    value = int(value)
    if value < -1:
        msg = f"{name} must be an integer >= -1"
        raise ValueError(msg)
    return value


def _validate_penalty(penalty_discount) -> float:
    try:
        value = float(penalty_discount)
    except (TypeError, ValueError) as exc:
        msg = "penalty_discount must be a positive finite number"
        raise ValueError(msg) from exc
    if not math.isfinite(value) or value <= 0.0:
        msg = "penalty_discount must be a positive finite number"
        raise ValueError(msg)
    return value


def _unbounded(depth: int) -> float:
    return math.inf if depth < 0 else float(depth)


class _SemBic:
    """Chickering SEM-BIC local scores from a covariance matrix."""

    def __init__(self, covariance, n: int, penalty_discount: float):
        self.covariance = covariance
        self.n = n
        self.penalty_discount = penalty_discount
        self.log_n = math.log(n)
        self._cache: dict[tuple[int, frozenset[int]], float] = {}

    def local_score(self, child: int, parents: Sequence[int]) -> float:
        key = (child, frozenset(parents))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        sigma2 = self._residual_variance(child, parents)
        likelihood = -0.5 * self.n * (math.log(2.0 * math.pi * sigma2) + 1.0)
        score = 2.0 * likelihood - self.penalty_discount * len(parents) * self.log_n
        self._cache[key] = score
        return score

    def _residual_variance(self, child: int, parents: Sequence[int]) -> float:
        variance = float(self.covariance[child, child])
        if parents:
            index = list(parents)
            block = self.covariance[np.ix_(index, index)]
            cross = self.covariance[index, child]
            try:
                coef = np.linalg.solve(block, cross)
            except np.linalg.LinAlgError:
                coef = np.linalg.lstsq(block, cross, rcond=None)[0]
            variance -= float(cross @ coef)
        return max(variance, np.finfo(float).eps)


class _GrowShrinkNode:
    """One node of a grow-shrink tree for a single child."""

    def __init__(self, tree: _GrowShrinkTree, added: int | None, score: float):
        self.tree = tree
        self.added = added
        self.grow_score = score
        self.shrink_score = score
        self.branches: list[_GrowShrinkNode] | None = None
        self.removed: list[int] | None = None

    def grow(self, available: list[int], parents: list[int]) -> None:
        branches = []
        for candidate in available:
            parents.append(candidate)
            score = self.tree.scorer.local_score(self.tree.child, parents)
            parents.pop()
            if score > self.grow_score:
                branches.append(_GrowShrinkNode(self.tree, candidate, score))
        branches.sort(key=lambda node: node.grow_score, reverse=True)
        self.branches = branches

    def shrink(self, parents: list[int]) -> None:
        removed: list[int] = []
        while True:
            best = None
            for candidate in list(parents):
                parents.remove(candidate)
                score = self.tree.scorer.local_score(self.tree.child, parents)
                parents.append(candidate)
                if score > self.shrink_score:
                    self.shrink_score = score
                    best = candidate
            if best is None:
                break
            removed.append(best)
            parents.remove(best)
        self.removed = removed

    def trace(
        self, prefix: set[int], available: list[int], parents: list[int]
    ) -> float:
        if self.branches is None:
            self.grow(available, parents)
        assert self.branches is not None
        for branch in self.branches:
            added = branch.added
            assert added is not None
            available.remove(added)
            if added in prefix:
                parents.append(added)
                return branch.trace(prefix, available, parents)
        if self.removed is None:
            self.shrink(parents)
            return self.shrink_score
        for candidate in self.removed:
            parents.remove(candidate)
        return self.shrink_score


class _GrowShrinkTree:
    """Score-based grow-shrink parent selection for one node."""

    def __init__(self, child: int, scorer: _SemBic, p: int):
        self.child = child
        self.scorer = scorer
        self.p = p
        self.root = _GrowShrinkNode(self, None, scorer.local_score(child, []))

    def parents_for_prefix(self, prefix: Sequence[int]) -> tuple[list[int], float]:
        parents: list[int] = []
        available = [i for i in range(self.p) if i != self.child]
        score = self.root.trace(set(prefix), available, parents)
        return parents, score


class _PermutationState:
    """Current order, induced parents, and SEM-BIC score."""

    def __init__(self, scorer: _SemBic):
        self.scorer = scorer
        self.p = scorer.covariance.shape[0]
        self.trees = [_GrowShrinkTree(child, scorer, self.p) for child in range(self.p)]
        self.order: list[int] = []
        self.parents: dict[int, list[int]] = {i: [] for i in range(self.p)}
        self.local_scores: dict[int, float] = dict.fromkeys(range(self.p), 0.0)
        self.total_score = 0.0

    def snapshot(self):
        return (
            list(self.order),
            {node: list(parents) for node, parents in self.parents.items()},
            dict(self.local_scores),
            self.total_score,
        )

    def restore(self, snapshot) -> None:
        order, parents, local_scores, total = snapshot
        self.order = list(order)
        self.parents = {node: list(nodes) for node, nodes in parents.items()}
        self.local_scores = dict(local_scores)
        self.total_score = total

    def score_order(self, order: Sequence[int]) -> None:
        self.order = list(order)
        self._rescore_from(0)

    def _rescore_from(self, start: int) -> None:
        total = sum(self.local_scores[self.order[i]] for i in range(start))
        for position in range(start, len(self.order)):
            child = self.order[position]
            parents, score = self.trees[child].parents_for_prefix(self.order[:position])
            self.parents[child] = parents
            self.local_scores[child] = score
            total += score
        self.total_score = total

    def ancestors(self, node: int) -> set[int]:
        found = {node}
        stack = [node]
        while stack:
            current = stack.pop()
            for parent in self.parents[current]:
                if parent not in found:
                    found.add(parent)
                    stack.append(parent)
        return found

    def covered(self, parent: int, child: int) -> bool:
        return set(self.parents[parent]) == set(self.parents[child]) - {parent}

    def singular(self, parent: int, child: int) -> bool:
        children: dict[int, list[int]] = {node: [] for node in range(self.p)}
        for node, parents in self.parents.items():
            for source in parents:
                children[source].append(node)
        seen = set()
        stack = [node for node in children[parent] if node != child]
        while stack:
            current = stack.pop()
            if current == child:
                return False
            if current in seen:
                continue
            seen.add(current)
            stack.extend(children[current])
        return True

    def tuck(self, parent: int, child: int) -> None:
        parent_at = self.order.index(parent)
        child_at = self.order.index(child)
        if parent_at >= child_at:
            return
        ancestors = self.ancestors(child)
        moving = [
            node
            for node in self.order[parent_at + 1 : child_at + 1]
            if node in ancestors
        ]
        for node in moving:
            self.order.remove(node)
        for offset, node in enumerate(moving):
            self.order.insert(parent_at + offset, node)
        self._rescore_from(parent_at)


def _grasp_search(
    state: _PermutationState,
    *,
    depth: float,
    uncovered_depth: float,
    nonsingular_depth: float,
    verbose: bool,
) -> None:
    stages = (
        (depth, 0, 0),
        (depth, uncovered_depth, 0),
        (depth, uncovered_depth, nonsingular_depth),
    )
    for stage in stages:
        improved = True
        while improved:
            previous = state.total_score
            _grasp_dfs(
                state,
                previous,
                stage,
                current_depth=1,
                used_tucks=set(),
                history=set(),
                verbose=verbose,
            )
            improved = state.total_score > previous + _SCORE_TOLERANCE


def _grasp_dfs(
    state: _PermutationState,
    baseline: float,
    depths: tuple[float, float, float],
    current_depth: int,
    used_tucks: set[tuple[int, int]],
    history: set[frozenset[tuple[int, int]]],
    verbose: bool,
) -> bool:
    max_depth, uncovered_depth, nonsingular_depth = depths
    for child in list(state.order):
        for parent in sorted(state.parents[child]):
            covered = state.covered(parent, child)
            tuck = (parent, child)
            if covered and tuck in used_tucks:
                continue
            if current_depth > uncovered_depth and not covered:
                continue
            if current_depth > nonsingular_depth and not state.singular(parent, child):
                continue
            snapshot = state.snapshot()
            state.tuck(parent, child)
            score = state.total_score
            if score > baseline + _SCORE_TOLERANCE:
                if verbose:
                    print(
                        f"[GRaSP] tuck {parent}->{child}: "
                        f"score {baseline:.6f} -> {score:.6f}"
                    )
                return True
            if abs(score - baseline) <= _SCORE_TOLERANCE and current_depth < max_depth:
                used_tucks.add(tuck)
                key = frozenset(used_tucks)
                if current_depth > uncovered_depth:
                    if key not in history:
                        history.add(key)
                        if _grasp_dfs(
                            state,
                            baseline,
                            depths,
                            current_depth + 1,
                            used_tucks,
                            history,
                            verbose,
                        ):
                            return True
                elif _grasp_dfs(
                    state,
                    baseline,
                    depths,
                    current_depth + 1,
                    used_tucks,
                    history,
                    verbose,
                ):
                    return True
                used_tucks.remove(tuck)
                if state.total_score > baseline + _SCORE_TOLERANCE:
                    return True
            state.restore(snapshot)
    return False
