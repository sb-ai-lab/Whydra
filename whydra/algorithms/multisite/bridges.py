"""PC-based bridge graphs for partially overlapping datasets."""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy import stats

from ._graph import (
    co_observed,
    local_pc_graphs,
    meek_close,
    reorient_from_vote,
    vote_graphs,
)
from ._validation import validate_multisite
from .covariance import EMCovarianceEstimator


def _orient_adjacency(adjacency, separating_sets):
    endpoint = np.where(adjacency, -1, 0).astype(int)
    for (x, y), separating in separating_sets.items():
        if x > y:
            continue
        for z in np.flatnonzero(adjacency[x] & adjacency[y]):
            if z not in separating:
                endpoint[x, z] = endpoint[y, z] = 1
    for i in range(len(endpoint)):
        for j in range(i + 1, len(endpoint)):
            if endpoint[i, j] == 1 and endpoint[j, i] == 1:
                endpoint[i, j] = endpoint[j, i] = -1
    return meek_close(endpoint)


def pc_from_correlation(
    correlation,
    sample_sizes,
    *,
    alpha=0.01,
    max_depth=3,
    co=None,
):
    """Run PC-stable with pairwise sample sizes on a correlation matrix."""
    correlation = np.asarray(correlation, dtype=float)
    p = correlation.shape[0]
    adjacency = ~np.eye(p, dtype=bool)
    separating_sets = {}

    def p_value(x, y, separating):
        indices = [x, y, *separating]
        precision = np.linalg.pinv(correlation[np.ix_(indices, indices)])
        r = np.clip(
            -precision[0, 1] / np.sqrt(precision[0, 0] * precision[1, 1]),
            -0.999999,
            0.999999,
        )
        z = (
            0.5
            * np.log((1 + r) / (1 - r))
            * np.sqrt(max(sample_sizes[x, y] - len(separating) - 3, 1))
        )
        return 2 * stats.norm.sf(abs(z))

    for depth in range(max_depth + 1):
        neighbors = [set(np.flatnonzero(adjacency[node])) for node in range(p)]
        removed = []
        for x in range(p):
            for y in range(x + 1, p):
                if not adjacency[x, y]:
                    continue
                found = False
                for base in (neighbors[x] - {y}, neighbors[y] - {x}):
                    if len(base) < depth:
                        continue
                    for separating in itertools.combinations(sorted(base), depth):
                        if p_value(x, y, separating) > alpha:
                            removed.append((x, y))
                            separating_sets[(x, y)] = separating_sets[(y, x)] = set(
                                separating
                            )
                            found = True
                            break
                    if found:
                        break
        for x, y in removed:
            adjacency[x, y] = adjacency[y, x] = False
    return _orient_adjacency(adjacency, separating_sets)


class _MultiCI:
    def __init__(self, datasets, variables):
        self.correlations = []
        self.sample_sizes = [len(data) for data in datasets]
        self.locations = [
            {node: i for i, node in enumerate(view)} for view in variables
        ]
        for data in datasets:
            standardized = (data - data.mean(axis=0)) / (data.std(axis=0) + 1e-12)
            self.correlations.append(
                np.atleast_2d(np.corrcoef(standardized, rowvar=False))
            )

    def p_value(self, x, y, separating):
        p_values = []
        for correlation, size, location in zip(
            self.correlations, self.sample_sizes, self.locations, strict=True
        ):
            family = {x, y, *separating}
            if not family <= location.keys():
                continue
            indices = [location[x], location[y]] + [
                location[node] for node in separating
            ]
            precision = np.linalg.pinv(correlation[np.ix_(indices, indices)])
            r = np.clip(
                -precision[0, 1] / np.sqrt(precision[0, 0] * precision[1, 1]),
                -0.999999,
                0.999999,
            )
            z = (
                0.5
                * np.log((1 + r) / (1 - r))
                * np.sqrt(max(size - len(separating) - 3, 1))
            )
            p_values.append(2 * stats.norm.sf(abs(z)))
        if not p_values:
            return None
        statistic = -2 * np.sum(np.log(np.clip(p_values, 1e-300, 1)))
        return float(stats.chi2.sf(statistic, 2 * len(p_values)))


def iod_lite(datasets, variables, *, alpha=0.01, max_depth=3):
    """Run the first-stage IOD-style PC search over observed views."""
    arrays, views, names = validate_multisite(datasets, variables)
    p = len(names)
    ci = _MultiCI(arrays, views)
    adjacency = co_observed(views, p)
    separating_sets = {}
    for depth in range(max_depth + 1):
        neighbors = [set(np.flatnonzero(adjacency[node])) for node in range(p)]
        removed = []
        for x in range(p):
            for y in range(x + 1, p):
                if not adjacency[x, y]:
                    continue
                found = False
                for base in (neighbors[x] - {y}, neighbors[y] - {x}):
                    if len(base) < depth:
                        continue
                    for separating in itertools.combinations(sorted(base), depth):
                        p_value = ci.p_value(x, y, separating)
                        if p_value is not None and p_value > alpha:
                            removed.append((x, y))
                            separating_sets[(x, y)] = separating_sets[(y, x)] = set(
                                separating
                            )
                            found = True
                            break
                    if found:
                        break
        for x, y in removed:
            adjacency[x, y] = adjacency[y, x] = False
    return _orient_adjacency(adjacency, separating_sets)


def normal_scores(datasets):
    """Transform each column to normal scores using average ranks."""
    transformed = []
    for data in datasets:
        ranks = np.apply_along_axis(stats.rankdata, 0, data)
        transformed.append(stats.norm.ppf(ranks / (len(data) + 1)))
    return transformed


def heterogeneous_variables(datasets, variables, *, tau=0.35, min_common=2):
    """Find variables whose neighbor correlations differ across sites."""
    arrays, views, names = validate_multisite(datasets, variables)
    p = len(names)
    correlations = []
    for data in arrays:
        standardized = (data - data.mean(axis=0)) / (data.std(axis=0) + 1e-12)
        correlations.append(np.atleast_2d(np.corrcoef(standardized, rowvar=False)))
    locations = [{node: i for i, node in enumerate(view)} for view in views]
    result = {}
    for node in range(p):
        sites = [k for k, location in enumerate(locations) if node in location]
        largest = 0.0
        for a in range(len(sites)):
            for b in range(a + 1, len(sites)):
                first, second = sites[a], sites[b]
                common = [
                    other
                    for other in views[first]
                    if other != node and other in locations[second]
                ]
                if len(common) < min_common:
                    continue
                r_first = np.array(
                    [
                        correlations[first][
                            locations[first][node], locations[first][other]
                        ]
                        for other in common
                    ]
                )
                r_second = np.array(
                    [
                        correlations[second][
                            locations[second][node], locations[second][other]
                        ]
                        for other in common
                    ]
                )
                largest = max(largest, float(np.max(np.abs(r_first - r_second))))
        if largest > tau:
            result[node] = largest
    return result


@dataclass(frozen=True)
class BridgeGraphResult:
    """Bridge graph and intermediate multisite observations."""

    co: np.ndarray
    normal_scores: list
    graph: np.ndarray


@dataclass(frozen=True)
class BridgeGraphBuilder:
    """Build an EM-glasso bridge with local-PC orientation votes."""

    lam: float = 0.01
    alpha: float = 0.01

    def build(self, datasets, variables):
        """Build a bridge graph from raw multisite arrays."""
        arrays, views, names = validate_multisite(datasets, variables)
        p = len(names)
        co = co_observed(views, p)
        vote = vote_graphs(
            local_pc_graphs(arrays, views, p, alpha=self.alpha), views, p
        )
        estimator = EMCovarianceEstimator(method="glasso", lam=self.lam)
        correlation = estimator.estimate(arrays, views)
        bridge = pc_from_correlation(
            correlation,
            estimator.sample_size_matrix(arrays, views),
            alpha=self.alpha,
            co=co,
        )
        graph = reorient_from_vote(bridge, vote)
        return BridgeGraphResult(co, normal_scores(arrays), graph)


def build_bridge_graph(datasets, variables):
    """Compatibility facade returning ``(co, normal_scores, bridge)``."""
    result = BridgeGraphBuilder().build(datasets, variables)
    return result.co, result.normal_scores, result.graph
