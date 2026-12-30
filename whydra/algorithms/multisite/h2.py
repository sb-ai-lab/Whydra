"""H² (Heterogeneous Hybrid) multisite causal discovery."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ..score_based.grasp import grasp_from_covariance
from ._graph import co_observed, endpoint_to_graph
from ._validation import validate_multisite
from .c1 import C1_THRESHOLD, C1GraphBuilder
from .covariance import EMCovarianceEstimator

TAU = 0.6


def _is_directed(endpoint, source, target):
    return endpoint[source, target] == 1 and endpoint[target, source] == -1


def _is_undirected(endpoint, first, second):
    return endpoint[first, second] == -1 and endpoint[second, first] == -1


def _is_adjacent(endpoint, first, second):
    return endpoint[first, second] != 0 or endpoint[second, first] != 0


def _orient(endpoint, source, target):
    endpoint[source, target], endpoint[target, source] = 1, -1


def _meek_h2(endpoint, *, max_iter=50):
    """Apply the reference Meek R1-R3 closure to a partial graph."""
    endpoint = np.asarray(endpoint, dtype=int).copy()
    p = len(endpoint)
    for _ in range(max_iter):
        changed = False
        for x in range(p):
            for y in range(p):
                if x == y or not _is_undirected(endpoint, x, y):
                    continue
                r1 = any(
                    _is_directed(endpoint, z, x)
                    and not _is_adjacent(endpoint, z, y)
                    and z != y
                    for z in range(p)
                )
                r2 = any(
                    _is_directed(endpoint, x, z) and _is_directed(endpoint, z, y)
                    for z in range(p)
                )
                r3 = False
                if not (r1 or r2):
                    candidates = [
                        z
                        for z in range(p)
                        if z not in (x, y)
                        and _is_undirected(endpoint, x, z)
                        and _is_directed(endpoint, z, y)
                    ]
                    r3 = any(
                        not _is_adjacent(endpoint, a, b)
                        for index, a in enumerate(candidates)
                        for b in candidates[index + 1 :]
                    )
                if r1 or r2 or r3:
                    _orient(endpoint, x, y)
                    changed = True
        if not changed:
            break
    return endpoint


def tiers_station(variables, p: int):
    """Assign each variable to the first station where it is observed."""
    tiers = np.full(p, len(variables), dtype=int)
    for station, view in enumerate(variables):
        for node in view:
            tiers[node] = min(tiers[node], station)
    return tiers.tolist()


def never_share(tiers, co) -> float:
    """Return the fraction of never-pairs with known nonadjacent stages."""
    co = np.asarray(co, dtype=bool)
    tiers = np.asarray(tiers)
    first, second = np.nonzero(np.triu(~co, 1))
    if not len(first):
        return 0.0
    distant = (
        (tiers[first] >= 0)
        & (tiers[second] >= 0)
        & (np.abs(tiers[first] - tiers[second]) > 1)
    )
    return float(distant.mean())


def assemble_h2(
    c1_graph,
    co,
    tiers,
    kernel=None,
    *,
    mode="stage",
    tau=TAU,
    prune=True,
):
    """Select the graph basis, prune, orient by tiers, and apply Meek R1-R3."""
    if mode not in ("stage", "station"):
        msg = "mode must be 'stage' or 'station'"
        raise ValueError(msg)
    if not 0 <= tau <= 1:
        msg = "tau must be between 0 and 1"
        raise ValueError(msg)
    station = mode == "station"
    share = never_share(tiers, co)
    use_kernel = kernel is not None and prune and (station or share >= tau)
    endpoint = np.asarray(kernel if use_kernel else c1_graph, dtype=int).copy()
    tiers = np.asarray(tiers)
    p = len(endpoint)
    for i in range(p):
        for j in range(i + 1, p):
            if not _is_adjacent(endpoint, i, j):
                continue
            if tiers[i] < 0 or tiers[j] < 0:
                continue
            if prune and not co[i, j] and (station or abs(tiers[i] - tiers[j]) > 1):
                endpoint[i, j] = endpoint[j, i] = 0
            elif tiers[i] < tiers[j]:
                _orient(endpoint, i, j)
            elif tiers[j] < tiers[i]:
                _orient(endpoint, j, i)
    return _meek_h2(endpoint), ("GRaSP max-det" if use_kernel else "C1")


def _validate_stages(stages, p):
    if stages is None:
        msg = "stages are required for the ionc design"
        raise ValueError(msg)
    values = list(stages)
    if len(values) != p:
        msg = "stages must have one value per variable"
        raise ValueError(msg)
    if any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
        for value in values
    ):
        msg = "stages must contain integers greater than or equal to -1"
        raise ValueError(msg)
    values = [int(value) for value in values]
    if any(value < -1 for value in values):
        msg = "stages must contain integers greater than or equal to -1"
        raise ValueError(msg)
    return values


def _effective_sample_size(n_eff, datasets):
    if n_eff is None:
        return min(len(data) for data in datasets)
    if (
        isinstance(n_eff, (bool, np.bool_))
        or not isinstance(n_eff, Integral)
        or int(n_eff) < 2
    ):
        msg = "n_eff must be an integer of at least 2"
        raise ValueError(msg)
    return int(n_eff)


@dataclass(frozen=True)
class H2Search:
    """Configure and run experimental H² multisite causal discovery."""

    c1_classifier: object | None = None
    tau: float = TAU
    prune: bool = True
    seed: int = 0
    c1_threshold: float = C1_THRESHOLD
    em_max_iter: int = 200

    def run(
        self,
        datasets,
        variables,
        *,
        node_names=None,
        design="ionc",
        stages=None,
        n_eff=None,
    ):
        """Learn a partial graph from partially overlapping datasets."""
        if design not in ("ionc", "chain"):
            msg = "design must be 'ionc' or 'chain'"
            raise ValueError(msg)
        arrays, views, names = validate_multisite(datasets, variables, node_names)
        p = len(names)
        tiers = (
            _validate_stages(stages, p) if design == "ionc" else tiers_station(views, p)
        )
        effective_n = _effective_sample_size(n_eff, arrays)
        co = co_observed(views, p)
        share = never_share(tiers, co)
        use_kernel = self.prune and (design == "chain" or share >= self.tau)

        c1_n_pairs = 0
        c1_n_added = 0
        classifier_used = False
        grasp_score = None
        if use_kernel:
            correlation = EMCovarianceEstimator(
                method="maxdet", max_iter=self.em_max_iter
            ).estimate(arrays, views)
            kernel_graph = grasp_from_covariance(correlation, effective_n)
            from ...evaluation.graph_utils import get_adj_matrix

            kernel = get_adj_matrix(kernel_graph)
            grasp_score = kernel_graph.metadata["grasp_score"]
            c1 = np.zeros((p, p), dtype=int)
        else:
            c1_result = C1GraphBuilder(
                classifier=self.c1_classifier, threshold=self.c1_threshold
            ).build(arrays, views, seed=self.seed)
            co = c1_result.co
            c1 = c1_result.graph
            kernel = None
            c1_n_pairs = c1_result.n_pairs
            c1_n_added = c1_result.n_added
            classifier_used = c1_result.classifier_used

        endpoint, basis = assemble_h2(
            c1,
            co,
            tiers,
            kernel,
            mode="station" if design == "chain" else "stage",
            tau=self.tau,
            prune=self.prune,
        )
        graph = endpoint_to_graph(endpoint, names, graph_kind="pdag")
        graph.metadata = {
            "algorithm": "H2",
            "algorithm_name": "Heterogeneous Hybrid",
            "experimental": True,
            "design": design,
            "basis": basis,
            "co_observed": co.copy(),
            "tiers": list(tiers),
            "never_share": share,
            "tau": self.tau,
            "prune": bool(self.prune),
            "seed": self.seed,
            "n_eff": effective_n,
            "n_datasets": len(arrays),
            "c1_n_pairs": c1_n_pairs,
            "c1_n_added": c1_n_added,
            "c1_classifier_used": classifier_used,
            "grasp_score": grasp_score,
            "n_edges": len(graph.get_graph_edges()),
        }
        return graph


def h2_search(
    datasets,
    variables,
    *,
    node_names=None,
    design="ionc",
    stages=None,
    n_eff=None,
    c1_classifier=None,
    c1_threshold=C1_THRESHOLD,
    tau=TAU,
    prune=True,
    seed=0,
):
    """Run H² with an optional external C1 binary classifier.

    The classifier must implement ``predict_proba(X)`` with columns
    ``[P(no edge), P(edge)]``. Without it, a C1 fallback returns the bridge
    graph unchanged. GRaSP paths never construct or call the C1 classifier.
    """
    return H2Search(
        c1_classifier=c1_classifier,
        c1_threshold=c1_threshold,
        tau=tau,
        prune=prune,
        seed=seed,
    ).run(
        datasets,
        variables,
        node_names=node_names,
        design=design,
        stages=stages,
        n_eff=n_eff,
    )
