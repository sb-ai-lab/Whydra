"""C1 bridge completion with an optional external binary classifier.

A classifier can be supplied by the caller. Whydra does not ship trained
weights or make a network request to obtain them.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from ._graph import (
    co_observed,
    endpoint_skeleton,
    local_pc_graphs,
    vote_graphs,
)
from ._validation import validate_multisite
from .bridges import (
    BridgeGraphBuilder,
    heterogeneous_variables,
    iod_lite,
)
from .covariance import estimate_correlation

C1_THRESHOLD = 0.30
BASE_FEATURES = [
    "pc1",
    "bag",
    "freq",
    "cn",
    "het",
    "deg",
    "npn",
    "lr5",
    "lr10",
    "path2",
    "path2sum",
    "cn_iod",
]
H3_FEATURES = [
    "co",
    "nco",
    "absr",
    "pcmax",
    "pcmean",
    "vote",
    "iod",
    "votee",
    "p2c",
    "p2p",
    "cn_iod",
    "cn_vote",
    "cn_gl",
    "deg",
    "sim",
]
RANK_FEATURES = ["absr_r", "pcmax_r", "pcmean_r", "p2c_r", "p2p_r", "nonlin"]
CONTEXT_FEATURES = ["K", "share_co", "p", "logn"]
H12_FEATURES = H3_FEATURES + RANK_FEATURES + CONTEXT_FEATURES
MODEL_FEATURES = BASE_FEATURES + [f"h_{name}" for name in H12_FEATURES]
_LOG_BASE = {"pc1", "bag", "npn", "lr5", "lr10", "path2", "path2sum"}
_LOG_H12 = {
    "absr",
    "pcmax",
    "pcmean",
    "p2c",
    "p2p",
    "sim",
    "absr_r",
    "pcmax_r",
    "pcmean_r",
    "p2c_r",
    "p2p_r",
}


def _standardize(data):
    return (data - data.mean(axis=0)) / (data.std(axis=0) + 1e-12)


def _partial_correlation(correlation):
    precision = np.linalg.pinv(correlation)
    scale = np.sqrt(np.abs(np.diag(precision)))
    result = -precision / np.outer(scale, scale)
    np.fill_diagonal(result, 0.0)
    return result


def _pooled_correlation(datasets, variables):
    p = max(max(view) for view in variables) + 1
    weighted = np.zeros((p, p))
    weights = np.zeros((p, p))
    for data, view in zip(datasets, variables, strict=True):
        correlation = np.atleast_2d(np.corrcoef(_standardize(data), rowvar=False))
        weighted[np.ix_(view, view)] += len(data) * correlation
        weights[np.ix_(view, view)] += len(data)
    observed = weights > 0
    result = np.where(observed, weighted / np.maximum(weights, 1), 0.0)
    np.fill_diagonal(result, 1.0)
    return result, observed


def _lowrank_complete(correlation, observed, rank, *, max_iter=200):
    result = correlation.copy()
    for _ in range(max_iter):
        values, vectors = np.linalg.eigh(result)
        indices = np.argsort(-np.abs(values))[:rank]
        lowrank = (vectors[:, indices] * values[indices]) @ vectors[:, indices].T
        updated = np.where(observed, correlation, lowrank)
        if np.abs(updated - result).max() < 1e-6:
            result = updated
            break
        result = updated
    values, vectors = np.linalg.eigh(0.5 * (result + result.T))
    result = (vectors * np.maximum(values, 1e-3)) @ vectors.T
    scale = np.sqrt(np.diag(result))
    return result / np.outer(scale, scale)


def _glasso_embeddings(correlations, variables, p, *, alpha=0.05):
    from sklearn.covariance import graphical_lasso  # type: ignore[import-untyped]

    embeddings = []
    for correlation, view in zip(correlations, variables, strict=True):
        if correlation.shape[0] == 1:
            precision = np.linalg.pinv(correlation)
        else:
            for penalty in (alpha, 0.1, 0.2):
                try:
                    _, precision = graphical_lasso(
                        correlation, alpha=penalty, max_iter=200
                    )
                    break
                except (FloatingPointError, ValueError, np.linalg.LinAlgError):
                    precision = np.linalg.pinv(correlation)
        scale = np.sqrt(np.abs(np.diag(precision)))
        partial = -precision / np.outer(scale, scale)
        np.fill_diagonal(partial, 0.0)
        embedded = np.zeros((p, p))
        embedded[np.ix_(view, view)] = partial
        embeddings.append(embedded)
    return embeddings


def _profile_similarity(mean_correlation, co, *, min_common=3):
    p = len(co)
    result = np.zeros((p, p))
    for i in range(p):
        for j in range(i + 1, p):
            if co[i, j]:
                continue
            common = np.flatnonzero(co[i] & co[j])
            common = common[(common != i) & (common != j)]
            if len(common) < min_common:
                continue
            first, second = mean_correlation[i, common], mean_correlation[j, common]
            denominator = np.linalg.norm(first) * np.linalg.norm(second)
            if denominator > 0:
                result[i, j] = result[j, i] = abs(first @ second) / denominator
    return result


class _FeatureContext:
    def __init__(self, datasets, variables):
        self.datasets = datasets
        self.variables = variables
        self.standardized = [_standardize(data) for data in datasets]
        self.p = max(max(view) for view in variables) + 1
        self.co = co_observed(variables, self.p)
        self.counts = np.zeros((self.p, self.p))
        for view in variables:
            self.counts[np.ix_(view, view)] += 1
        np.fill_diagonal(self.counts, 0)
        self.local_graphs = local_pc_graphs(datasets, variables, self.p)
        self.vote_graph = vote_graphs(self.local_graphs, variables, self.p)
        self.iod_graph = iod_lite(datasets, variables)
        self.correlations = [
            np.atleast_2d(np.corrcoef(data, rowvar=False)) for data in self.standardized
        ]
        self._glasso = None

    def glasso(self):
        if self._glasso is None:
            self._glasso = _glasso_embeddings(self.correlations, self.variables, self.p)
        return self._glasso

    def mean_correlation(self):
        total = np.zeros((self.p, self.p))
        weights = np.zeros((self.p, self.p))
        for correlation, view in zip(self.correlations, self.variables, strict=True):
            total[np.ix_(view, view)] += correlation
            weights[np.ix_(view, view)] += 1
        return np.where(weights > 0, total / np.maximum(weights, 1), 0.0)

    def pair_features(self):
        glasso = self.glasso()
        pc_max = np.abs(np.stack(glasso)).max(axis=0)
        pc_mean = sum(np.abs(matrix) for matrix in glasso) / np.maximum(self.counts, 1)
        mean_correlation = np.abs(self.mean_correlation())
        vote_hits = sum(
            endpoint_skeleton(graph).astype(float) for graph in self.local_graphs
        ) / np.maximum(self.counts, 1)
        iod = endpoint_skeleton(self.iod_graph).astype(int)
        vote = endpoint_skeleton(self.vote_graph).astype(int)
        glasso_skeleton = (pc_max > 1e-6).astype(int)
        p2c = np.zeros((self.p, self.p))
        p2p = np.zeros((self.p, self.p))
        for node in range(self.p):
            p2c[node] = (mean_correlation[node][None, :] * mean_correlation).max(axis=1)
            p2p[node] = (pc_max[node][None, :] * pc_max).max(axis=1)
        i, j = np.triu_indices(self.p, 1)
        return pd.DataFrame(
            {
                "i": i,
                "j": j,
                "co": self.co[i, j].astype(int),
                "nco": self.counts[i, j],
                "absr": mean_correlation[i, j],
                "pcmax": pc_max[i, j],
                "pcmean": pc_mean[i, j],
                "vote": vote_hits[i, j],
                "iod": iod[i, j],
                "votee": vote[i, j],
                "p2c": p2c[i, j],
                "p2p": p2p[i, j],
                "cn_iod": (iod @ iod)[i, j],
                "cn_vote": (vote @ vote)[i, j],
                "cn_gl": (glasso_skeleton @ glasso_skeleton)[i, j],
                "deg": iod.sum(axis=1)[i] + iod.sum(axis=1)[j],
                "sim": _profile_similarity(self.mean_correlation(), self.co)[i, j],
            }
        )

    def rank_context(self):

        rank_correlations = []
        for data in self.standardized:
            ranks = np.apply_along_axis(stats.rankdata, 0, data)
            correlation = np.atleast_2d(np.corrcoef(ranks, rowvar=False))
            rank_correlations.append(correlation)
        rank_glasso = _glasso_embeddings(rank_correlations, self.variables, self.p)
        total = np.zeros((self.p, self.p))
        weights = np.zeros((self.p, self.p))
        for correlation, view in zip(rank_correlations, self.variables, strict=True):
            total[np.ix_(view, view)] += correlation
            weights[np.ix_(view, view)] += 1
        mean_rank = np.where(weights > 0, total / np.maximum(weights, 1), 0.0)
        return mean_rank, rank_glasso

    def pair_features2(self):
        frame = self.pair_features()
        mean_rank, rank_glasso = self.rank_context()
        absolute_rank = np.abs(mean_rank)
        rank_max = np.abs(np.stack(rank_glasso)).max(axis=0)
        rank_mean = sum(np.abs(matrix) for matrix in rank_glasso) / np.maximum(
            self.counts, 1
        )
        p2c = np.zeros((self.p, self.p))
        p2p = np.zeros((self.p, self.p))
        for node in range(self.p):
            p2c[node] = (absolute_rank[node][None, :] * absolute_rank).max(axis=1)
            p2p[node] = (rank_max[node][None, :] * rank_max).max(axis=1)
        i, j = frame.i.to_numpy(), frame.j.to_numpy()
        frame["absr_r"] = absolute_rank[i, j]
        frame["pcmax_r"] = rank_max[i, j]
        frame["pcmean_r"] = rank_mean[i, j]
        frame["p2c_r"] = p2c[i, j]
        frame["p2p_r"] = p2p[i, j]
        frame["nonlin"] = frame.absr_r - frame.absr
        upper = np.triu_indices(self.p, 1)
        frame["K"] = len(self.variables)
        frame["share_co"] = float(self.co[upper].mean())
        frame["p"] = self.p
        frame["logn"] = float(
            np.log(np.mean([len(data) for data in self.standardized]))
        )
        return frame


def _base_pair_features(datasets, variables, normal_scores, bridge, seed, context):
    p = context.p
    skeleton = endpoint_skeleton(bridge)
    initial = np.abs(
        _partial_correlation(
            estimate_correlation(datasets, variables, method="glasso", lam=0.02)
        )
    )
    initial = np.maximum(initial, initial.T)
    rng = np.random.default_rng(seed + 77)
    bootstrap_sum = np.zeros((p, p))
    frequency = np.zeros((p, p))
    valid_counts = np.zeros((p, p))
    for _ in range(10):
        bootstrapped = [
            data[rng.integers(0, len(data), len(data))] for data in datasets
        ]
        values = np.abs(
            _partial_correlation(
                estimate_correlation(bootstrapped, variables, method="glasso", lam=0.02)
            )
        )
        values = np.maximum(values, values.T)
        valid = np.isfinite(values)
        bootstrap_sum[valid] += values[valid]
        frequency[valid] += values[valid] > 0.005
        valid_counts[valid] += 1
    bag = np.divide(
        bootstrap_sum,
        valid_counts,
        out=np.full_like(bootstrap_sum, np.nan),
        where=valid_counts > 0,
    )
    frequency = np.divide(
        frequency,
        valid_counts,
        out=np.full_like(frequency, np.nan),
        where=valid_counts > 0,
    )
    heterogeneous = set(heterogeneous_variables(datasets, variables, tau=0.35))
    adjacency = skeleton.astype(int)
    common_neighbors = adjacency @ adjacency
    degrees = adjacency.sum(axis=1)
    rows = []
    for i in range(p):
        for j in range(i + 1, p):
            if context.co[i, j] or skeleton[i, j]:
                continue
            common = np.flatnonzero(skeleton[i] & skeleton[j])
            rows.append(
                {
                    "i": i,
                    "j": j,
                    "pc1": initial[i, j],
                    "bag": bag[i, j],
                    "freq": frequency[i, j],
                    "cn": int(common_neighbors[i, j]),
                    "het": int(any(node in heterogeneous for node in common)),
                    "deg": int(degrees[i] + degrees[j]),
                }
            )
    columns = ["i", "j", "pc1", "bag", "freq", "cn", "het", "deg"]
    frame = pd.DataFrame(rows, columns=columns)
    if frame.empty:
        return frame

    npn = np.abs(
        _partial_correlation(
            estimate_correlation(normal_scores, variables, method="glasso", lam=0.02)
        )
    )
    pooled, observed = _pooled_correlation(datasets, variables)
    lowrank5 = np.abs(_partial_correlation(_lowrank_complete(pooled, observed, 5)))
    lowrank10 = np.abs(
        _partial_correlation(_lowrank_complete(pooled, observed, min(10, p - 1)))
    )
    absolute = np.abs(pooled) * observed
    iod = endpoint_skeleton(context.iod_graph).astype(int)
    common_iod = iod @ iod
    i, j = frame.i.to_numpy(), frame.j.to_numpy()
    paths = absolute[i] * absolute[j]
    frame["npn"] = np.maximum(npn[i, j], npn[j, i])
    frame["lr5"] = lowrank5[i, j]
    frame["lr10"] = lowrank10[i, j]
    frame["path2"] = paths.max(axis=1)
    frame["path2sum"] = paths.sum(axis=1)
    frame["cn_iod"] = common_iod[i, j]
    frame["freq"] = np.round(frame.freq * 10) / 10
    return frame


def _c1_feature_frame(datasets, variables, normal_scores, bridge, seed):
    p = bridge.shape[0]
    co = co_observed(variables, p)
    skeleton = endpoint_skeleton(bridge)
    upper = np.triu_indices(p, 1)
    if not np.any(~co[upper] & ~skeleton[upper]):
        return pd.DataFrame()
    context = _FeatureContext(datasets, variables)
    frame = _base_pair_features(
        datasets, variables, normal_scores, bridge, seed, context
    )
    if frame.empty:
        return frame
    extra = context.pair_features2()
    extra = extra[["i", "j", *H12_FEATURES]].copy()
    extra.columns = ["i", "j", *[f"h_{name}" for name in H12_FEATURES]]
    return frame.merge(extra, on=["i", "j"], how="left", validate="one_to_one")


def _model_matrix(frame):
    base = frame[BASE_FEATURES].astype(float).copy()
    for name in _LOG_BASE:
        base[name] = np.log10(base[name] + 1e-5)
    base["cn"] = np.log1p(base.cn)
    base["cn_iod"] = np.log1p(base.cn_iod)
    columns = [base.to_numpy()]
    for name in H12_FEATURES:
        values = frame[f"h_{name}"].astype(float).to_numpy()
        if name in _LOG_H12:
            values = np.log10(values + 1e-5)
        columns.append(values[:, None])
    return np.column_stack(columns)


@dataclass(frozen=True)
class C1Result:
    """C1 graph construction result."""

    co: np.ndarray
    bridge: np.ndarray
    graph: np.ndarray
    features: pd.DataFrame
    probabilities: np.ndarray | None
    classifier_used: bool
    n_pairs: int
    threshold: float = C1_THRESHOLD

    @property
    def n_added(self):
        """Return the number of classifier-added edges."""
        if self.probabilities is None:
            return 0
        return int((self.probabilities >= self.threshold).sum())


@dataclass(frozen=True)
class C1GraphBuilder:
    """Build a bridge graph and optionally complete it with a classifier.

    The classifier must implement ``predict_proba(X)`` and return one row
    ``[P(no edge), P(edge)]`` per candidate pair. Its input has 37 columns in
    ``MODEL_FEATURES`` order. Without a classifier no pair features are
    computed and the bridge graph is returned unchanged.
    """

    classifier: object | None = None
    threshold: float = C1_THRESHOLD
    bridge_builder: BridgeGraphBuilder = field(default_factory=BridgeGraphBuilder)

    def build(self, datasets, variables, *, seed=0):
        """Build a C1 result from raw multisite arrays."""
        arrays, views, _ = validate_multisite(datasets, variables)
        bridge_result = self.bridge_builder.build(arrays, views)
        upper = np.triu_indices(len(bridge_result.graph), 1)
        n_pairs = int(
            np.count_nonzero(
                ~bridge_result.co[upper]
                & ~endpoint_skeleton(bridge_result.graph)[upper]
            )
        )
        if self.classifier is None:
            return C1Result(
                bridge_result.co,
                bridge_result.graph,
                bridge_result.graph.copy(),
                pd.DataFrame(),
                None,
                False,
                n_pairs,
                self.threshold,
            )
        features = _c1_feature_frame(
            arrays,
            views,
            bridge_result.normal_scores,
            bridge_result.graph,
            seed,
        )
        graph = bridge_result.graph.copy()
        if features.empty:
            probabilities = np.zeros(0)
        else:
            probabilities = self._predict(features)
            selected = probabilities >= self.threshold
            for i, j in zip(
                features.i.to_numpy()[selected],
                features.j.to_numpy()[selected],
                strict=True,
            ):
                graph[i, j] = graph[j, i] = -1
        return C1Result(
            bridge_result.co,
            bridge_result.graph,
            graph,
            features,
            probabilities,
            True,
            n_pairs,
            self.threshold,
        )

    def _predict(self, features):
        predict_proba = getattr(self.classifier, "predict_proba", None)
        if not callable(predict_proba):
            msg = "C1 classifier must implement predict_proba(X)"
            raise TypeError(msg)
        matrix = _model_matrix(features)
        if not np.isfinite(matrix).all():
            msg = "C1 classifier features must be finite"
            raise ValueError(msg)
        probabilities = np.asarray(predict_proba(matrix), dtype=float)
        if probabilities.shape != (len(features), 2):
            msg = "C1 classifier predict_proba must return an (n_samples, 2) array"
            raise ValueError(msg)
        if (
            not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or np.any(probabilities > 1)
        ):
            msg = "C1 classifier probabilities must be finite and between 0 and 1"
            raise ValueError(msg)
        return probabilities[:, 1]


def build_c1_graph(datasets, variables, *, seed=0, classifier=None):
    """Compatibility facade returning the former tuple-based result."""
    result = C1GraphBuilder(classifier=classifier).build(datasets, variables, seed=seed)
    diagnostics = {
        "n_pairs": result.n_pairs,
        "n_added": result.n_added,
        "threshold": result.threshold,
        "probabilities": result.probabilities,
        "features": result.features,
        "classifier_used": result.classifier_used,
    }
    return result.co, result.bridge, result.graph, diagnostics
