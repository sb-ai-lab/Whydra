"""Endpoint-matrix primitives shared by multisite algorithms."""

import numpy as np


def co_observed(variables, p: int) -> np.ndarray:
    """Mark pairs observed together in at least one view."""
    co = np.zeros((p, p), dtype=bool)
    for view in variables:
        co[np.ix_(view, view)] = True
    np.fill_diagonal(co, False)
    return co


def endpoint_skeleton(endpoint) -> np.ndarray:
    """Return a symmetric Boolean adjacency matrix."""
    endpoint = np.asarray(endpoint)
    skeleton = (endpoint != 0) | (endpoint.T != 0)
    np.fill_diagonal(skeleton, False)
    return skeleton


def endpoint_to_graph(endpoint, node_names, *, graph_kind="pdag"):
    """Convert standard tail/arrow endpoint codes to ``GeneralGraph``."""
    from ...evaluation.graph_utils import adj_matrix_to_graph

    graph = adj_matrix_to_graph(np.asarray(endpoint, dtype=int), list(node_names))
    graph.graph_kind = graph_kind
    return graph


def embed_endpoint(local_endpoint, view, p: int) -> np.ndarray:
    """Embed a local endpoint matrix in the global variable space."""
    endpoint = np.zeros((p, p), dtype=int)
    endpoint[np.ix_(view, view)] = local_endpoint
    return endpoint


def local_pc_graphs(datasets, variables, p: int, *, alpha=0.01):
    """Run PC-stable independently on each observed view."""
    from ...evaluation.metrics import result_to_endpoint_matrix
    from .. import StandalonePCStable

    graphs = []
    for data, view in zip(datasets, variables, strict=True):
        if data.shape[1] == 1:
            local = np.zeros((1, 1), dtype=int)
        else:
            graph = StandalonePCStable(alpha=alpha, n_jobs=1).run(
                data, show_progress=False
            )
            local = result_to_endpoint_matrix(
                graph, [node.get_name() for node in graph.get_nodes()]
            )
        graphs.append(embed_endpoint(local, view, p))
    return graphs


def _endpoint_direction(endpoint) -> np.ndarray:
    p = endpoint.shape[0]
    direction = np.zeros((p, p), dtype=float)
    for i in range(p):
        for j in range(i + 1, p):
            at_j, at_i = endpoint[i, j], endpoint[j, i]
            if at_j == 0 and at_i == 0:
                continue
            if (at_j, at_i) == (1, -1):
                direction[i, j] = 1.0
            elif (at_j, at_i) == (-1, 1):
                direction[j, i] = 1.0
            elif at_j == 1 and at_i == 1:
                continue
            else:
                direction[i, j] = direction[j, i] = 0.5
    return direction


def _direction_endpoint(direction, adjacency, *, threshold=1e-9, margin=0.2):
    p = direction.shape[0]
    endpoint = np.zeros((p, p), dtype=int)
    for i in range(p):
        for j in range(i + 1, p):
            if adjacency[i, j] < threshold or adjacency[i, j] == 0:
                continue
            total = direction[i, j] + direction[j, i]
            difference = direction[i, j] - direction[j, i]
            if total > 0 and difference >= margin * total:
                endpoint[i, j], endpoint[j, i] = 1, -1
            elif total > 0 and -difference >= margin * total:
                endpoint[j, i], endpoint[i, j] = 1, -1
            else:
                endpoint[i, j] = endpoint[j, i] = -1
    return endpoint


def vote_graphs(endpoints, variables, p: int, *, threshold=0.5) -> np.ndarray:
    """Vote on adjacency and orientation among graphs with each pair observed."""
    counts = np.zeros((p, p), dtype=float)
    for view in variables:
        counts[np.ix_(view, view)] += 1
    np.fill_diagonal(counts, 0)
    denominator = np.maximum(counts, 1)
    hits = sum(endpoint_skeleton(ep).astype(float) for ep in endpoints)
    adjacency = ((counts > 0) & (hits / denominator >= threshold)).astype(float)
    direction = sum(_endpoint_direction(ep) for ep in endpoints) / denominator
    return _direction_endpoint(direction, adjacency, threshold=1e-9)


def meek_close(endpoint) -> np.ndarray:
    """Apply Whydra's Meek rules to a tail/arrow endpoint matrix."""
    from ..score_based.pdag import meek_rules

    endpoint = np.asarray(endpoint, dtype=int)
    p = endpoint.shape[0]
    pdag = np.zeros((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(i + 1, p):
            pair = (int(endpoint[i, j]), int(endpoint[j, i]))
            if pair == (0, 0):
                continue
            if pair == (-1, -1):
                pdag[i, j] = pdag[j, i] = 1
            elif pair == (1, -1):
                pdag[i, j] = 1
            elif pair == (-1, 1):
                pdag[j, i] = 1
            else:
                msg = "Meek closure requires consistent tail/arrow endpoint pairs"
                raise ValueError(msg)
    closed = meek_rules(pdag)
    result = np.zeros((p, p), dtype=int)
    for i in range(p):
        for j in range(i + 1, p):
            if closed[i, j] and closed[j, i]:
                result[i, j] = result[j, i] = -1
            elif closed[i, j]:
                result[i, j], result[j, i] = 1, -1
            elif closed[j, i]:
                result[j, i], result[i, j] = 1, -1
    return result


def reorient_from_vote(skeleton_endpoint, vote_endpoint, *, keep_own=True):
    """Transfer vote directions to a fixed skeleton and apply Meek closure."""
    skeleton_endpoint = np.asarray(skeleton_endpoint)
    vote_endpoint = np.asarray(vote_endpoint)
    p = skeleton_endpoint.shape[0]
    result = np.zeros((p, p), dtype=int)
    for i in range(p):
        for j in range(i + 1, p):
            if not endpoint_skeleton(skeleton_endpoint)[i, j]:
                continue
            vote_pair = (int(vote_endpoint[j, i]), int(vote_endpoint[i, j]))
            own_pair = (int(skeleton_endpoint[j, i]), int(skeleton_endpoint[i, j]))
            if vote_pair in ((-1, 1), (1, -1)):
                result[j, i], result[i, j] = vote_pair
            elif keep_own and own_pair in ((-1, 1), (1, -1)):
                result[j, i], result[i, j] = own_pair
            else:
                result[i, j] = result[j, i] = -1
    return meek_close(result)
