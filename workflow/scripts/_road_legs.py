"""Routing on the OSM road graph: ETISplus legs and routes (MULTIYEAR_PLAN.md §6.10, H8c).

Every ETISplus zone joins the E-road network at one node (02_NUTS-3-Regions
`Network_Node_ID`; 99.8% of the routes start or end there). Its legs, the driving between
that node and where loads start or end in the zone, are routed on OSM: fastest paths
(travel time by road class) from the node to the zone's cells, each cell weighted by the
short-haul key. The leg vkm of the zone (ETISplus distances) are spread along those paths
in proportion to the trips crossing each edge times its length.

For speed, runs of edges through nodes where exactly two links meet are merged into one
link before routing (sources and targets must be junction nodes); flows on a link are
given to every edge of its run.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree


class RoutingGraph:
    """Undirected graph of links (runs of road edges) weighted by travel time [h]."""

    def __init__(self, edges: pd.DataFrame, n_nodes: int, speed_kmh, contract: bool = True, toll_h_per_km: float = 0.0):
        self.n_edges = len(edges)
        speed = np.asarray(speed_kmh, dtype=float)[edges["cls"].to_numpy()]
        hours = edges["length_m"].to_numpy() / 1e3 / speed
        if toll_h_per_km > 0 and "toll" in edges:
            # Toll as time: toll per km / value of time, on edges with a general toll.
            hours = hours + edges["length_m"].to_numpy() / 1e3 * toll_h_per_km * edges["toll"].to_numpy(dtype=bool)
        u, v = edges["u"].to_numpy(), edges["v"].to_numpy()
        lo, hi = np.minimum(u, v), np.maximum(u, v)
        # Between two nodes keep the fastest edge (parallel edges, both carriageways).
        order = np.lexsort((hours, hi, lo))
        key = lo[order] * n_nodes + hi[order]
        first = np.r_[True, key[1:] != key[:-1]] & (lo[order] != hi[order])
        base = order[first]  # simple-graph edges (indices into `edges`)
        bu, bv, bh = lo[base], hi[base], hours[base]
        m = len(base)
        label = np.arange(m)
        if contract and m:
            ends = np.r_[bu, bv]
            owner = np.r_[np.arange(m), np.arange(m)]
            degree = np.bincount(ends, minlength=n_nodes)
            at2 = degree[ends] == 2
            o = np.lexsort((owner[at2], ends[at2]))
            e1, e2 = owner[at2][o][0::2], owner[at2][o][1::2]
            pairs = sp.coo_matrix((np.ones(len(e1)), (e1, e2)), shape=(m, m))
            _, label = connected_components(pairs, directed=False)
            inc = pd.DataFrame({"label": label[owner], "node": ends})
            once = inc.groupby(["label", "node"])["node"].transform("size").to_numpy() == 1
            n_ends = np.bincount(inc["label"].to_numpy()[once], minlength=label.max() + 1)
            label = np.where(n_ends[label] == 2, label, label.max() + 1 + np.arange(m))
            _, label = np.unique(label, return_inverse=True)
            inc["label"] = label[owner]
            once = inc.groupby(["label", "node"])["node"].transform("size").to_numpy() == 1
            end_nodes = inc[once].sort_values(["label", "node"])
            k = label.max() + 1
            lu = end_nodes.groupby("label")["node"].first().reindex(np.arange(k)).to_numpy()
            lv = end_nodes.groupby("label")["node"].last().reindex(np.arange(k)).to_numpy()
            lh = np.bincount(label, weights=bh, minlength=k)
        else:
            lu, lv, lh = bu, bv, bh
        # Parallel runs between the same junctions: keep the fastest.
        k = len(lh)
        lo2, hi2 = np.minimum(lu, lv).astype(np.int64), np.maximum(lu, lv).astype(np.int64)
        o2 = np.lexsort((lh, hi2, lo2))
        key2 = lo2[o2] * n_nodes + hi2[o2]
        keep = np.r_[True, key2[1:] != key2[:-1]] & (lo2[o2] != hi2[o2])
        self.links = o2[keep]
        self.keys = key2[keep]
        self.n_nodes = n_nodes
        # Members: the original edges of each kept link.
        member_link = label  # link of each simple-graph edge
        kept = np.zeros(k, bool)
        kept[self.links] = True
        mask = kept[member_link]
        sort = np.argsort(member_link[mask], kind="stable")
        self.member_edges = base[mask][sort]
        self.member_ptr = np.r_[0, np.cumsum(np.bincount(member_link[mask], minlength=k))]
        self._a, self._b, self._h = lo2[self.links], hi2[self.links], lh[self.links]
        self.matrix = self._matrix(self._h)
        self.junctions = np.unique(np.r_[self._a, self._b])

    def _matrix(self, hours: np.ndarray) -> sp.csr_matrix:
        a, b = self._a, self._b
        return sp.csr_matrix((np.r_[hours, hours], (np.r_[a, b], np.r_[b, a])), shape=(self.n_nodes, self.n_nodes))

    def perturbed(self, sigma: float, seed: int) -> "RoutingGraph":
        """Copy whose link times are multiplied by lognormal noise (median 1), the same both ways.

        Averaging flows over several perturbed copies spreads trips over near-equal routes
        (Burrell 1968) instead of putting all of them on the single fastest one.
        """
        noise = np.exp(np.random.default_rng(seed).normal(0.0, sigma, len(self._h)))
        other = object.__new__(RoutingGraph)
        other.__dict__.update(self.__dict__)
        other.matrix = self._matrix(self._h * noise)
        return other

    def link_between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Link of the fastest connection between adjacent junctions."""
        key = np.minimum(a, b) * self.n_nodes + np.maximum(a, b)
        return self.links[np.searchsorted(self.keys, key)]

    def expand(self, links: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Original edges of the links, each with its link's value."""
        start, stop = self.member_ptr[links], self.member_ptr[links + 1]
        count = stop - start
        idx = np.repeat(start, count) + np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        return self.member_edges[idx], np.repeat(values, count)

    def edge_between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Original edges between adjacent junctions (one per pair; uncontracted graphs only)."""
        edges, _ = self.expand(self.link_between(a, b), np.zeros(len(a)))
        return edges


def tree_flows(predecessors: np.ndarray, distance: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trips crossing each tree link when `weight` trips end at each node.

    `weight`: one column per kind of trip (n_nodes,) or (n_nodes, k). Nodes are processed
    from the farthest to the nearest, each passing its flow to its predecessor. Returns the
    child nodes and the flow on the link from their predecessor (same shape as `weight`).
    """
    w = np.asarray(weight, dtype=float)
    flat = w.ndim == 1
    w2 = w[:, None] if flat else w
    reached = np.flatnonzero(np.isfinite(distance) & (predecessors >= 0))
    order = reached[np.argsort(-distance[reached], kind="stable")]
    # Only nodes on a path to a target carry flow: walk up from the targets once.
    on_path = np.zeros(len(distance), bool)
    pred = predecessors
    frontier = np.flatnonzero((w2 > 0).any(axis=1) & np.isfinite(distance))
    while len(frontier):
        frontier = frontier[~on_path[frontier]]
        on_path[frontier] = True
        frontier = pred[frontier]
        frontier = frontier[frontier >= 0]
    order = order[on_path[order]]
    p = pred.tolist()
    cols = [w2[:, j].tolist() for j in range(w2.shape[1])]
    for n in order.tolist():
        parent = p[n]
        for col in cols:
            col[parent] += col[n]
    flow = np.column_stack([np.asarray(c)[order] for c in cols])
    keep = flow.sum(axis=1) > 0
    return order[keep], (flow[keep, 0] if flat else flow[keep])


def nearest_nodes(points_xy: np.ndarray, nodes: pd.DataFrame, candidates: np.ndarray, max_m: float):
    """Nearest candidate node of each point and whether it is within max_m."""
    tree = cKDTree(np.column_stack([nodes["x"].to_numpy()[candidates], nodes["y"].to_numpy()[candidates]]))
    dist, idx = tree.query(points_xy)
    return candidates[idx], dist <= max_m


def route_tree(graph: RoutingGraph, source: int, targets: np.ndarray, weight: np.ndarray, limit_h: float = np.inf):
    """Trips on each original edge when `weight` trips go from `source` to each target.

    `weight`: (n_targets,) or (n_targets, k) for k kinds of trips routed together.
    Returns (edge indices, trips, trips that reached their target).
    """
    distance, predecessors = dijkstra(graph.matrix, indices=source, return_predecessors=True, limit=limit_h)
    weight = np.asarray(weight, dtype=float)
    w = np.zeros((graph.n_nodes,) + weight.shape[1:])
    np.add.at(w, targets, weight)
    w[~np.isfinite(distance)] = 0.0
    w[source] = 0.0
    if w.sum() <= 0:
        return np.array([], dtype=int), np.zeros((0,) + weight.shape[1:]), 0.0
    child, flow = tree_flows(predecessors, distance, w)
    links = graph.link_between(predecessors[child], child)
    if flow.ndim == 1:
        edge, trips = graph.expand(links, flow)
    else:
        edge, first = graph.expand(links, flow[:, 0])
        trips = np.column_stack([first] + [graph.expand(links, flow[:, j])[1] for j in range(1, flow.shape[1])])
    return edge, trips, w.sum()


def route_zone(graph: RoutingGraph, edges: pd.DataFrame, source: int, targets: np.ndarray, weight: np.ndarray, limit_h: float):
    """Share of the zone's leg vkm on each edge, and the trip-weighted mean path length [km].

    `targets`: target nodes, `weight`: trips ending there. Targets not reached within
    limit_h are ignored. Returns (edge indices, vkm shares summing to 1) or empty arrays.
    """
    edge, trips, reached = route_tree(graph, source, targets, weight, limit_h)
    if len(edge) == 0:
        return edge, np.array([]), np.nan
    vkm = trips * edges["length_m"].to_numpy()[edge] / 1e3
    return edge, vkm / vkm.sum(), vkm.sum() / reached


def cluster_points(xy: np.ndarray, weight: np.ndarray, k: int, seed: int = 0, iterations: int = 20) -> np.ndarray:
    """Weighted k-means: cluster label of each point (k is capped at the number of points)."""
    k = min(k, len(xy))
    if k <= 1:
        return np.zeros(len(xy), dtype=int)
    rng = np.random.default_rng(seed)
    centres = xy[rng.choice(len(xy), size=k, replace=False, p=weight / weight.sum())]
    label = np.zeros(len(xy), dtype=int)
    for _ in range(iterations):
        label = np.argmin(((xy[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2), axis=1)
        for j in range(k):
            m = label == j
            if m.any() and weight[m].sum() > 0:
                centres[j] = np.average(xy[m], axis=0, weights=weight[m])
    return label
