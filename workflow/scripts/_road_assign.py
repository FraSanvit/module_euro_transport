"""Assignment of ETISplus country segments to a country's road graph (MULTIYEAR_PLAN.md §6.10, H8d).

Zones start and end their trips at several points (clusters of their freight cells,
weighted by the short-haul key); a border crossing at a point on the ETISplus edge outside
the country (or, if no road there connects to the country, at the inside node: a port or a
border to a country without roads). Segments are routed between those points by fastest
path (`_road_legs.route_tree`).
"""

import numpy as np
import pandas as pd
from _road_legs import RoutingGraph, nearest_nodes, route_tree
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def expand_segments(segments: pd.DataFrame, endpoints: pd.DataFrame) -> pd.DataFrame:
    """Segments between starting points: trucks split by the share of each end's points.

    `segments`: a, b, kind, trucks. `endpoints`: end (zone or -node ID), point (ID, -1 for
    crossings), node (graph node), share (sums to 1 per end). Ends without points are dropped.
    """
    ea = endpoints.rename(columns={"end": "a", "point": "pa", "node": "na", "share": "sa"})
    eb = endpoints.rename(columns={"end": "b", "point": "pb", "node": "nb", "share": "sb"})
    out = segments.merge(ea, on="a").merge(eb, on="b")
    out["trucks"] = out["trucks"] * out["sa"] * out["sb"]
    return out[out["na"] != out["nb"]].drop(columns=["sa", "sb"]).reset_index(drop=True)


def home_components(graph: RoutingGraph, home_nodes: np.ndarray) -> np.ndarray:
    """Mask of graph nodes connected to at least one of the country's nodes."""
    _, label = connected_components(graph.matrix, directed=False)
    return np.isin(label, np.unique(label[home_nodes]))


def crossing_node(p_in, p_out, inside, reach, nodes, strip_junctions, home_junctions, connected, snap_m: float = 5000.0):
    """Graph node where a crossing edge's segment starts or ends, and whether it is a port/border.

    The edge runs from `p_in` (inside node) to `p_out`. `inside(x, y)` / `reach(x, y)` say
    whether points are in the country / on land within reach outside it. The farthest point
    within reach is snapped to a strip junction connected to the country; failing that, the
    inside node is snapped to a country junction (ferry, tunnel, border to no roads).
    """
    t = np.linspace(0.0, 1.0, 201)
    px, py = p_in[0] + t * (p_out[0] - p_in[0]), p_in[1] + t * (p_out[1] - p_in[1])
    ok = reach(px, py) & ~inside(px, py)
    candidates = strip_junctions[connected[strip_junctions]] if len(strip_junctions) else strip_junctions
    if ok.any() and len(candidates):
        j = np.flatnonzero(ok)[-1]
        node, near = nearest_nodes(np.array([[px[j], py[j]]]), nodes, candidates, snap_m)
        if near[0]:
            return int(node[0]), False
    return int(nearest_nodes(np.asarray(p_in, float)[None, :], nodes, home_junctions, np.inf)[0][0]), True


def bridge_disconnected(graph: RoutingGraph, segments: pd.DataFrame, nodes: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Split segments whose ends lie in disconnected parts of the network (islands, ferries).

    Each such segment becomes two legs with the same trucks: from each end to the junction of
    its own part nearest to the other end (a proxy for the port). Returns the segments and the
    share of trucks bridged.
    """
    _, label = connected_components(graph.matrix, directed=False)
    na, nb = segments["na"].to_numpy(), segments["nb"].to_numpy()
    cross = label[na] != label[nb]
    if not cross.any():
        return segments, 0.0
    xy = nodes[["x", "y"]].to_numpy(float)
    junctions = graph.junctions
    trees = {}

    def nearest_in(component, points):
        if component not in trees:
            members = junctions[label[junctions] == component]
            trees[component] = (members, cKDTree(xy[members]))
        members, tree = trees[component]
        return members[tree.query(points)[1]]

    c = segments[cross].reset_index(drop=True)
    port_a = np.empty(len(c), dtype=np.int64)
    port_b = np.empty(len(c), dtype=np.int64)
    for comp in np.unique(label[c["na"].to_numpy()]):
        m = label[c["na"].to_numpy()] == comp
        port_a[m] = nearest_in(comp, xy[c["nb"].to_numpy()[m]])
    for comp in np.unique(label[c["nb"].to_numpy()]):
        m = label[c["nb"].to_numpy()] == comp
        port_b[m] = nearest_in(comp, xy[c["na"].to_numpy()[m]])
    leg_a = c.assign(nb=port_a)
    leg_b = c.assign(na=port_b)
    legs = pd.concat([leg_a, leg_b], ignore_index=True)
    legs = legs[legs["na"] != legs["nb"]]
    share = c["trucks"].sum() / segments["trucks"].sum() if segments["trucks"].sum() > 0 else 0.0
    return pd.concat([segments[~cross], legs], ignore_index=True), share


def assign(graph: RoutingGraph, segments: pd.DataFrame, runs: int = 1, sigma: float = 0.0) -> np.ndarray:
    """Trucks on each graph edge, columns (dom, int), averaged over `runs` perturbed runs.

    A single run is unperturbed: one noise draw applied to every trip moves all of them off
    any long link that draws a high value (whole motorway stretches between interchanges).
    """
    flows = np.zeros((graph.n_edges, 2))
    for run in range(runs):
        g = graph if sigma <= 0 or runs <= 1 else graph.perturbed(sigma, run)
        for source, s in segments.groupby("na"):
            w = np.column_stack([np.where(s["kind"] == "dom", s["trucks"], 0.0), np.where(s["kind"] == "int", s["trucks"], 0.0)])
            edge, trips, _ = route_tree(g, int(source), s["nb"].to_numpy(), w)
            np.add.at(flows, edge, trips / runs)
    return flows
