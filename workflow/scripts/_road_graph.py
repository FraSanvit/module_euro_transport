"""Road graph from OSM ways for the short-haul network allocation (MULTIYEAR_PLAN.md §6.10, H8c).

Ways are split at every node shared with another way (and at their ends); each piece is an
edge between two graph nodes, with its length, road class, one-way code and road number.
"""

import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

ONEWAY_FORWARD = {"yes", "true", "1"}
ONEWAY_BACKWARD = {"-1", "reverse"}
ONEWAY_NO = {"no", "false", "0"}
BLOCKED = {"no", "private"}
HGV_ALLOWED = {"yes", "designated", "destination", "delivery", "permissive"}
HGV_BAN_MAX_T = 12.0  # conditional weight bans up to this limit close the way to long-haul trucks


def road_class(highway: str | None, classes: list[str]) -> int:
    """Index of the road class in `classes` (links count as their road); -1 if not kept."""
    if not highway:
        return -1
    base = highway.removesuffix("_link")
    return classes.index(base) if base in classes else -1


def weight_ban(conditional: str | None) -> float | None:
    """Lowest weight [t] above which an `hgv:conditional` value bans trucks at all times (None without such a ban).

    Only bare weight conditions count ("no @ (weight>7.5)"); bans limited in time or combined
    with other conditions are ignored.
    """
    if not conditional:
        return None
    limits = []
    for part in conditional.split(";"):
        value, _, cond = part.partition("@")
        m = re.fullmatch(r"\(?\s*weight\s*>\s*([\d.]+)\s*t?\s*\)?", cond.strip())
        if value.strip() == "no" and m:
            limits.append(float(m.group(1)))
    return min(limits) if limits else None


def is_blocked(tags: dict) -> bool:
    """True if heavy goods vehicles may not use the way.

    Closed: `hgv=no`; `access` no/private without an hgv exception; a permanent
    `hgv:conditional` ban above at most HGV_BAN_MAX_T (transit bans of 3.5-12 t, e.g. Lyon
    M6/M7); higher limits (bridges) are left open.
    """
    if tags.get("hgv") == "no":
        return True
    ban = weight_ban(tags.get("hgv:conditional"))
    if ban is not None and ban <= HGV_BAN_MAX_T:
        return True
    return tags.get("access") in BLOCKED and tags.get("hgv") not in HGV_ALLOWED


def oneway_code(tags: dict) -> int:
    """1 one-way along the way, -1 against it, 0 both ways (motorways and roundabouts one-way by default)."""
    value = tags.get("oneway")
    if value in ONEWAY_FORWARD:
        return 1
    if value in ONEWAY_BACKWARD:
        return -1
    if value in ONEWAY_NO:
        return 0
    if tags.get("highway") in {"motorway", "motorway_link"} or tags.get("junction") in {
        "roundabout",
        "circular",
    }:
        return 1
    return 0


def split_ways(
    node_ids: np.ndarray, way_start: np.ndarray, extra_cuts: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Start and end positions (in the flat node array) of the pieces between shared nodes.

    `node_ids` holds the nodes of all ways one after the other; `way_start` the position of
    each way's first node. A way is cut at its ends, at every node that occurs more than
    once in the whole array (junctions, and loops back onto itself), and at `extra_cuts`
    (node IDs, e.g. the junctions of another graph to connect to).
    """
    n = len(node_ids)
    way_of = np.zeros(n, dtype=np.int64)
    way_of[way_start[1:]] = 1
    way_of = np.cumsum(way_of)
    way_end = np.append(way_start[1:], n) - 1
    _, inverse, counts = np.unique(node_ids, return_inverse=True, return_counts=True)
    cut = counts[inverse] > 1
    if extra_cuts is not None:
        cut |= np.isin(node_ids, extra_cuts)
    cut[way_start] = True
    cut[way_end] = True
    pos = np.flatnonzero(cut)
    same_way = way_of[pos[:-1]] == way_of[pos[1:]]
    start, end = pos[:-1][same_way], pos[1:][same_way]
    keep = end > start
    return start[keep], end[keep]


def piece_lengths(
    x: np.ndarray,
    y: np.ndarray,
    way_start: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
) -> np.ndarray:
    """Length along the polyline of each piece [same unit as x, y]."""
    step = np.hypot(np.diff(x), np.diff(y))
    step[way_start[1:] - 1] = (
        0.0  # no step from one way's last node to the next way's first
    )
    cum = np.concatenate([[0.0], np.cumsum(step)])
    return cum[end] - cum[start]


def build_edges(
    node_ids: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    way_start: np.ndarray,
    ways: pd.DataFrame,
    extra_cuts: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Edges (u, v, length, way attributes) and graph nodes (x, y) from the flat way arrays.

    `ways` has one row per way (in order) with columns `cls`, `oneway`, `ref` (and optionally
    `toll`, general toll for all vehicles). Returns the
    edges, the nodes, and the start/end positions of each edge in the flat arrays (for its
    geometry).
    """
    start, end = split_ways(node_ids, way_start, extra_cuts)
    way_of = np.searchsorted(way_start, start, side="right") - 1
    ends = np.concatenate([node_ids[start], node_ids[end]])
    graph_ids, inverse = np.unique(ends, return_inverse=True)
    first = np.zeros(len(graph_ids), dtype=np.int64)
    first[inverse] = np.concatenate([start, end])
    edges = pd.DataFrame({
        "u": inverse[: len(start)],
        "v": inverse[len(start):],
        "length_m": piece_lengths(x, y, way_start, start, end),
        "cls": ways["cls"].to_numpy()[way_of],
        "oneway": ways["oneway"].to_numpy()[way_of],
        "ref": ways["ref"].to_numpy()[way_of],
        "toll": ways["toll"].to_numpy()[way_of] if "toll" in ways else False,
    })  # fmt: skip
    nodes = pd.DataFrame({"osm_id": graph_ids, "x": x[first], "y": y[first]})
    return edges, nodes, start, end


def keep_in_country(
    edges: pd.DataFrame, node_country: np.ndarray, country: int
) -> np.ndarray:
    """Mask of the edges with both ends in `country`."""
    return (node_country[edges["u"].to_numpy()] == country) & (
        node_country[edges["v"].to_numpy()] == country
    )


def small_components(edges: pd.DataFrame, n_nodes: int, min_km: float) -> np.ndarray:
    """Mask of the edges in connected pieces of the network with less than `min_km` of road.

    Isolated fragments (cut by the country border, roads on small islands, mapping gaps)
    would trap walkers bouncing between two dead ends.
    """
    u, v = edges["u"].to_numpy(), edges["v"].to_numpy()
    graph = sp.coo_matrix((np.ones(len(u)), (u, v)), shape=(n_nodes, n_nodes))
    _, label = connected_components(graph, directed=False)
    km = np.bincount(label[u], weights=edges["length_m"].to_numpy() / 1e3)
    return km[label[u]] < min_km


def strip_graph(
    home_edges: pd.DataFrame,
    home_nodes: pd.DataFrame,
    nb_edges: pd.DataFrame,
    nb_nodes: pd.DataFrame,
    nb_zone: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A country's graph joined with the roads of a strip of its neighbours.

    `home_edges`/`home_nodes`: the country's graph (nodes with `osm_id, x, y`).
    `nb_edges`/`nb_nodes`: edges built from the neighbours' ways, cut also at the home
    graph's nodes (`build_edges(..., extra_cuts=home osm ids)`), with `nb_zone` per
    neighbour node: 1 in the country, 2 in the strip, 0 elsewhere. Kept: neighbour edges
    with both ends in the country or the strip, not both in the country, and whose ends in
    the country are home graph nodes (so border roads join home junctions).
    Returns edges (u, v, length_m, cls, toll, home_edge = row in `home_edges` or -1) and
    nodes (osm_id, x, y, zone 1 home / 2 strip).
    """
    home_ids = home_nodes["osm_id"].to_numpy()
    is_home = np.isin(nb_nodes["osm_id"].to_numpy(), home_ids)
    u, v = nb_edges["u"].to_numpy(), nb_edges["v"].to_numpy()
    zu, zv = nb_zone[u], nb_zone[v]
    keep = (zu > 0) & (zv > 0) & ~((zu == 1) & (zv == 1)) & ((zu != 1) | is_home[u]) & ((zv != 1) | is_home[v])
    nb = nb_edges[keep]
    nb_ids = nb_nodes["osm_id"].to_numpy()
    strip_ids = np.setdiff1d(np.unique(nb_ids[np.r_[nb["u"].to_numpy(), nb["v"].to_numpy()]]), home_ids)
    all_ids = np.r_[home_ids, strip_ids]
    pos = pd.Series(np.arange(len(all_ids)), index=all_ids)
    xy = pd.concat([home_nodes[["osm_id", "x", "y"]], nb_nodes[["osm_id", "x", "y"]]]).drop_duplicates("osm_id").set_index("osm_id")
    nodes = xy.loc[all_ids].reset_index()
    nodes["zone"] = np.r_[np.ones(len(home_ids), int), np.full(len(strip_ids), 2)]

    def table(e, ids, home_edge):
        return pd.DataFrame({
            "u": pos[ids[e["u"].to_numpy()]].to_numpy(), "v": pos[ids[e["v"].to_numpy()]].to_numpy(),
            "length_m": e["length_m"].to_numpy(), "cls": e["cls"].to_numpy(),
            "toll": e["toll"].to_numpy(dtype=bool) if "toll" in e else np.zeros(len(e), bool), "home_edge": home_edge,
        })  # fmt: skip

    edges = pd.concat([table(home_edges, home_ids, np.arange(len(home_edges))), table(nb, nb_ids, -1)], ignore_index=True)
    return edges, nodes
