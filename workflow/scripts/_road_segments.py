"""ETISplus routes cut into their parts inside each country (MULTIYEAR_PLAN.md §6.10, H8d).

A route is a list of E-road edges from one zone to another (stored in either direction).
For a country, its part(s) run between endpoints that are either a zone of the country or
the node outside the country of an edge crossing its border (encoded as -node ID). Each
part is later routed on the country's OSM graph + neighbour strip; ETISplus keeps the
demand (which zones, how many trucks) and the border crossings, OSM the roads used.
"""

from collections import defaultdict

import numpy as np


def country_parts(
    path: list[int],
    start: int,
    end: int,
    start_country: int,
    end_country: int,
    edge_countries: dict,
) -> tuple[dict, int]:
    """Endpoint pairs of the route inside each country, and the number of countries skipped.

    `start`/`end`: zone IDs at the first/last edge of `path` (already oriented);
    `edge_countries`: edge ID -> (country of node A, node A, country of node B, node B) for
    edges whose nodes lie in different countries (-1 = outside the scope). A country whose
    sequence of endpoints has odd length (inconsistent crossing data) is skipped.
    """
    points = defaultdict(list)
    if start_country >= 0:
        points[start_country].append(start)
    for e in path:
        crossing = edge_countries.get(e)
        if crossing is None:
            continue
        ca, na, cb, nb = crossing
        if ca >= 0:
            points[ca].append(-nb)
        if cb >= 0:
            points[cb].append(-na)
    if end_country >= 0:
        points[end_country].append(end)
    parts, skipped = {}, 0
    for country, pts in points.items():
        if len(pts) % 2:
            skipped += 1
            continue
        pairs = [(a, b) for a, b in zip(pts[0::2], pts[1::2], strict=True) if a != b]
        if pairs:
            parts[country] = pairs
    return parts, skipped


def orient(path: list[int], origin: int, destination: int, zone_node: dict, edge_nodes: dict) -> tuple[int, int]:
    """(start, end) zones of a path stored in either direction (start = zone at its first edge)."""
    if not path:
        return origin, destination
    first = edge_nodes.get(path[0], ())
    if zone_node.get(origin) in first or zone_node.get(destination) not in first:
        return origin, destination
    return destination, origin


def node_countries(node_xy: np.ndarray, country_ids: np.ndarray, transform) -> np.ndarray:
    """Country index of each node (grid cell of its position; -1 outside every country)."""
    col = np.floor((node_xy[:, 0] - transform.c) / transform.a).astype(int)
    row = np.floor((node_xy[:, 1] - transform.f) / transform.e).astype(int)
    inside = (row >= 0) & (row < country_ids.shape[0]) & (col >= 0) & (col < country_ids.shape[1])
    out = np.full(len(node_xy), -1)
    out[inside] = country_ids[row[inside], col[inside]]
    return out
