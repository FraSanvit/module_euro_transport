"""Short-haul vkm on the road network: random walk and baseline (MULTIYEAR_PLAN.md §6.10, H8c).

Trucks are walkers on directed road edges. A walker starts at a node in proportion to the
node's mass (the area short-haul key moved to its nearest node) and takes a first edge in
proportion to the edge's class conductance `g`. After each edge e (u -> v) it stops with
probability 1 - exp(-length / mean_km), else it takes an edge f leaving v with probability
proportional to g[class f], times `bonus` if f has the class of e; the reverse of e only at
a dead end. Expected passes x solve x = s + P^T diag(1 - q) x; road vkm = x * length.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
import shapely
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree


def directed_edges(edges: pd.DataFrame) -> pd.DataFrame:
    """Directed edges (tail, head, length_m, cls, edge = undirected index, twin = reverse or -1)."""
    n = len(edges)
    fwd = edges["oneway"].to_numpy() >= 0
    bwd = edges["oneway"].to_numpy() <= 0
    u, v = edges["u"].to_numpy(), edges["v"].to_numpy()
    tail = np.concatenate([u[fwd], v[bwd]])
    head = np.concatenate([v[fwd], u[bwd]])
    edge = np.concatenate([np.flatnonzero(fwd), np.flatnonzero(bwd)])
    out = pd.DataFrame({
        "tail": tail, "head": head, "edge": edge,
        "length_m": edges["length_m"].to_numpy()[edge], "cls": edges["cls"].to_numpy()[edge],
    })  # fmt: skip
    twin = np.full(len(out), -1, dtype=np.int64)
    both = fwd & bwd
    pos_fwd = np.full(n, -1, dtype=np.int64)
    pos_fwd[np.flatnonzero(fwd)] = np.arange(fwd.sum())
    pos_bwd = np.full(n, -1, dtype=np.int64)
    pos_bwd[np.flatnonzero(bwd)] = fwd.sum() + np.arange(bwd.sum())
    twin[pos_fwd[both]] = pos_bwd[both]
    twin[pos_bwd[both]] = pos_fwd[both]
    out["twin"] = twin
    return out


def _out_edges(d: pd.DataFrame, n_nodes: int):
    """Directed edges sorted by tail and the offsets of each node's block."""
    order = np.argsort(d["tail"].to_numpy(), kind="stable")
    offset = np.zeros(n_nodes + 1, dtype=np.int64)
    np.add.at(offset, d["tail"].to_numpy() + 1, 1)
    return order, np.cumsum(offset)


def transition_matrix(
    d: pd.DataFrame, n_nodes: int, g: np.ndarray, bonus: float
) -> sp.csr_matrix:
    """Row-stochastic matrix P[e, f] of the next edge (rows of edges with no exit are zero)."""
    order, offset = _out_edges(d, n_nodes)
    head = d["head"].to_numpy()
    deg = offset[head + 1] - offset[head]
    e = np.repeat(np.arange(len(d)), deg)
    k = np.arange(deg.sum()) - np.repeat(np.cumsum(deg) - deg, deg)
    f = order[offset[head][e] + k]
    cls = d["cls"].to_numpy()
    w = g[cls[f]] * np.where(cls[f] == cls[e], bonus, 1.0)
    uturn = f == d["twin"].to_numpy()[e]
    w = np.where(uturn & (deg[e] > 1), 0.0, w)
    total = np.bincount(e, weights=w, minlength=len(d))
    p = w / total[e]
    return sp.csr_matrix((p, (e, f)), shape=(len(d), len(d)))


def start_vector(
    d: pd.DataFrame, n_nodes: int, mass: np.ndarray, g: np.ndarray
) -> np.ndarray:
    """Walkers entering each directed edge first: node mass split over its exits by conductance."""
    w = g[d["cls"].to_numpy()]
    total = np.bincount(d["tail"].to_numpy(), weights=w, minlength=n_nodes)
    tail = d["tail"].to_numpy()
    return mass[tail] * w / np.where(total[tail] > 0, total[tail], 1.0)


def expected_passes(
    P: sp.csr_matrix,
    s: np.ndarray,
    keep: np.ndarray,
    tol: float = 1e-6,
    max_iter: int = 10000,
) -> np.ndarray:
    """X = s + P^T (keep * x) by summing the series until the walkers left are below tol."""
    PT = P.T.tocsr()
    x = s.copy()
    y = s.copy()
    total = s.sum()
    for _ in range(max_iter):
        y = PT @ (keep * y)
        x += y
        if y.sum() <= tol * total:
            return x
    raise RuntimeError("random walk did not converge")


def walk_vkm(
    edges: pd.DataFrame,
    n_nodes: int,
    mass: np.ndarray,
    g,
    bonus: float,
    mean_km: float,
    tol: float = 1e-6,
) -> np.ndarray:
    """Relative vkm on each undirected edge (sums to the expected walk km of the walkers)."""
    g = np.asarray(g, dtype=float)
    d = directed_edges(edges)
    P = transition_matrix(d, n_nodes, g, bonus)
    keep = np.exp(-d["length_m"].to_numpy() / (1e3 * mean_km))
    keep = np.where(np.asarray(P.sum(axis=1)).ravel() > 0, keep, 0.0)
    x = expected_passes(P, start_vector(d, n_nodes, mass, g), keep, tol=tol)
    return np.bincount(
        d["edge"].to_numpy(),
        weights=x * d["length_m"].to_numpy() / 1e3,
        minlength=len(edges),
    )


def snap_mass(
    key: np.ndarray, transform, nodes: pd.DataFrame, exits: np.ndarray, snap_m: float
):
    """Move each cell's mass to the nearest node with an exit; cells farther than snap_m keep it.

    Returns the mass per node and the raster of the mass left on the area.
    """
    rows, cols = np.nonzero(key > 0)
    x = transform.c + transform.a * (cols + 0.5)
    y = transform.f + transform.e * (rows + 0.5)
    candidates = np.flatnonzero(exits)
    mass = np.zeros(len(nodes))
    left = np.zeros_like(key, dtype=float)
    if len(candidates) == 0:
        left[rows, cols] = key[rows, cols]
        return mass, left
    tree = cKDTree(
        np.column_stack(
            [nodes["x"].to_numpy()[candidates], nodes["y"].to_numpy()[candidates]]
        )
    )
    dist, idx = tree.query(np.column_stack([x, y]))
    near = dist <= snap_m
    np.add.at(mass, candidates[idx[near]], key[rows[near], cols[near]])
    left[rows[~near], cols[~near]] = key[rows[~near], cols[~near]]
    return mass, left


def baseline_vkm(
    edges, geometry_midpoints, key: np.ndarray, transform, g, mean_km: float
) -> np.ndarray:
    """Relative vkm: length x class conductance x area key smoothed by exp(-r / mean_km)."""
    res = abs(transform.a)
    radius = int(np.ceil(5 * mean_km * 1e3 / res))
    r = (
        np.hypot(
            *np.meshgrid(np.arange(-radius, radius + 1), np.arange(-radius, radius + 1))
        )
        * res
    )
    kernel = np.exp(-r / (mean_km * 1e3))
    potential = fftconvolve(key, kernel, mode="same")
    mx, my = geometry_midpoints
    col = np.clip(
        np.floor((mx - transform.c) / transform.a).astype(int), 0, key.shape[1] - 1
    )
    row = np.clip(
        np.floor((my - transform.f) / transform.e).astype(int), 0, key.shape[0] - 1
    )
    g = np.asarray(g, dtype=float)
    return (
        edges["length_m"].to_numpy()
        / 1e3
        * g[edges["cls"].to_numpy()]
        * np.maximum(potential[row, col], 0.0)
    )


def rasterise_lines(
    geometry, values: np.ndarray, transform, shape, max_piece: float
) -> np.ndarray:
    """Spread each line's value along it (by length) onto the grid; pieces at most max_piece long."""
    coords, index = shapely.get_coordinates(geometry, return_index=True)
    same = index[:-1] == index[1:]
    x0, y0 = coords[:-1, 0][same], coords[:-1, 1][same]
    x1, y1 = coords[1:, 0][same], coords[1:, 1][same]
    line = index[:-1][same]
    seg = np.hypot(x1 - x0, y1 - y0)
    total = np.bincount(line, weights=seg, minlength=len(values))
    seg_value = np.where(
        total[line] > 0,
        values[line] * seg / np.where(total[line] > 0, total[line], 1.0),
        0.0,
    )
    n = np.maximum(np.ceil(seg / max_piece).astype(int), 1)
    piece = np.repeat(np.arange(len(n)), n)
    t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[piece]
    px = x0[piece] + t * (x1 - x0)[piece]
    py = y0[piece] + t * (y1 - y0)[piece]
    col = np.floor((px - transform.c) / transform.a).astype(int)
    row = np.floor((py - transform.f) / transform.e).astype(int)
    inside = (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
    out = np.zeros(shape)
    np.add.at(out, (row[inside], col[inside]), (seg_value[piece] / n[piece])[inside])
    return out
