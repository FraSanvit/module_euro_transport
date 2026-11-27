"""Unit tests for the short-haul random walk on the road network (MULTIYEAR_PLAN.md §6.10, H8c)."""

import numpy as np
import pandas as pd
import pytest
from _raster import grid_from_bounds
from _road_walk import (
    directed_edges,
    rasterise_lines,
    snap_mass,
    transition_matrix,
    walk_vkm,
)
from shapely.geometry import LineString

G = np.array([1.0, 0.5, 0.3, 0.2, 0.1])


def chain(n, length_m=1000.0, cls=2, oneway=0):
    """Straight road of n edges between nodes 0..n."""
    return pd.DataFrame(
        {
            "u": np.arange(n),
            "v": np.arange(1, n + 1),
            "length_m": length_m,
            "cls": cls,
            "oneway": oneway,
        }
    )


def test_directed_edges_follow_oneway_codes():
    edges = pd.DataFrame(
        {
            "u": [0, 1, 2],
            "v": [1, 2, 3],
            "length_m": 1.0,
            "cls": 0,
            "oneway": [0, 1, -1],
        }
    )
    d = directed_edges(edges)
    assert sorted(zip(d["tail"], d["head"], strict=True)) == [
        (0, 1),
        (1, 0),
        (1, 2),
        (3, 2),
    ]
    twins = d.set_index(["tail", "head"])["twin"]
    assert d.loc[twins[(0, 1)], ["tail", "head"]].tolist() == [1, 0]
    assert twins[(1, 2)] == -1


def test_transition_matrix_forbids_uturns_except_at_dead_ends():
    d = directed_edges(chain(2))
    P = transition_matrix(d, 3, G, bonus=1.0).toarray()
    edge = {
        (int(t), int(h)): i
        for i, (t, h) in enumerate(zip(d["tail"], d["head"], strict=True))
    }
    assert P[edge[(0, 1)], edge[(1, 2)]] == 1.0  # straight on, no U-turn at node 1
    assert P[edge[(1, 2)], edge[(2, 1)]] == 1.0  # dead end at node 2: U-turn
    assert np.allclose(P.sum(axis=1), 1.0)


def test_walk_length_matches_the_stopping_rate():
    # Long road, walker in the middle: no dead end is reached, so km = len / (1 - exp(-len/mean)).
    mass = np.zeros(2001)
    mass[1000] = 1.0
    vkm = walk_vkm(chain(2000), 2001, mass, G, bonus=1.0, mean_km=10.0)
    assert vkm.sum() == pytest.approx(1.0 / (1 - np.exp(-0.1)), rel=1e-4)
    assert vkm[1000] == pytest.approx(vkm[999])  # symmetric


def test_walk_conserves_mass_scale():
    mass = np.zeros(201)
    mass[100] = 3.0
    one = walk_vkm(chain(200), 201, mass / 3, G, bonus=1.0, mean_km=5.0)
    three = walk_vkm(chain(200), 201, mass, G, bonus=1.0, mean_km=5.0)
    assert np.allclose(three, 3 * one)


def test_momentum_keeps_walkers_on_their_road():
    # Motorway 0-1-2 with a tertiary branch 1-3; a walker arriving on the motorway at node 1.
    edges = pd.DataFrame(
        {
            "u": [0, 1, 1],
            "v": [1, 2, 3],
            "length_m": 1000.0,
            "cls": [0, 0, 4],
            "oneway": 0,
        }
    )
    d = directed_edges(edges)
    edge = {
        (int(t), int(h)): i
        for i, (t, h) in enumerate(zip(d["tail"], d["head"], strict=True))
    }
    plain = transition_matrix(d, 4, G, bonus=1.0).toarray()[edge[(0, 1)]]
    sticky = transition_matrix(d, 4, G, bonus=5.0).toarray()[edge[(0, 1)]]
    assert plain[edge[(1, 2)]] == pytest.approx(1.0 / 1.1)  # conductance 1 vs 0.1
    assert sticky[edge[(1, 2)]] == pytest.approx(5.0 / 5.1)
    assert sticky[edge[(1, 0)]] == 0.0


def test_snap_mass_moves_cells_to_nodes_within_reach():
    transform, shape = grid_from_bounds((0, 0, 3000, 1000), 1000)
    key = np.array([[1.0, 2.0, 4.0]])
    nodes = pd.DataFrame({"x": [400.0, 1600.0], "y": [500.0, 500.0]})
    mass, left = snap_mass(key, transform, nodes, np.array([True, True]), snap_m=800.0)
    assert mass.tolist() == [1.0, 2.0] and left.tolist() == [
        [0.0, 0.0, 4.0]
    ]  # cell 3 is 900 m away
    mass, _ = snap_mass(key, transform, nodes, np.array([False, True]), snap_m=1200.0)
    assert mass.tolist() == [0.0, 7.0]  # node 0 has no exit: all cells go to node 1


def test_rasterise_lines_spreads_value_by_length():
    transform, shape = grid_from_bounds((0, 0, 3000, 1000), 1000)
    lines = [
        LineString([(0, 500), (2000, 500), (2000, 600)]),
        LineString([(2500, 100), (2500, 900)]),
    ]
    out = rasterise_lines(
        np.array(lines), np.array([21.0, 5.0]), transform, shape, max_piece=250.0
    )
    assert out.sum() == pytest.approx(26.0)
    assert out[0].tolist() == pytest.approx(
        [10.0, 10.0, 1.0 + 5.0]
    )  # the 100 m bend at x = 2000 is in the third cell
