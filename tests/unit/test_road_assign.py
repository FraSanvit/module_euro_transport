"""Unit tests for assigning ETISplus country segments to the road graph (MULTIYEAR_PLAN.md §6.10, H8d)."""

import numpy as np
import pandas as pd
import pytest
from _road_assign import assign, bridge_disconnected, crossing_node, expand_segments, home_components
from _road_legs import RoutingGraph

SPEED = [80.0, 60.0, 50.0, 42.0, 35.0]


def test_expand_segments_splits_trucks_over_starting_points():
    seg = pd.DataFrame({"a": [1], "b": [-7], "kind": ["int"], "trucks": [10.0]})
    ends = pd.DataFrame({"end": [1, 1, -7], "point": [0, 1, -1], "node": [3, 4, 9], "share": [0.25, 0.75, 1.0]})
    out = expand_segments(seg, ends)
    assert out["trucks"].tolist() == [2.5, 7.5] and out["na"].tolist() == [3, 4] and out["nb"].tolist() == [9, 9]


def test_assign_routes_dom_and_int_separately():
    edges = pd.DataFrame({"u": [0, 1], "v": [1, 2], "length_m": 1000.0, "cls": 0})
    graph = RoutingGraph(edges, 3, SPEED, contract=False)
    seg = pd.DataFrame({"na": [0, 0], "nb": [2, 1], "kind": ["dom", "int"], "trucks": [3.0, 5.0]})
    flows = assign(graph, seg)
    assert flows.tolist() == [[3.0, 5.0], [3.0, 0.0]]


def test_single_run_takes_the_fastest_route_whatever_sigma():
    """One run is unperturbed: noise drawn once would move every trip off an unlucky link."""
    # Two routes 0 -> 3: a long fast link (motorway 80 km/h, 0.25 h) or two primary links (0.3 h).
    edges = pd.DataFrame({"u": [0, 0, 1], "v": [3, 1, 3], "length_m": [20000.0, 7500.0, 7500.0], "cls": [0, 2, 2]})
    graph = RoutingGraph(edges, 4, SPEED, contract=False)
    seg = pd.DataFrame({"na": [0], "nb": [3], "kind": ["dom"], "trucks": [10.0]})
    for sigma in [0.0, 0.25, 2.0]:
        assert assign(graph, seg, runs=1, sigma=sigma)[:, 0].tolist() == [10.0, 0.0, 0.0]
    spread = assign(graph, seg, runs=20, sigma=2.0)[:, 0]
    assert 0 < spread[0] < 10.0  # several runs spread trips over both routes
    assert abs(spread[0] + spread[1] - 10.0) < 1e-9  # every trip on one of the two routes


def test_crossing_node_falls_back_to_the_port_without_a_connected_road():
    # Country = x < 10; strip junction at x = 20 exists but is not connected to the country.
    nodes = pd.DataFrame({"x": [5.0, 20.0], "y": [0.0, 0.0]})

    def inside(x, y):
        return x < 10

    def reach(x, y):
        return x < 50

    node, port = crossing_node((8.0, 0.0), (40.0, 0.0), inside, reach, nodes, np.array([1]), np.array([0]), np.array([True, False]))
    assert (node, port) == (0, True)
    node, port = crossing_node((8.0, 0.0), (40.0, 0.0), inside, reach, nodes, np.array([1]), np.array([0]), np.array([True, True]), snap_m=30.0)
    assert (node, port) == (1, False)


def test_home_components_marks_nodes_reachable_from_the_country():
    edges = pd.DataFrame({"u": [0, 2], "v": [1, 3], "length_m": 1000.0, "cls": 0})
    graph = RoutingGraph(edges, 4, SPEED, contract=False)
    assert home_components(graph, np.array([0])).tolist() == [True, True, False, False]
    assert np.allclose(graph.matrix.sum(), 2 * 2 * 1 / 80)
    pytest.importorskip("scipy")


def test_bridge_disconnected_routes_each_side_to_its_coast():
    # Mainland 0-1 (x = 0, 10) and island 2-3 (x = 30, 40); a trip from 0 to 3.
    edges = pd.DataFrame({"u": [0, 2], "v": [1, 3], "length_m": 10000.0, "cls": 0})
    nodes = pd.DataFrame({"x": [0.0, 10.0, 30.0, 40.0], "y": 0.0})
    graph = RoutingGraph(edges, 4, SPEED, contract=False)
    seg = pd.DataFrame({"na": [0, 0], "nb": [3, 1], "kind": ["dom", "dom"], "trucks": [4.0, 1.0]})
    out, share = bridge_disconnected(graph, seg, nodes)
    assert share == pytest.approx(0.8)
    legs = sorted(map(tuple, out[["na", "nb", "trucks"]].to_numpy().tolist()))
    assert legs == [(0, 1, 1.0), (0, 1, 4.0), (2, 3, 4.0)]  # 0 -> coast 1; island coast 2 -> 3
    flows = assign(graph, out)
    assert flows[:, 0].tolist() == [5.0, 4.0]
