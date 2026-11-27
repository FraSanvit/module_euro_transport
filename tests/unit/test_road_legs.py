"""Unit tests for routing ETISplus legs on the road graph (MULTIYEAR_PLAN.md §6.10, H8c)."""

import numpy as np
import pandas as pd
import pytest
from _road_legs import RoutingGraph, cluster_points, nearest_nodes, route_tree, route_zone, tree_flows

SPEED = [80.0, 70.0, 60.0, 50.0, 40.0]


def test_routing_graph_keeps_the_fastest_parallel_edge():
    # Two edges 0-1: tertiary 1 km (1.5 min) and motorway 1.5 km (1.1 min): the motorway wins.
    edges = pd.DataFrame({"u": [0, 1], "v": [1, 0], "length_m": [1000.0, 1500.0], "cls": [4, 0]})
    graph = RoutingGraph(edges, 2, SPEED, contract=False)
    assert graph.edge_between(np.array([1]), np.array([0])).tolist() == [1]
    assert graph.matrix[0, 1] == pytest.approx(1.5 / 80)


def test_tree_flows_accumulate_towards_the_source():
    # Tree 0 -> 1 -> 2 and 1 -> 3; 2 trips end at node 2 and 1 at node 3.
    predecessors = np.array([-9999, 0, 1, 1])
    distance = np.array([0.0, 1.0, 2.0, 2.5])
    child, flow = tree_flows(predecessors, distance, np.array([0.0, 0.0, 2.0, 1.0]))
    assert dict(zip(child.tolist(), flow.tolist(), strict=True)) == {3: 1.0, 2: 2.0, 1: 3.0}


def test_route_zone_prefers_fast_roads_and_spreads_by_trips():
    # Source 0. Target 3 is reached via 0-1-3 (motorway 10 km + tertiary 1 km) or 0-2-3
    # (tertiary 6 + 6 km). Target 2 via 0-2 directly.
    edges = pd.DataFrame({
        "u": [0, 1, 0, 2], "v": [1, 3, 2, 3], "length_m": [10000.0, 1000.0, 6000.0, 6000.0], "cls": [0, 4, 4, 4],
    })  # fmt: skip
    graph = RoutingGraph(edges, 4, SPEED)
    edge, share, mean_km = route_zone(graph, edges, 0, np.array([3, 2]), np.array([1.0, 1.0]), limit_h=10)
    vkm = dict(zip(edge.tolist(), share.tolist(), strict=True))
    # 3: 10 km motorway (7.5 min) + 1 km (1.5 min) = 9 min < 12 km tertiary (18 min).
    assert set(vkm) == {0, 1, 2}
    assert vkm[0] == pytest.approx(10 / 17) and vkm[2] == pytest.approx(6 / 17)
    assert mean_km == pytest.approx(17 / 2)


def test_route_zone_without_reachable_targets_returns_nothing():
    edges = pd.DataFrame({"u": [0], "v": [1], "length_m": [1000.0], "cls": [0]})
    graph = RoutingGraph(edges, 3, SPEED)
    edge, share, mean_km = route_zone(graph, edges, 0, np.array([2]), np.array([1.0]), limit_h=10)
    assert len(edge) == 0 and np.isnan(mean_km)


def test_nearest_nodes_respects_candidates_and_distance():
    nodes = pd.DataFrame({"x": [0.0, 100.0, 1000.0], "y": [0.0, 0.0, 0.0]})
    node, near = nearest_nodes(np.array([[90.0, 0.0], [900.0, 0.0]]), nodes, np.array([0, 2]), max_m=95.0)
    assert node.tolist() == [0, 2] and near.tolist() == [True, False]  # 90 m and 100 m away


def test_contracted_graph_routes_like_the_full_graph():
    # Chain 0-1-2-3 (1 km each, tertiary) and a motorway 0-4-3 (2 x 2 km); target 3 from 0.
    # Motorway: 4 km / 80 = 3 min; chain: 3 km / 40 = 4.5 min. Side roads at 0, 2 and 3 make
    # them junctions, so 0-1-2 and 0-4-3 are merged into links.
    edges = pd.DataFrame({
        "u": [0, 1, 2, 0, 4, 2, 0, 3], "v": [1, 2, 3, 4, 3, 5, 6, 7],
        "length_m": [1000.0, 1000.0, 1000.0, 2000.0, 2000.0, 500.0, 500.0, 500.0], "cls": [4, 4, 4, 0, 0, 4, 4, 4],
    })  # fmt: skip
    full = RoutingGraph(edges, 8, SPEED, contract=False)
    small = RoutingGraph(edges, 8, SPEED, contract=True)
    assert small.matrix.nnz == full.matrix.nnz - 4  # two links fewer, both directions
    for g in (full, small):
        edge, trips, reached = route_tree(g, 0, np.array([3, 5]), np.array([2.0, 1.0]))
        got = dict(zip(edge.tolist(), trips.tolist(), strict=True))
        assert got == {3: 2.0, 4: 2.0, 0: 1.0, 1: 1.0, 5: 1.0} and reached == 3.0


def test_route_tree_routes_several_kinds_of_trips_at_once():
    edges = pd.DataFrame({"u": [0, 1, 1], "v": [1, 2, 3], "length_m": 1000.0, "cls": 0})
    graph = RoutingGraph(edges, 4, SPEED, contract=False)
    weight = np.array([[1.0, 0.0], [2.0, 5.0]])  # to nodes 2 and 3: kinds (dom, int)
    edge, trips, reached = route_tree(graph, 0, np.array([2, 3]), weight)
    got = {e: tuple(t) for e, t in zip(edge.tolist(), trips.tolist(), strict=True)}
    assert got == {0: (3.0, 5.0), 1: (1.0, 0.0), 2: (2.0, 5.0)} and reached == 8.0


def test_perturbed_graph_spreads_trips_over_near_equal_routes():
    # Two routes 0-1-3 and 0-2-3 of equal time: one shortest-path run uses one of them,
    # averaging perturbed runs uses both. The original graph is unchanged.
    edges = pd.DataFrame({"u": [0, 1, 0, 2], "v": [1, 3, 2, 3], "length_m": 1000.0, "cls": 0})
    graph = RoutingGraph(edges, 4, SPEED, contract=False)
    used = np.zeros(4)
    for seed in range(20):
        edge, trips, _ = route_tree(graph.perturbed(0.25, seed), 0, np.array([3]), np.array([1.0]))
        np.add.at(used, edge, trips)
    assert used[0] > 3 and used[2] > 3 and used.sum() == pytest.approx(40.0)
    assert graph.matrix[0, 1] == pytest.approx(1 / 80)


def test_cluster_points_separates_groups():
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [100.0, 0.0], [101.0, 0.0]])
    label = cluster_points(xy, np.ones(4), k=2)
    assert label[0] == label[1] and label[2] == label[3] and label[0] != label[2]
    assert cluster_points(xy[:1], np.ones(1), k=3).tolist() == [0]


def test_toll_penalty_moves_trips_to_the_free_road():
    # Toll motorway 0-1 (10 km, 7.5 min) vs free primary 0-2-1 (12 km at 60 km/h = 12 min).
    # A toll worth 0.5 min/km (5 min) keeps the motorway; 0.6 min/km (6 min) diverts the trip.
    edges = pd.DataFrame({
        "u": [0, 0, 2], "v": [1, 2, 1], "length_m": [10000.0, 6000.0, 6000.0], "cls": [0, 2, 2], "toll": [True, False, False],
    })  # fmt: skip
    for minutes, used in [(0.0, 0), (0.4, 0), (0.6, 1)]:
        graph = RoutingGraph(edges, 3, SPEED, contract=False, toll_h_per_km=minutes / 60)
        edge, _, _ = route_tree(graph, 0, np.array([1]), np.array([1.0]))
        assert (1 in edge.tolist()) == bool(used)
