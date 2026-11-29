"""Unit tests for the OSM road graph (MULTIYEAR_PLAN.md §6.10, H8c)."""

import numpy as np
import pandas as pd
import pytest
from _road_graph import (
    build_edges,
    is_blocked,
    keep_in_country,
    oneway_code,
    road_class,
    small_components,
    split_ways,
    strip_graph,
)

CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary"]


def test_road_class_maps_links_and_drops_other_roads():
    assert road_class("motorway", CLASSES) == 0
    assert road_class("primary_link", CLASSES) == 2
    assert road_class("residential", CLASSES) == -1
    assert road_class(None, CLASSES) == -1


@pytest.mark.parametrize(
    ("tags", "blocked"),
    [
        ({"highway": "primary"}, False),
        ({"hgv": "no"}, True),
        ({"access": "private"}, True),
        ({"access": "no", "hgv": "destination"}, False),
        ({"access": "destination"}, False),
        ({"hgv:conditional": "no @ (weight>7.5)"}, True),
        ({"hgv": "delivery", "hgv:conditional": "no @ (weight > 3.5 t)"}, True),
        ({"hgv:conditional": "no @ (weight>40)"}, False),  # bridge limit, not a transit ban
        ({"hgv:conditional": "no @ (Mo-Fr 07:00-19:00)"}, False),  # time-limited
        ({"hgv:conditional": "no @ (weight>7.5 AND Mo-Fr 07:00-19:00)"}, False),
        ({"hgv:conditional": "destination @ (weight>3.5); no @ (weight>12)"}, True),
    ],
)
def test_is_blocked(tags, blocked):
    assert is_blocked(tags) is blocked


@pytest.mark.parametrize(
    ("tags", "code"),
    [
        ({"highway": "primary"}, 0),
        ({"highway": "primary", "oneway": "yes"}, 1),
        ({"highway": "primary", "oneway": "-1"}, -1),
        ({"highway": "motorway"}, 1),
        ({"highway": "motorway", "oneway": "no"}, 0),
        ({"highway": "tertiary", "junction": "roundabout"}, 1),
    ],
)
def test_oneway_code(tags, code):
    assert oneway_code(tags) == code


def test_split_ways_cuts_at_shared_nodes_and_ends():
    # Way A: 1-2-3-4-5, way B: 3-6-7. Node 3 is shared: A splits into 1..3 and 3..5.
    node_ids = np.array([1, 2, 3, 4, 5, 3, 6, 7])
    start, end = split_ways(node_ids, np.array([0, 5]))
    assert list(zip(start.tolist(), end.tolist(), strict=True)) == [
        (0, 2),
        (2, 4),
        (5, 7),
    ]


def test_split_ways_handles_a_closed_loop():
    # Roundabout 1-2-3-1 touched by way 2-9: pieces 1..2, 2..1 (through 3), 2..9.
    node_ids = np.array([1, 2, 3, 1, 2, 9])
    start, end = split_ways(node_ids, np.array([0, 4]))
    assert list(zip(start.tolist(), end.tolist(), strict=True)) == [
        (0, 1),
        (1, 3),
        (4, 5),
    ]


def test_build_edges_lengths_nodes_and_attributes():
    node_ids = np.array([1, 2, 3, 3, 4])
    x = np.array([0.0, 3.0, 3.0, 3.0, 3.0])
    y = np.array([0.0, 0.0, 4.0, 4.0, 10.0])
    ways = pd.DataFrame({"cls": [0, 2], "oneway": [1, 0], "ref": ["A 1", ""]})
    edges, nodes, start, end = build_edges(node_ids, x, y, np.array([0, 3]), ways)
    assert edges["length_m"].tolist() == [7.0, 6.0]  # 3 + 4 along the polyline; 6
    assert edges["cls"].tolist() == [0, 2] and edges["ref"].tolist() == ["A 1", ""]
    assert nodes["osm_id"].tolist() == [1, 3, 4]  # node 2 is not a graph node
    assert nodes.loc[edges["v"], "osm_id"].tolist() == [3, 4]
    assert (start.tolist(), end.tolist()) == ([0, 3], [2, 4])


def test_keep_in_country_needs_both_ends():
    edges = pd.DataFrame({"u": [0, 1, 2], "v": [1, 2, 0]})
    assert keep_in_country(edges, np.array([5, 5, 7]), 5).tolist() == [
        True,
        False,
        False,
    ]


def test_small_components_flags_short_isolated_pieces():
    # Piece 0-1-2 (2 x 6 km) and an isolated 50 m edge 3-4.
    edges = pd.DataFrame(
        {"u": [0, 1, 3], "v": [1, 2, 4], "length_m": [6000.0, 6000.0, 50.0]}
    )
    assert small_components(edges, 5, min_km=10).tolist() == [False, False, True]
    assert small_components(edges, 5, min_km=20).tolist() == [True, True, True]


def test_split_ways_cuts_at_extra_nodes():
    # One way 1-2-3-4: cut at node 3 only when asked (e.g. a junction of the German graph).
    node_ids = np.array([1, 2, 3, 4])
    start, end = split_ways(node_ids, np.array([0]), extra_cuts=np.array([3, 99]))
    assert list(zip(start.tolist(), end.tolist(), strict=True)) == [(0, 2), (2, 3)]


def test_strip_graph_joins_border_roads_to_home_junctions():
    # Home: nodes 10-11-12 (osm ids). Neighbour extract: a road 12-20 crossing the border
    # (20 in the strip), 20-21 in the strip, 21-22 beyond the strip, and 10-11 (home again).
    home_nodes = pd.DataFrame({"osm_id": [10, 11, 12], "x": [0.0, 1.0, 2.0], "y": 0.0})
    home_edges = pd.DataFrame({"u": [0, 1], "v": [1, 2], "length_m": 1000.0, "cls": 0})
    nb_nodes = pd.DataFrame({"osm_id": [12, 20, 21, 22, 10, 11], "x": [2.0, 3.0, 4.0, 9.0, 0.0, 1.0], "y": 0.0})
    nb_edges = pd.DataFrame({"u": [0, 1, 2, 4], "v": [1, 2, 3, 5], "length_m": 500.0, "cls": 2, "toll": [False, True, False, False]})
    zone = np.array([1, 2, 2, 0, 1, 1])
    edges, nodes = strip_graph(home_edges, home_nodes, nb_edges, nb_nodes, zone)
    assert nodes["osm_id"].tolist() == [10, 11, 12, 20, 21] and nodes["zone"].tolist() == [1, 1, 1, 2, 2]
    assert edges["home_edge"].tolist() == [0, 1, -1, -1]  # 12-20 and 20-21 added; 21-22 and 10-11 not
    assert edges[["u", "v"]].to_numpy().tolist()[2:] == [[2, 3], [3, 4]]
    assert edges["toll"].tolist() == [False, False, False, True]
