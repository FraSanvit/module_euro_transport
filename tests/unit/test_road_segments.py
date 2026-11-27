"""Unit tests for cutting ETISplus routes into country parts (MULTIYEAR_PLAN.md §6.10, H8d)."""

import numpy as np
from _raster import grid_from_bounds
from _road_segments import country_parts, node_countries, orient

# Edges: 1 inside country 0; 2 crosses 0 (node 20) -> 1 (node 30); 3 inside 1;
# 4 crosses 1 (node 31) -> outside the scope (node 99); 5 crosses back outside (99) -> 1 (node 32).
CROSS = {2: (0, 20, 1, 30), 4: (1, 31, -1, 99), 5: (-1, 99, 1, 32), 6: (1, 33, -1, 98)}


def test_route_from_one_country_to_another():
    parts, skipped = country_parts([1, 2, 3], 100, 200, 0, 1, CROSS)
    assert parts == {0: [(100, -30)], 1: [(-20, 200)]} and skipped == 0


def test_transit_through_a_country():
    # Zones outside the scope; the route enters country 1 by edge 5 and leaves by edge 6.
    parts, _ = country_parts([5, 3, 6], 300, 400, -1, -1, CROSS)
    assert parts == {1: [(-99, -98)]}


def test_leaving_and_reentering_gives_two_parts():
    parts, _ = country_parts([2, 3, 4, 5, 3], 100, 200, 0, 1, CROSS)
    assert parts[1] == [(-20, -99), (-99, 200)] and parts[0] == [(100, -30)]


def test_inconsistent_crossings_are_skipped():
    parts, skipped = country_parts([3, 4], 200, 300, 1, 1, CROSS)  # leaves 1 but ends in 1 without re-entering
    assert parts == {} and skipped == 1


def test_orient_uses_the_zone_node_on_the_first_edge():
    edge_nodes = {7: (10, 11), 8: (11, 12)}
    assert orient([7, 8], 1, 2, {1: 10, 2: 12}, edge_nodes) == (1, 2)
    assert orient([8, 7], 1, 2, {1: 10, 2: 12}, edge_nodes) == (2, 1)
    assert orient([], 1, 2, {}, edge_nodes) == (1, 2)


def test_node_countries_reads_the_grid():
    transform, shape = grid_from_bounds((0, 0, 2, 1), 1)
    ids = np.array([[0, 5]])
    assert node_countries(np.array([[0.5, 0.5], [1.5, 0.5], [3.0, 0.5]]), ids, transform).tolist() == [0, 5, -1]
