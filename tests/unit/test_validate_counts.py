"""Unit tests for comparing the road keys with user-provided traffic counts (MULTIYEAR_PLAN.md §6.10, H8d, step 6)."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point
from validate_heavy_duty_counts import (
    edge_refs,
    match_points,
    match_sections,
    metrics,
    normalise_ref,
    road_vkm_table,
)

CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary"]


def roads():
    """A motorway as two carriageways (y = 0 eastbound, y = 20 westbound), a primary road at y = 100."""
    return gpd.GeoDataFrame(
        {
            "cls": [0, 0, 2],
            "oneway": [1, 1, 0],
            "ref": ["A 1", "A 1", "B 7;B 9"],
            "toll": [True, True, False],
            "length_m": 1000.0,
        },
        geometry=[
            LineString([(0, 0), (1000, 0)]),
            LineString([(1000, 20), (0, 20)]),
            LineString([(0, 100), (1000, 100)]),
        ],
        crs="EPSG:3035",
    )


def test_normalise_ref_ignores_case_spaces_and_hyphens():
    """Road numbers compare without case, spaces and hyphens."""
    assert normalise_ref("a 1") == "A1"
    assert normalise_ref("N-II") == "NII"
    assert normalise_ref(None) == ""
    assert normalise_ref(np.nan) == ""
    assert edge_refs(pd.Series(["B 7;B 9", None])) == [{"B7", "B9"}, set()]


def test_point_adds_the_opposite_carriageway():
    """A point on a split road counts both carriageways."""
    r = roads()
    out = match_points(
        gpd.GeoSeries([Point(500, 5)]),
        pd.Series(["A1"]),
        r,
        edge_refs(r["ref"]),
        np.array([10.0, 30.0, 99.0]),
    )
    assert out.tolist() == [40.0]


def test_point_takes_the_road_with_its_number_and_misses_without_it():
    """A point takes only an edge carrying its road number."""
    r = roads()
    wanted = pd.Series(["B9", "A7"])
    out = match_points(
        gpd.GeoSeries([Point(500, 60), Point(500, 60)]),
        wanted,
        r,
        edge_refs(r["ref"]),
        np.array([10.0, 30.0, 99.0]),
    )
    assert out[0] == 99.0
    assert np.isnan(out[1])


def test_section_takes_the_vkm_inside_its_buffer():
    """A section takes the vkm of the edges inside its buffer."""
    r = roads()
    vkm = np.array(
        [365.0 * 1000, 365.0 * 3000, 0.0]
    )  # 1000 and 3000 trucks per day over 1 km
    section = gpd.GeoSeries(
        [LineString([(0, 10), (500, 10)])]
    )  # half of both carriageways
    out = match_sections(
        section, pd.Series(["A1"]), np.array([0.5]), r, edge_refs(r["ref"]), vkm
    )
    assert out[0] == pytest.approx(
        4000.0, rel=0.2
    )  # both directions; the buffer reaches a bit beyond the ends


def test_metrics_per_group_and_all():
    """Metrics per group and overall; unmatched counts are left out."""
    table = pd.DataFrame({"group": ["m", "m", "m", "p"], "count": [100.0, 200.0, 400.0, 10.0], "model": [100.0, 400.0, 400.0, np.nan],
                          "length_km": np.nan})  # fmt: skip
    m = metrics(table)
    assert m.loc["m", "matched"] == 3
    assert m.loc["m", "median"] == 1.0
    assert m.loc["m", "within_x1.5"] == pytest.approx(2 / 3)
    assert "p" not in m.index
    assert m.loc["all", "counts"] == 4


def test_road_vkm_by_classes_toll_or_count_sections():
    """Reference groups by classes, toll flag, or count sections."""
    r = roads()
    reference = pd.DataFrame({"group": ["motorway", "untolled", "sections"], "vkm": [1.0, 2.0, 3.0], "classes": ["motorway", "motorway;primary", None],
                              "toll": [None, "no", None], "source": "x"})  # fmt: skip
    table = pd.DataFrame(
        {
            "group": ["sections", "sections"],
            "model": [10.0, np.nan],
            "length_km": [2.0, 1.0],
        }
    )
    out = road_vkm_table(
        reference, r, CLASSES, np.array([5.0, 7.0, 11.0]), table
    ).set_index("group")
    assert out.loc["motorway", "model"] == 12.0
    assert out.loc["untolled", "model"] == 11.0
    assert out.loc["sections", "model"] == 10.0 * 2.0 * 365
    assert out["reference_share"].sum() == pytest.approx(1.0)
