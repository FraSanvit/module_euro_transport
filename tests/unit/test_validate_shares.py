"""Unit tests for the share diagnostic: road allocation vs simple splits (MULTIYEAR_PLAN.md §6.10, H8d)."""

import numpy as np
import pandas as pd
import pytest
from validate_heavy_duty_shares import (
    best_version,
    gdp_table,
    misallocated,
    regional_table,
    shares,
    spread,
)


def regions():
    """Four NUTS-3 regions in two NUTS-2 regions."""
    return pd.DataFrame(
        {
            "reference": [40.0, 10.0, 30.0, 20.0],
            "model": [30.0, 20.0, 30.0, 20.0],
            "GDP": [10.0, 10.0, 10.0, 70.0],
        },
        index=["XX111", "XX112", "XX121", "XX122"],
    )


def test_shares_sum_to_one_per_level():
    """Shares per code prefix sum to one."""
    s = shares(regions(), 4)
    assert list(s.index) == ["XX11", "XX12"]
    assert s.sum().to_numpy() == pytest.approx(1.0)


def test_misallocated_share_at_each_level():
    """½ Σ |share - observed share|; errors inside a region cancel when summed to it."""
    m3 = misallocated(regions(), 5)
    assert m3["model"] == pytest.approx(0.10)  # 10% moved from XX111 to XX112
    assert m3["GDP"] == pytest.approx(0.50)
    m2 = misallocated(regions(), 4)
    assert m2["model"] == pytest.approx(0.0)
    assert m2["GDP"] == pytest.approx(0.30)


def test_spread_moves_values_between_nuts_versions_by_weight():
    """A region of one version is split over the regions of another by the cell weights."""
    src = np.array([[0, 0], [1, 1]])  # old: A (top row), B (bottom row)
    dst = np.array([[0, 1], [0, 1]])  # new: L (left column), R (right column)
    weight = np.array([[3.0, 1.0], [0.0, 0.0]])
    out = spread(
        pd.Series({"A": 8.0, "B": 2.0}),
        src,
        np.array(["A", "B"]),
        weight,
        dst,
        np.array(["L", "R"]),
    )
    assert out["L"] == pytest.approx(6.0 + 1.0)  # A by weight 3:1; B evenly (no weight)
    assert out["R"] == pytest.approx(2.0 + 1.0)


def test_gdp_from_user_file_or_nearest_eurostat_year():
    """The user file wins; Eurostat takes the year with most regions nearest to the target."""
    eurostat = pd.DataFrame({"geo": ["XX111", "XX112", "XX111", "XX112", "XX111", "XX1", "YY111"],
                             "TIME_PERIOD": [2018, 2018, 2021, 2021, 2019, 2019, 2019],
                             "OBS_VALUE": [1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 7.0]})  # fmt: skip
    values, source = gdp_table(
        eurostat, pd.DataFrame(columns=["region", "gdp", "source"]), "XX", 2019
    )
    assert source.endswith("2018")  # 2019 has one region only
    assert values.to_dict() == {"XX111": 1.0, "XX112": 2.0}
    user = pd.DataFrame({"region": ["XX111"], "gdp": [10.0], "source": ["own"]})
    values, source = gdp_table(eurostat, user, "XX", 2019)
    assert source == "own"
    assert values["XX111"] == 10.0


def test_regional_table_on_the_listed_classes():
    """Model vkm and road length summed per region over the listed classes only; codes cut to their common length."""
    roads = pd.DataFrame({"cls": [0, 1, 2, 0], "length_m": [10.0, 20.0, 30.0, 40.0]})
    vkm = np.array([1.0, 2.0, 4.0, 8.0])
    edge = np.array(["XX111", "XX111", "XX111", "XX121"])
    regions = pd.DataFrame({"region": ["XX111", "XX121"], "vkm": [5.0, 6.0], "source": "s",
                            "classes": "motorway;trunk"})  # fmt: skip
    t = regional_table(regions, roads, vkm, edge, ["motorway", "trunk", "primary"])
    assert t.loc["XX111"].to_dict() == {
        "reference": 5.0,
        "model": 3.0,
        "road length": 30.0,
    }
    assert t.loc["XX121", "model"] == 8.0
    whole = regional_table(
        regions.drop(columns="classes"),
        roads,
        vkm,
        edge,
        ["motorway", "trunk", "primary"],
    )
    assert whole.loc["XX111", "model"] == 7.0


def test_best_version_by_overlap():
    """The NUTS version sharing most codes."""
    versions = {
        "2016": np.array(["XX111", "XX112"]),
        "2021": np.array(["XX111", "XX113", "XX114"]),
    }
    assert best_version(pd.Index(["XX111", "XX112"]), versions) == "2016"
