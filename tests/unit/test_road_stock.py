"""Unit tests for the road vehicle stock and its plausibility flags (MULTIYEAR_PLAN.md §6.12)."""

import numpy as np
import pandas as pd
import pytest
from _road_stock import (
    age_factors,
    eurostat_stock,
    extend_from,
    fill_second_part,
    flag,
    indicators,
    jumps,
    old_shares,
    robust_outliers,
)

BOUNDS = {"heavy_duty": [10, 150], "light_duty": [5, 50], "passenger_car": [5, 30], "bus": [15, 120], "motorcycle": [0.5, 10]}
CHECKS = {"robust_z": 4.0, "vkm_per_vehicle_1000": BOUNDS, "jump": 0.25, "source_ratio": [0.67, 1.5]}


def test_eurostat_stock_segments():
    tables = {
        "lorroa": pd.DataFrame({"geo": ["DE", "DE", "DE", "RS", "XX"], "vehicle": ["LOR_GT3P5", "TRC", "VG_LE3P5", "LOR_GT3P5", "LOR_GT3P5"],
                                "year": 2019, "value": [500.0, 200.0, 3000.0, 30.0, 1.0]}),
        "carmot": pd.DataFrame({"geo": ["DE", "RS"], "year": 2019, "value": [48000.0, 2000.0]}),
        "busveh": pd.DataFrame({"geo": ["DE"], "year": 2019, "value": [80.0]}),
        "mopeds": pd.DataFrame({"geo": ["DE", "RS"], "vehicle": ["MOTO", "MOTO"], "year": 2019, "value": [4500.0, 40.0]}),
    }  # fmt: skip
    out = eurostat_stock(tables, {"DEU": "DE", "SRB": "RS"}).set_index(["vehicle_category", "country_id"])
    assert out.loc[("heavy_duty", "DEU"), "stock"] == 700.0
    assert out.loc[("heavy_duty", "SRB"), "stock"] == 30.0
    assert np.isnan(out.loc[("heavy_duty", "SRB"), "second"])
    assert out.loc[("light_duty", "DEU"), "stock"] == 3000.0
    assert out.loc[("motorcycle", "DEU"), "stock"] == 4500.0  # no mopeds: main part alone
    assert ("bus", "SRB") not in out.index
    assert "XX" not in out.index.get_level_values("country_id")  # not a configured country


def test_robust_outliers_per_group():
    values = pd.Series([10.0, 11.0, 9.0, 10.5, 9.5, 100.0, 10.0, 0.0])
    groups = pd.Series(["a"] * 6 + ["b", "b"])
    out = robust_outliers(values, groups, 4.0)
    assert out.tolist() == [False] * 5 + [True, False, False]  # zero and single-MAD groups never flagged


def test_jumps_per_segment_and_consecutive_years():
    stock = pd.DataFrame({
        "vehicle_category": ["bus"] * 4 + ["motorcycle"],
        "country_id": "A", "year": [2013, 2014, 2016, 2017, 2018],
        "stock": [100.0, 130.0, 200.0, 210.0, 1000.0],
    })  # fmt: skip
    assert jumps(stock, 0.25).tolist() == [False, True, False, False, False]


def test_flags_letters():
    countries = list("ABCDEF")
    stock = pd.DataFrame({
        "country_id": countries, "year": 2019, "vehicle_category": "heavy_duty",
        "main": 100.0, "second": [50.0] * 5 + [np.nan],
    })  # fmt: skip
    stock["stock"] = stock["main"] + stock["second"].fillna(0)
    cars_row = stock.assign(vehicle_category="passenger_car", main=5e4, second=np.nan, stock=5e4)
    stock = pd.concat([stock, cars_row], ignore_index=True)
    population = pd.DataFrame({"country_id": countries, "year": 2019, "population": 1e5})
    cars = pd.DataFrame({"country_id": countries, "year": 2019, "cars": 5e4})
    vkm = pd.DataFrame({"country_id": countries, "year": 2019, "vehicle_category": "heavy_duty", "vkm": [150.0 * 5e4] * 5 + [1e5]})
    jrc = pd.DataFrame({"country_id": countries, "year": 2019, "vehicle_category": "heavy_duty",
                        "jrc": [150.0, 300.0, 150.0, 150.0, 150.0, 100.0]})  # fmt: skip
    out = flag(indicators(stock, population, cars, vkm, jrc), CHECKS).set_index(["vehicle_category", "country_id"])
    hd = out.loc["heavy_duty"]
    assert hd.loc["A", "flags"] == ""
    assert hd.loc["B", "flags"] == "S"  # JRC-IDEES twice Eurostat
    assert "M" in hd.loc["F", "flags"]  # no tractors
    assert "V" in hd.loc["F", "flags"]  # 1,000 vkm per truck
    assert hd.loc["A", "vkm_per_vehicle_1000"] == 50.0
    cars_out = out.loc["passenger_car"]
    assert cars_out["per_1000_cars"].isna().all()  # cars per car not checked
    assert (cars_out["flags"] == "").all()  # no second part: never M


def test_fill_second_part_own_share_then_neighbours():
    stock = pd.DataFrame({
        "country_id": ["A", "A", "A", "B", "C"], "year": [2013, 2014, 2015, 2014, 2014],
        "vehicle_category": "heavy_duty", "main": 100.0, "second": [10.0, np.nan, 30.0, np.nan, 50.0],
    })  # fmt: skip
    stock["stock"] = stock["main"] + stock["second"].fillna(0)
    out = fill_second_part(stock, {"B": ["C"]}).set_index(["country_id", "year"])["stock"]
    assert out[("A", 2014)] == 120.0  # own share interpolated
    assert out[("B", 2014)] == 150.0  # neighbour C's share
    median = fill_second_part(stock, {}).set_index(["country_id", "year"])["stock"]
    assert median[("B", 2014)] == 150.0  # median of the shares reported in 2014 (C only)


def test_extend_from_scales_to_common_years():
    stock = pd.DataFrame({"country_id": "GBR", "year": [2015, 2016], "vehicle_category": "bus", "stock": [110.0, 110.0], "origin": "eurostat"})
    other = pd.DataFrame({"country_id": "GBR", "year": [2014, 2015, 2016], "vehicle_category": "bus", "stock": [90.0, 100.0, 100.0]})
    out = extend_from(stock, other, "dft").set_index("year")
    assert out.loc[2014, "stock"] == pytest.approx(99.0)
    assert out.loc[2014, "origin"] == "dft"
    assert out.loc[2015, "stock"] == 110.0


def test_extend_from_only_where_sources_agree():
    stock = pd.DataFrame({"country_id": ["A", "A", "B", "B"], "year": [2013, 2014] * 2, "vehicle_category": "light_duty",
                          "stock": [100.0, 100.0, 100.0, 100.0], "origin": "eurostat"})  # fmt: skip
    other = pd.DataFrame({"country_id": ["A"] * 3 + ["B"] * 3, "year": [2012, 2013, 2014] * 2, "vehicle_category": "light_duty",
                          "stock": [95.0, 98.0, 102.0, 60.0, 70.0, 70.0]})  # fmt: skip
    out = extend_from(stock, other, "jrc", ["light_duty"], 0.05)
    assert set(out.loc[out["origin"] == "jrc", "country_id"]) == {"A"}  # B: JRC 0.7x Eurostat


def test_age_factor_removes_excess_old_vehicles():
    rows = []
    for geo, total, old in [("R", 1000, 70), ("X", 1000, 270)]:
        for age, value in {"TOTAL": total, "Y_LT2": total - old - 300, "Y10-20": 300, "Y_GT20": old}.items():
            rows.append({"geo": geo, "vehicle": "VG_LE3P5", "age": age, "year": 2019, "value": float(value)})
    rows.append({"geo": "U", "vehicle": "VG_LE3P5", "age": "TOTAL", "year": 2019, "value": 500.0})  # no ages
    shares = old_shares(pd.DataFrame(rows), {"REF": "R", "XXX": "X", "UNK": "U"}, 0.5)
    stock = pd.DataFrame({"country_id": ["REF", "XXX", "XXX", "UNK"], "year": [2019, 2019, 2020, 2019],
                          "vehicle_category": "light_duty", "stock": [1000.0, 1000.0, 1000.0, 500.0]})  # fmt: skip
    factor = age_factors(stock, shares, {"categories": ["light_duty"], "reference": ["REF"]})
    assert factor.round(6).tolist() == [1.0, 0.8, 0.8, 1.0]  # 27% old vs 7% reference; 2020 held
