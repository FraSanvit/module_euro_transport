"""Check the combined national road vehicle stock produced in the integration test."""

import pandas as pd

stock = pd.read_parquet(snakemake.input.stock)  # noqa: F821
countries = snakemake.params.countries  # noqa: F821
# Neighbours used for gap filling are processed too.
NEIGHBOURS = {"BGR", "GRC", "HRV", "HUN", "ROU", "DNK", "FIN", "NOR", "SWE"}
assert set(stock["country_id"]) - set(countries) == NEIGHBOURS - set(countries)
stock = stock[stock["country_id"].isin(countries)]
# One stock source for every country: Eurostat (MULTIYEAR_PLAN.md §6.12).
assert set(stock["country_id"]) == set(countries)
assert set(stock["source"]) == {"Eurostat road_eqs"}
assert set(stock["unit"]) == {"vehicles"}
assert not stock.duplicated(["country_id", "year", "vehicle_category"]).any()
# GBR: goods vehicles 2010-2014 and 2019-2020 added from DfT (scaled to Eurostat).
gbr = stock.query("country_id == 'GBR' and vehicle_category == 'heavy_duty'")
assert {2013, 2014, 2019, 2020} <= set(gbr["year"])
# XKX: goods vehicles 2018-2019 excluded (swapped rows in the source).
xkx = stock[stock["country_id"] == "XKX"]
assert not xkx.query("vehicle_category == 'heavy_duty' and year in [2018, 2019]").size

# Plausibility: more passenger cars than heavy-duty vehicles wherever both exist.
wide = stock.pivot_table(
    index=["country_id", "year"], columns="vehicle_category", values="stock"
).dropna(subset=["passenger_car", "heavy_duty"])
assert (wide["passenger_car"] > wide["heavy_duty"]).all()

with open(snakemake.output[0], "w") as f:  # noqa: F821
    f.write("ok\n")
