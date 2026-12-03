"""Road vehicle stock per segment, country and year, with plausibility flags (MULTIYEAR_PLAN.md §6.12).

Backbone: Eurostat `road_eqs` for all five segments (`_road_stock.SEGMENTS`), one
definition for every country. Each country-year is checked (`_road_stock.flag`) against
the other countries of the same segment and year (vehicles per person, per car, vkm per
vehicle, share of the second part), against the previous year, and against JRC-IDEES 2023
(EU27, comparison only). Flags are logged and written; no value is changed here. The
module stock (Eurostat after second-part fill, age correction, exclusions and gap
filling, `fill_national_road_stock`) is added as column `module` for the figures.
"""

import logging

import pandas as pd
from _eurostat import read_sdmx
from _road_stock import FLAGS, SEGMENTS, eurostat_stock, flag, indicators
from prepare_eurostat_road_stock import read_stock_tables

LOGGER = logging.getLogger(__name__)


def main(paths: dict, codes: dict, countries: list, years: list, checks: dict, out_stock: str, out_flags: str) -> pd.DataFrame:
    """Build the stock table with indicators and flags; write it and the flagged rows."""
    stock = eurostat_stock(read_stock_tables(paths), {c: codes[c] for c in countries})
    grid = pd.MultiIndex.from_product([list(SEGMENTS), sorted(countries), sorted(years)],
                                      names=["vehicle_category", "country_id", "year"])  # fmt: skip
    stock = stock.set_index(grid.names).reindex(grid).reset_index()

    to_iso = {geo: iso for iso, geo in codes.items()}

    def eurostat_series(path, filters, name):
        t = read_sdmx(path, filters, keep=[])
        t["country_id"] = t["geo"].map(to_iso)
        return t.dropna(subset=["country_id"])[["country_id", "year", "value"]].rename(columns={"value": name})

    population = eurostat_series(paths["population"], {"unit": "NR", "age": "TOTAL", "sex": "T"}, "population")
    cars = eurostat_series(paths["road_eqs_carmot"], {"mot_nrg": "TOTAL", "engine": "TOTAL", "unit": "NR"}, "cars")
    national = pd.read_parquet(paths["vkm"])
    national = national[national["vehicle_category"] != "heavy_duty"]
    levels = pd.read_parquet(paths["levels"]).assign(vehicle_category="heavy_duty")
    vkm = pd.concat([national[["country_id", "year", "vehicle_category", "vkm"]],
                     levels[["country_id", "year", "vehicle_category", "total"]].rename(columns={"total": "vkm"})])  # fmt: skip
    jrc = pd.read_parquet(paths["jrc"])[["country_id", "year", "vehicle_category", "stock"]].rename(columns={"stock": "jrc"})
    module = pd.read_parquet(paths["module"])[["country_id", "year", "vehicle_category", "stock", "filled"]]
    module = module.rename(columns={"stock": "module"})

    df = flag(indicators(stock, population, cars, vkm, jrc), checks)
    df = df.merge(module, on=["country_id", "year", "vehicle_category"], how="left")
    detail = pd.read_parquet(paths["detail"])[["country_id", "year", "vehicle_category", "origin"]]
    df = df.merge(detail, on=["country_id", "year", "vehicle_category"], how="left")
    df.loc[df["stock"].isna(), "flags"] = ""
    for (category, country), group in df.groupby(["vehicle_category", "country_id"], sort=False):
        missing = group.loc[group["stock"].isna(), "year"].tolist()
        if missing:
            LOGGER.warning("%s %s: no Eurostat stock in %s.", category, country, missing)
    flagged = df[df["flags"] != ""]
    for row in flagged.itertuples():
        LOGGER.warning(
            "%s %s %d [%s]: stock %.0f (second part %s), %.1f per 1000 people, %.0f per 1000 cars, "
            "%.1f thousand vkm per vehicle, JRC-IDEES x%.2f.",
            row.vehicle_category, row.country_id, row.year, row.flags, row.stock,
            "-" if pd.isna(row.second) else f"{row.second:.0f}",
            row.per_1000_people, row.per_1000_cars, row.vkm_per_vehicle_1000, row.jrc_ratio,
        )  # fmt: skip
    for category, group in df.groupby("vehicle_category", sort=False):
        counts = {code: int(group["flags"].str.contains(code).sum()) for code in FLAGS}
        LOGGER.info("%s: flagged %d of %d country-years with a stock: %s.", category,
                    int((group["flags"] != "").sum()), int(group["stock"].notna().sum()), counts)  # fmt: skip

    df["unit"] = "vehicles"
    df["source"] = "Eurostat road_eqs"
    df.to_parquet(out_stock, index=False)
    columns = ["vehicle_category", "country_id", "year", "flags", "stock", "main", "second", "population",
               "per_1000_people", "cars", "per_1000_cars", "vkm", "vkm_per_vehicle_1000", "second_share",
               "jrc", "jrc_ratio", "module", "filled"]  # fmt: skip
    flagged[columns].to_csv(out_flags, index=False)
    return df


if __name__ == "__main__":
    logging.basicConfig(
        filename=snakemake.log[0],  # noqa: F821
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )
    main(
        paths=dict(snakemake.input),  # noqa: F821
        codes=snakemake.params.codes,  # noqa: F821
        countries=snakemake.params.countries,  # noqa: F821
        years=snakemake.params.years,  # noqa: F821
        checks=snakemake.params.checks,  # noqa: F821
        out_stock=snakemake.output.stock,  # noqa: F821
        out_flags=snakemake.output.flags,  # noqa: F821
    )
