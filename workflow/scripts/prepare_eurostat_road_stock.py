"""Road vehicle stock per vehicle category from Eurostat, the module's stock source (MULTIYEAR_PLAN.md §6.12).

Sources (SDMX-CSV, number of vehicles):
- `road_eqs_lorroa` (age = TOTAL): lorries > 3.5 t (LOR_GT3P5), road tractors (TRC)
  and goods vehicles <= 3.5 t (VG_LE3P5); the age classes give the age correction.
- `road_eqs_carmot` (mot_nrg = TOTAL, engine = TOTAL): passenger cars.
- `road_eqs_busveh` (vehicle = TOTAL): motor coaches, buses and trolley buses.
- `road_eqs_mopeds` (mot_nrg = TOTAL): motorcycles (MOTO) and mopeds (MOP).

Steps (`_road_stock`):
1. heavy_duty = LOR_GT3P5 + TRC, motorcycle = MOTO + MOP; a missing second part is
   filled from its share of the main part (own years, else neighbours, else median).
2. Years Eurostat lacks are added from another source scaled to Eurostat over the
   common years: GBR from DfT (`extend`); JRC-IDEES 2023 where it agrees with Eurostat
   within `jrc_extension.tolerance` (not heavy duty).
3. Heavy duty: registered -> active vehicles with the share older than 20 years
   (`age_correction`; to be investigated further, see the plan).
4. Country-category-years listed as unreliable (`exclude`) are dropped and logged; they
   are filled in the gap-filling step.
"""

import logging

import pandas as pd
from _eurostat import read_sdmx
from _national import drop_excluded
from _road_stock import (
    KEYS,
    age_factors,
    eurostat_stock,
    extend_from,
    fill_second_part,
    old_shares,
)
from _schemas import VEHICLE_CATEGORIES, NationalStockSchema

LOGGER = logging.getLogger(__name__)


def read_stock_tables(paths: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Read and filter the four Eurostat stock datasets."""
    return {
        "lorroa": read_sdmx(
            paths["road_eqs_lorroa"], {"age": "TOTAL", "unit": "NR"}, keep=["vehicle"]
        ),
        "carmot": read_sdmx(
            paths["road_eqs_carmot"],
            {"mot_nrg": "TOTAL", "engine": "TOTAL", "unit": "NR"},
            keep=[],
        ),
        "busveh": read_sdmx(
            paths["road_eqs_busveh"], {"vehicle": "TOTAL", "unit": "NR"}, keep=[]
        ),
        "mopeds": read_sdmx(
            paths["road_eqs_mopeds"],
            {"mot_nrg": "TOTAL", "unit": "NR"},
            keep=["vehicle"],
        ),
    }


def module_stock(
    tables: dict[str, pd.DataFrame],
    ages: pd.DataFrame,
    codes: dict[str, str],
    settings: dict,
    neighbours: dict,
    extensions: dict[str, pd.DataFrame],
    jrc: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Steps 1-3 of the module docstring.

    Returns `KEYS` + `registered`, `factor`, `stock` (= registered x factor) and `origin`
    (eurostat, eurostat_second_share, the `extensions` key, jrc).
    """
    registered = fill_second_part(eurostat_stock(tables, codes), neighbours)
    stock = registered[[*KEYS, "stock", "origin"]]
    for country, other in extensions.items():
        stock = extend_from(stock, other[other["country_id"] == country], "dft")
    if jrc is not None:
        rule = settings["jrc_extension"]
        stock = extend_from(stock, jrc, "jrc", rule["categories"], rule["tolerance"])
    correction = settings["age_correction"]
    shares = old_shares(ages, codes, correction["min_known_share"])
    stock = stock.assign(
        registered=stock["stock"], factor=age_factors(stock, shares, correction)
    )
    stock["stock"] = stock["registered"] * stock["factor"]
    return stock[[*KEYS, "registered", "factor", "stock", "origin"]]


def to_national_stock(stock: pd.DataFrame, source: str) -> pd.DataFrame:
    """Log the coverage per country and category, convert and validate."""
    for (country, category), group in stock.groupby(["country_id", "vehicle_category"]):
        LOGGER.info(
            "%s %s: years %s-%s (%d)",
            country,
            category,
            group["year"].min(),
            group["year"].max(),
            len(group),
        )
    for country in sorted(stock["country_id"].unique()):
        have = set(stock.loc[stock["country_id"] == country, "vehicle_category"])
        for category in sorted(set(VEHICLE_CATEGORIES) - have):
            LOGGER.warning(
                "%s %s: no Eurostat stock (left missing).", country, category
            )
    stock = stock[stock["year"] >= 1990]
    out = pd.DataFrame(
        {
            "country_id": stock["country_id"],
            "year": stock["year"].astype(int),
            "vehicle_category": stock["vehicle_category"],
            "stock": stock["stock"].astype(float),
            "unit": "vehicles",
            "source": source,
        }
    ).sort_values(["country_id", "year", "vehicle_category"], ignore_index=True)
    return NationalStockSchema.validate(out)


def main(
    paths, geo_codes, source, settings, neighbours, extend, output_path, detail_path
):
    """Build the module stock, drop unreliable values and write it and the per-value detail."""
    tables = read_stock_tables(paths)
    ages = read_sdmx(paths["road_eqs_lorroa"], {"unit": "NR"}, keep=["vehicle", "age"])
    extensions = {
        country: pd.read_parquet(paths[key])
        for country, key in extend.items()
        if country in geo_codes
    }
    jrc = pd.read_parquet(paths["jrc"])[[*KEYS, "stock"]]
    stock = module_stock(tables, ages, geo_codes, settings, neighbours, extensions, jrc)
    national = drop_excluded(
        to_national_stock(stock, source), settings.get("exclude", {})
    )
    kept = national[KEYS].assign(kept=True)
    detail = stock.merge(kept, on=KEYS, how="left")
    detail.loc[detail["kept"].isna() & (detail["year"] >= 1990), "origin"] = "excluded"
    detail.drop(columns="kept").to_parquet(detail_path, index=False)
    national.to_parquet(output_path, index=False)


if __name__ == "__main__":
    logging.basicConfig(
        filename=snakemake.log[0],  # noqa: F821
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )
    main(
        paths=dict(snakemake.input),  # noqa: F821
        geo_codes=snakemake.params.geo_codes,  # noqa: F821
        source=snakemake.params.source,  # noqa: F821
        settings=snakemake.params.settings,  # noqa: F821
        neighbours=snakemake.params.neighbours,  # noqa: F821
        extend=snakemake.params.extensions,  # noqa: F821
        output_path=snakemake.output.stock,  # noqa: F821
        detail_path=snakemake.output.detail,  # noqa: F821
    )
