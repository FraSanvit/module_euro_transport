"""Short-haul truck-km of one country on its road graph by the random walk (MULTIYEAR_PLAN.md §6.10, H8c).

Walkers start at the short-haul key of the reference year (moved to the nearest node with
an exit, within `snap_km`; farther cells keep their share on the area key, reported), pick
roads by class conductance with a bonus for staying on the same class, and stop at the
country's mean laden trip length under 50 km (road_go_ta_dc, MIO_VKM / THS_BTO, reference
year; EU27 where missing). Writes relative truck-km per country edge (`short`) and the
share of the key left on the area (`area_share`, one value per country).
"""

import logging

import geopandas as gpd
import numpy as np
import pandas as pd
from _raster import read_raster
from _road_walk import directed_edges, snap_mass, walk_vkm
from _short_haul import short_haul_key
from prepare_heavy_duty_etisplus_keys import population_for_year

LOGGER = logging.getLogger(__name__)


def mean_trip_km(dc: pd.DataFrame, geo: str, year: int) -> float:
    """Mean laden trip length under 50 km [km] of a country (EU27 where missing)."""
    d = dc[(dc["tra_type"] == "TOTAL") & (dc["distance"] == "KM_LT50") & (dc["TIME_PERIOD"] == year)]
    d = d.pivot_table(index="geo", columns="unit", values="OBS_VALUE")
    km = (d["MIO_VKM"] / d["THS_BTO"] * 1000).replace([np.inf, -np.inf], np.nan).dropna()
    return float(km.get(geo, km["EU27_2020"]))


def main(paths: dict, country: str, codes: dict, walk: dict, snap_km: float, reference_year: int, versions: list, out_path):
    """Write the country's short-haul truck-km shares per edge."""
    ids, profile = read_raster(paths["grid"])
    countries = gpd.read_parquet(paths["polygons"])["country_id"].tolist()
    home = ids == countries.index(country)
    region_rasters = {str(v): read_raster(paths[f"nuts_{v}"])[0] for v in versions}
    nuts_codes = pd.read_parquet(paths["nuts_codes"])
    region_codes = {v: g.sort_values("index")["nuts"].tolist() for v, g in nuts_codes.groupby("version")}
    weight = population_for_year(paths["weights"], reference_year)
    key, _ = short_haul_key(weight, np.where(home, 0, -1), [country], {country: codes[country]}, pd.read_parquet(paths["tonnes"]),
                            region_rasters, region_codes, reference_year)  # fmt: skip
    key = np.where(home, key, 0.0)
    roads = pd.read_parquet(paths["edges"], columns=["u", "v", "length_m", "cls", "oneway"])
    nodes = pd.read_parquet(paths["nodes"])
    km = mean_trip_km(pd.read_csv(paths["distance_classes"]), codes[country], reference_year)
    if len(roads) == 0 or key.sum() <= 0:
        pd.DataFrame({"short": np.zeros(len(roads))}).assign(area_share=1.0).to_parquet(out_path, index=False)
        LOGGER.warning("%s: no roads or no short-haul key; all short-haul stays on the area key.", country)
        return
    d = directed_edges(roads)
    exits = np.bincount(d["tail"].to_numpy(), minlength=len(nodes)) > 0
    mass, left = snap_mass(key / key.sum(), profile["transform"], nodes, exits, snap_km * 1e3)
    vkm = walk_vkm(roads, len(nodes), mass, np.asarray(walk["conductance"], float), walk["same_class_bonus"], km, tol=walk["tolerance"])
    share = vkm / vkm.sum() if vkm.sum() > 0 else vkm
    pd.DataFrame({"short": share, "area_share": left.sum()}).to_parquet(out_path, index=False)
    by_cls = pd.Series(share).groupby(roads["cls"].to_numpy()).sum()
    LOGGER.info("%s: mean trip %.1f km; key beyond %g km of the network %.2f%%; share by road class %s.",
                country, km, snap_km, 100 * left.sum(), by_cls.round(3).to_dict())  # fmt: skip


if __name__ == "__main__":
    logging.basicConfig(filename=snakemake.log[0], level=logging.INFO, format="%(levelname)s %(message)s")  # noqa: F821
    epochs = snakemake.params.epochs  # noqa: F821
    versions = snakemake.params.versions  # noqa: F821
    paths = {k: snakemake.input[k] for k in ["grid", "polygons", "nuts_codes", "tonnes", "edges", "nodes", "distance_classes"]}  # noqa: F821
    paths |= {f"nuts_{v}": snakemake.input[f"nuts_{v}"] for v in versions}  # noqa: F821
    paths["weights"] = {e: snakemake.input[f"weight_{e}"] for e in epochs}  # noqa: F821
    main(paths, snakemake.wildcards.country, snakemake.params.codes, snakemake.params.walk, snakemake.params.snap_km,  # noqa: F821
         snakemake.params.reference_year, versions, snakemake.output.vkm)  # noqa: F821  # fmt: skip
