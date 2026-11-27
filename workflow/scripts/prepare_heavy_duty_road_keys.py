"""Road keys on the grid: routed long-haul / international and walked short-haul truck-km (MULTIYEAR_PLAN.md §6.10).

Each country's truck-km per edge (`route_heavy_duty_network`, `walk_heavy_duty_short_haul`)
are spread along the edge geometry onto the 1 km grid (pieces of at most a quarter cell)
and summed over countries. Writes three rasters: long_dom, long_int [truck-km, ETISplus
2019 trucks] and short [walk shares, summing to 1 per country]. The allocation scales each
to the levels of each year and country.
"""

import logging

import geopandas as gpd
import numpy as np
import pandas as pd
from _raster import read_raster, write_raster
from _road_walk import rasterise_lines

LOGGER = logging.getLogger(__name__)


def main(countries: list[str], edge_paths: dict, long_paths: dict, short_paths: dict, grid_path, out_paths: dict):
    """Write the three road keys."""
    ids, profile = read_raster(grid_path)
    transform, shape = profile["transform"], ids.shape
    max_piece = abs(transform.a) / 4
    keys = {k: np.zeros(shape) for k in ["long_dom", "long_int", "short"]}
    for n, country in enumerate(countries, 1):
        edges = gpd.read_parquet(edge_paths[country], columns=["geometry"])
        long = pd.read_parquet(long_paths[country])
        short = pd.read_parquet(short_paths[country])
        geometry = edges.geometry.to_numpy()
        for name, values in [("long_dom", long["long_dom"]), ("long_int", long["long_int"]), ("short", short["short"])]:
            v = values.to_numpy(dtype=float)
            if v.sum() > 0:
                keys[name] += rasterise_lines(geometry, v, transform, shape, max_piece)
        LOGGER.info("%s (%d/%d): long dom %.4g, int %.4g truck-km; short %.3f.", country, n, len(countries),
                    long["long_dom"].sum(), long["long_int"].sum(), short["short"].sum())  # fmt: skip
    for name, key in keys.items():
        write_raster(out_paths[name], key.astype("float32"), transform, profile["crs"])


if __name__ == "__main__":
    logging.basicConfig(filename=snakemake.log[0], level=logging.INFO, format="%(levelname)s %(message)s")  # noqa: F821
    countries = snakemake.params.countries  # noqa: F821
    main(
        countries=countries,
        edge_paths={c: snakemake.input[f"edges_{c}"] for c in countries},  # noqa: F821
        long_paths={c: snakemake.input[f"long_{c}"] for c in countries},  # noqa: F821
        short_paths={c: snakemake.input[f"short_{c}"] for c in countries},  # noqa: F821
        grid_path=snakemake.input.grid,  # noqa: F821
        out_paths={k: snakemake.output[k] for k in ["long_dom", "long_int", "short"]},  # noqa: F821
    )
