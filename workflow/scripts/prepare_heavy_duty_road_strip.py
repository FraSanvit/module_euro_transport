"""Routing graph of one country: its road graph + a strip of its land neighbours (MULTIYEAR_PLAN.md §6.10, H8d).

Each neighbour's filtered extract is cropped to the country's box + strip with `osmium
extract`, its ways are cut at their shared nodes and at the country graph's nodes, and the
edges with both ends in the country or within `strip_km` of it (in a neighbour) are added
(`_road_graph.strip_graph`). Writes the edges (u, v, length_m, cls, toll, home_edge) and
the nodes (osm_id, x, y, zone).
"""

import logging
import subprocess
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from _raster import fill_sea, read_raster
from _road_graph import build_edges, strip_graph
from prepare_heavy_duty_etisplus_keys import cell_index
from prepare_heavy_duty_road_graph import read_ways
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt

LOGGER = logging.getLogger(__name__)


def strip_zone(country_ids: np.ndarray, home: int, neighbours: list[int], strip_m: float, resolution: float) -> np.ndarray:
    """Raster: 1 in the country, 2 in a neighbour within strip_m of it, 0 elsewhere."""
    is_home = country_ids == home
    distance = distance_transform_edt(~is_home) * resolution
    return np.where(is_home, 1, np.where((distance <= strip_m) & np.isin(country_ids, neighbours), 2, 0))


def neighbour_ways(country: str, polygons: gpd.GeoDataFrame, neighbour_pbfs: dict, classes: list[str], strip_km: float):
    """Ways of the neighbours inside the country's box + strip (osmium crop, then read)."""
    box = polygons.set_index("country_id").loc[[country]].buffer(strip_km * 1e3 + 5e3).to_crs("EPSG:4326").total_bounds
    parts = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, pbf in neighbour_pbfs.items():
            cropped = Path(tmp) / f"{name}.osm.pbf"
            command = ["osmium", "extract", "--overwrite", "-s", "complete_ways", "-b", ",".join(f"{b:.4f}" for b in box), "-o", str(cropped), str(pbf)]
            subprocess.run(command, check=True, capture_output=True)
            parts.append(read_ways(cropped, classes))
            LOGGER.info("%s: %d ways of %s in the box.", country, len(parts[-1][4]), name)
    return parts


def main(edges_path, nodes_path, grid_path, polygons_path, country, neighbour_pbfs: dict, classes, strip_km, out_edges, out_nodes, sea_fill_km: float = 10.0):
    """Write the country's routing graph."""
    home_edges = pd.read_parquet(edges_path)
    home_nodes = pd.read_parquet(nodes_path)
    country_ids, profile = read_raster(grid_path)
    country_ids = fill_sea(country_ids, sea_fill_km * 1e3 / abs(profile["transform"].a))  # bridges, causeways, islets
    polygons = gpd.read_parquet(polygons_path)
    names = polygons["country_id"].tolist()
    zone = strip_zone(country_ids, names.index(country), [names.index(n) for n in neighbour_pbfs], strip_km * 1e3, abs(profile["transform"].a))
    parts = neighbour_ways(country, polygons, neighbour_pbfs, classes, strip_km) if neighbour_pbfs else []
    if parts:
        offset = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
        node_ids = np.concatenate([p[0] for p in parts])
        lon, lat = np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts])
        way_start = np.concatenate([p[3] + o for p, o in zip(parts, offset, strict=True)])
        ways = pd.concat([p[4] for p in parts], ignore_index=True)
        x, y = Transformer.from_crs("EPSG:4326", profile["crs"], always_xy=True).transform(lon, lat)
        nb_edges, nb_nodes, _, _ = build_edges(node_ids, np.asarray(x), np.asarray(y), way_start, ways, extra_cuts=home_nodes["osm_id"].to_numpy())
        row, col = cell_index(nb_nodes["x"].to_numpy(), nb_nodes["y"].to_numpy(), profile["transform"], country_ids.shape)
        nb_zone = np.where(row >= 0, zone[np.maximum(row, 0), np.maximum(col, 0)], 0)
    else:
        nb_edges = pd.DataFrame({"u": np.zeros(0, int), "v": np.zeros(0, int), "length_m": np.zeros(0), "cls": np.zeros(0, int), "toll": np.zeros(0, bool)})
        nb_nodes = pd.DataFrame({"osm_id": np.zeros(0, np.int64), "x": np.zeros(0), "y": np.zeros(0)})
        nb_zone = np.zeros(0, int)
    edges, nodes = strip_graph(home_edges, home_nodes, nb_edges, nb_nodes, nb_zone)
    strip = edges["home_edge"] < 0
    LOGGER.info("%s: %d country edges + %d strip edges (%.0f km) from %s.", country, (~strip).sum(), strip.sum(),
                edges.loc[strip, "length_m"].sum() / 1e3, ", ".join(neighbour_pbfs) or "no neighbours")  # fmt: skip
    edges.to_parquet(out_edges)
    nodes.to_parquet(out_nodes)


if __name__ == "__main__":
    logging.basicConfig(filename=snakemake.log[0], level=logging.INFO, format="%(levelname)s %(message)s")  # noqa: F821
    main(
        edges_path=snakemake.input.edges,  # noqa: F821
        nodes_path=snakemake.input.nodes,  # noqa: F821
        grid_path=snakemake.input.grid,  # noqa: F821
        polygons_path=snakemake.input.polygons,  # noqa: F821
        country=snakemake.wildcards.country,  # noqa: F821
        neighbour_pbfs={n: snakemake.input[f"pbf_{n}"] for n in snakemake.params.neighbours},  # noqa: F821
        classes=snakemake.params.classes,  # noqa: F821
        strip_km=snakemake.params.strip_km,  # noqa: F821
        out_edges=snakemake.output.edges,  # noqa: F821
        out_nodes=snakemake.output.nodes,  # noqa: F821
        sea_fill_km=snakemake.params.sea_fill_km,  # noqa: F821
    )
