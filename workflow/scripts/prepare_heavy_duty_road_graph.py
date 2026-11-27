"""Road graph of one country from its filtered OSM extract (MULTIYEAR_PLAN.md §6.10, H8c).

Reads the ways kept by the OSM filter rule, drops those closed to heavy goods vehicles,
splits them at shared nodes and keeps the edges with both ends in the country (grid country
raster). Writes the edges (EPSG:3035 line geometry, length, class, one-way code, road
number) and the graph nodes.
"""

import logging

import geopandas as gpd
import numpy as np
import osmium
import pandas as pd
import shapely
from _raster import fill_sea, read_raster
from _road_graph import (
    build_edges,
    is_blocked,
    keep_in_country,
    oneway_code,
    road_class,
    small_components,
)
from prepare_heavy_duty_etisplus_keys import cell_index
from pyproj import Transformer

LOGGER = logging.getLogger(__name__)


def read_ways(path, classes: list[str]):
    """Flat node arrays (id, lon, lat), first position of each way, and the way attributes."""
    ids, lons, lats, starts, rows = [], [], [], [], []
    blocked = 0
    n = 0
    for obj in osmium.FileProcessor(str(path)).with_locations():
        if not obj.is_way():
            continue
        tags = dict(obj.tags)
        cls = road_class(tags.get("highway"), classes)
        if cls < 0:
            continue
        if is_blocked(tags):
            blocked += 1
            continue
        nodes = [(nd.ref, nd.lon, nd.lat) for nd in obj.nodes if nd.location.valid()]
        if len(nodes) < 2:
            continue
        starts.append(n)
        n += len(nodes)
        node_id, lon, lat = zip(*nodes, strict=True)
        ids.extend(node_id)
        lons.extend(lon)
        lats.extend(lat)
        rows.append((obj.id, cls, oneway_code(tags), tags.get("ref", ""), tags.get("toll") == "yes"))
    LOGGER.info(
        "Ways kept: %d; closed to heavy goods vehicles: %d.", len(rows), blocked
    )
    ways = pd.DataFrame(rows, columns=["way_id", "cls", "oneway", "ref", "toll"])
    return (
        np.array(ids, dtype=np.int64),
        np.array(lons),
        np.array(lats),
        np.array(starts, dtype=np.int64),
        ways,
    )


def main(
    pbf_path,
    grid_path,
    polygons_path,
    country: str,
    classes: list[str],
    min_component_km: float,
    sea_fill_km: float,
    edges_path,
    nodes_path,
):
    """Write the country's road edges and nodes."""
    node_ids, lon, lat, way_start, ways = read_ways(pbf_path, classes)
    country_ids, profile = read_raster(grid_path)
    x, y = Transformer.from_crs("EPSG:4326", profile["crs"], always_xy=True).transform(
        lon, lat
    )
    edges, nodes, start, end = build_edges(node_ids, x, y, way_start, ways)
    row, col = cell_index(
        nodes["x"].to_numpy(),
        nodes["y"].to_numpy(),
        profile["transform"],
        country_ids.shape,
    )
    # Nodes on bridges, causeways and islets in sea cells: country of the nearest land cell.
    land = fill_sea(country_ids, sea_fill_km * 1e3 / abs(profile["transform"].a))
    node_country = np.where(
        row >= 0, land[np.maximum(row, 0), np.maximum(col, 0)], -1
    )
    index = gpd.read_parquet(polygons_path)["country_id"].tolist().index(country)
    keep = keep_in_country(edges, node_country, index)
    LOGGER.info(
        "Edges: %d, of which in %s: %d (%.0f km).",
        len(edges),
        country,
        keep.sum(),
        edges.loc[keep, "length_m"].sum() / 1e3,
    )
    inside = np.flatnonzero(keep)
    small = small_components(edges.iloc[inside], len(nodes), min_component_km)
    keep[inside[small]] = False
    LOGGER.info("Dropped %d edges (%.0f km) in pieces of the network under %g km.", small.sum(),
                edges["length_m"].to_numpy()[inside[small]].sum() / 1e3, min_component_km)  # fmt: skip
    edges, start, end = edges[keep].reset_index(drop=True), start[keep], end[keep]
    used = np.unique(np.concatenate([edges["u"], edges["v"]]))
    renumber = np.full(len(nodes), -1, dtype=np.int64)
    renumber[used] = np.arange(len(used))
    edges["u"], edges["v"] = renumber[edges["u"]], renumber[edges["v"]]
    nodes = nodes.iloc[used].reset_index(drop=True)
    count = end - start + 1
    position = (
        np.repeat(start, count)
        + np.arange(count.sum())
        - np.repeat(np.cumsum(count) - count, count)
    )
    geometry = shapely.linestrings(
        x[position], y[position], indices=np.repeat(np.arange(len(edges)), count)
    )
    gpd.GeoDataFrame(edges, geometry=geometry, crs=profile["crs"]).to_parquet(
        edges_path
    )
    nodes.to_parquet(nodes_path)
    for cls, group in edges.groupby("cls"):
        LOGGER.info("%-10s %9.0f km", classes[cls], group["length_m"].sum() / 1e3)


if __name__ == "__main__":
    logging.basicConfig(
        filename=snakemake.log[0],
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )  # noqa: F821
    main(
        pbf_path=snakemake.input.pbf,  # noqa: F821
        grid_path=snakemake.input.grid,  # noqa: F821
        polygons_path=snakemake.input.polygons,  # noqa: F821
        country=snakemake.wildcards.country,  # noqa: F821
        classes=snakemake.params.classes,  # noqa: F821
        min_component_km=snakemake.params.min_component_km,  # noqa: F821
        sea_fill_km=snakemake.params.sea_fill_km,  # noqa: F821
        edges_path=snakemake.output.edges,  # noqa: F821
        nodes_path=snakemake.output.nodes,  # noqa: F821
    )
