"""Long-haul and international truck-km of one country on its road graph (MULTIYEAR_PLAN.md §6.10, H8d).

ETISplus segments of the country (`split_etisplus_country_segments`) are routed on the
country's graph + neighbour strip, by fastest path with truck speeds per road class and a
time penalty on tolled roads. Zones start and end their trips at clusters of their freight
cells (short-haul key of the reference year); crossings at a point on the ETISplus edge
within reach outside the country, or at the inside node when no road there connects (port,
border to a country without roads). Within each zone, trips are routed from their starting
point to the freight cells of its cluster on all road classes (access).

Writes truck-km per year on each country edge (ETISplus 2019 trucks; scaled to the levels
of each year by the allocation): long_dom, long_int, and the access part of each.
"""

import logging
import time

import geopandas as gpd
import numpy as np
import pandas as pd
from _etisplus import ETIS_TO_EUROSTAT
from _raster import read_raster
from _road_assign import (
    assign,
    bridge_disconnected,
    crossing_node,
    expand_segments,
    home_components,
)
from _road_legs import RoutingGraph, cluster_points, nearest_nodes, route_tree
from _short_haul import short_haul_key
from prepare_heavy_duty_etisplus_keys import population_for_year, zone_regions
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import connected_components

LOGGER = logging.getLogger(__name__)


def main(paths: dict, country: str, codes: dict, settings: dict, reference_year: int, versions: list, out_path):
    """Write the country's routed truck-km per edge."""
    t0 = time.time()
    s = settings
    ids, profile = read_raster(paths["grid"])
    T = profile["transform"]
    countries = gpd.read_parquet(paths["polygons"])["country_id"].tolist()
    home = ids == countries.index(country)
    region_rasters = {str(v): read_raster(paths[f"nuts_{v}"])[0] for v in versions}
    nuts_codes = pd.read_parquet(paths["nuts_codes"])
    region_codes = {v: g.sort_values("index")["nuts"].tolist() for v, g in nuts_codes.groupby("version")}
    weight = population_for_year(paths["weights"], reference_year)
    key, _ = short_haul_key(weight, np.where(home, 0, -1), [country], {country: codes[country]}, pd.read_parquet(paths["tonnes"]),
                            region_rasters, region_codes, reference_year)  # fmt: skip
    key = np.where(home, key, 0.0)
    roads = pd.read_parquet(paths["edges"], columns=["u", "v", "length_m", "cls", "toll"])
    cnodes = pd.read_parquet(paths["nodes"])
    se = pd.read_parquet(paths["strip_edges"])
    sn = pd.read_parquet(paths["strip_nodes"])
    toll_h = s["toll_min_per_km"] / 60
    main_e = se[se["cls"] < s["long_haul_classes"]].reset_index(drop=True)
    main_g = RoutingGraph(main_e, len(sn), s["speeds_kmh"], toll_h_per_km=toll_h)
    access = RoutingGraph(roads, len(cnodes), s["speeds_kmh"], toll_h_per_km=toll_h)
    zone_of = sn["zone"].to_numpy()
    # Junctions in pieces of the long-haul network with at least `min_piece_junctions` (islands
    # keep theirs; short roads linked to the rest only by excluded classes do not).
    _, piece = connected_components(main_g.matrix, directed=False)
    size = np.bincount(piece[main_g.junctions], minlength=piece.max() + 1)
    usable = main_g.junctions[size[piece[main_g.junctions]] >= s.get("min_piece_junctions", 100)]
    home_j = usable[zone_of[usable] == 1]
    strip_j = usable[zone_of[usable] == 2]
    connected = home_components(main_g, home_j) if len(home_j) else np.zeros(len(sn), bool)
    LOGGER.info("%s: routing graph %d links (%d country junctions), access graph %d links.", country, main_g.matrix.nnz // 2, len(home_j), access.matrix.nnz // 2)
    # Starting points of the zones.
    regions = pd.read_csv(paths["regions"]).set_index("ETISPlus_Zone_ID")
    to_iso = {geo: iso for iso, geo in codes.items()}
    zones = regions[regions["Country"].replace(ETIS_TO_EUROSTAT).map(to_iso) == country]
    zdf = pd.DataFrame({"zone": zones.index, "geo": country, "x": zones["Geometric_center_X"].to_numpy(), "y": zones["Geometric_center_Y"].to_numpy()})
    zr = zone_regions(zdf, T, ids.shape, profile["crs"], region_rasters, sorted(region_rasters), ids, countries)
    rows, cols = np.nonzero(key > 0)
    cx, cy = T.c + T.a * (cols + 0.5), T.f + T.e * (rows + 0.5)
    cell_node, cell_ok = nearest_nodes(np.column_stack([cx, cy]), cnodes, access.junctions, s["snap_km"] * 1e3) if len(access.junctions) else (np.zeros(len(rows), int), np.zeros(len(rows), bool))
    points, ends = [], []
    for i, z in enumerate(zr):
        if z is None or not len(home_j):
            continue
        reg = region_rasters[z[0]] if z[0] != "country" else ids
        idx = np.flatnonzero((reg[rows, cols] == z[1]) & home[rows, cols])
        if not len(idx):
            continue
        w = key[rows[idx], cols[idx]]
        k = int(min(s["max_starts"], np.ceil((reg == z[1]).sum() / s["km2_per_start"])))
        label = cluster_points(np.column_stack([cx[idx], cy[idx]]), w, k, seed=i)
        for j in np.unique(label):
            sel = idx[label == j]
            c = np.array([[np.average(cx[sel], weights=key[rows[sel], cols[sel]]), np.average(cy[sel], weights=key[rows[sel], cols[sel]])]])
            node = int(nearest_nodes(c, sn, home_j, np.inf)[0][0])
            points.append((len(points), node, sel))
            ends.append((int(zdf["zone"].iat[i]), len(points) - 1, node, key[rows[sel], cols[sel]].sum() / w.sum()))
    # Crossing endpoints.
    dist = distance_transform_edt(~home) * abs(T.a)
    enodes = pd.read_csv(paths["etis_nodes"]).drop_duplicates("Network_Node_ID").set_index("Network_Node_ID")
    ex, ey = Transformer.from_crs("EPSG:4326", profile["crs"], always_xy=True).transform(enodes["Network_Node_X"].to_numpy(), enodes["Network_Node_Y"].to_numpy())
    enodes = enodes.assign(x=ex, y=ey)

    def cell(x, y):
        c = np.clip(np.floor((x - T.c) / T.a).astype(int), 0, ids.shape[1] - 1)
        r = np.clip(np.floor((y - T.f) / T.e).astype(int), 0, ids.shape[0] - 1)
        return r, c

    def inside(x, y):
        return home[cell(x, y)]

    def reach(x, y):
        r, c = cell(x, y)
        return (ids[r, c] >= 0) & (dist[r, c] <= s["crossing_reach_km"] * 1e3)

    crossings = pd.read_parquet(paths["crossings"])
    crossings = crossings[crossings["country"] == country]
    ports = 0
    for out_node, in_node in zip(crossings["outside_node"], crossings["inside_node"], strict=True):
        if not len(home_j) or out_node not in enodes.index or in_node not in enodes.index:
            continue
        node, port = crossing_node(enodes.loc[in_node, ["x", "y"]].to_numpy(float), enodes.loc[out_node, ["x", "y"]].to_numpy(float),
                                   inside, reach, sn, strip_j, home_j, connected, s["snap_km"] * 1e3)  # fmt: skip
        ports += port
        ends.append((-int(out_node), -1, node, 1.0))
    endpoints = pd.DataFrame(ends, columns=["end", "point", "node", "share"]).drop_duplicates(["end", "point"])
    seg = pd.read_parquet(paths["segments"])
    seg = seg[seg["country"] == country]
    total = seg["trucks"].sum()
    seg = expand_segments(seg, endpoints)
    LOGGER.info("%s: %d zones, %d starting points, %d crossings (%d at a port or border); segments routed with %.2f%% of the trucks.",
                country, len(zdf), len(points), len(crossings), ports, 100 * seg["trucks"].sum() / total if total else 0.0)  # fmt: skip
    seg, bridged = bridge_disconnected(main_g, seg, sn) if len(seg) else (seg, 0.0)
    LOGGER.info("%s: %.2f%% of the trucks between disconnected parts of the network (islands): routed to the nearest coast on each side.", country, 100 * bridged)
    flows = assign(main_g, seg, s["runs"], s["sigma"]) if len(seg) else np.zeros((len(main_e), 2))
    mine = main_e["home_edge"].to_numpy() >= 0
    long = np.zeros((len(roads), 2))
    np.add.at(long, main_e["home_edge"].to_numpy()[mine], flows[mine] * main_e["length_m"].to_numpy()[mine, None] / 1e3)
    # Access within the zones: trips at each starting point to the freight cells of its cluster.
    strip_to_country = pd.Series(np.arange(len(cnodes)), index=cnodes["osm_id"].to_numpy())
    ends_trips = pd.concat([seg[["pa", "kind", "trucks"]].rename(columns={"pa": "p"}), seg[["pb", "kind", "trucks"]].rename(columns={"pb": "p"})])
    trips = ends_trips[ends_trips["p"] >= 0].groupby(["p", "kind"])["trucks"].sum()
    acc = np.zeros((len(roads), 2))
    for p, node, sel in points:
        ok = sel[cell_ok[sel]]
        n = np.array([trips.get((p, "dom"), 0.0), trips.get((p, "int"), 0.0)])
        if n.sum() <= 0 or not len(ok):
            continue
        w = key[rows[ok], cols[ok]]
        edge, t, _ = route_tree(access, int(strip_to_country[sn["osm_id"].iat[node]]), cell_node[ok], np.outer(w / w.sum(), n), limit_h=s["access_limit_h"])
        if len(edge):
            np.add.at(acc, edge, t)
    acc_km = acc * roads["length_m"].to_numpy()[:, None] / 1e3
    out = pd.DataFrame({"long_dom": long[:, 0] + acc_km[:, 0], "long_int": long[:, 1] + acc_km[:, 1], "access_dom": acc_km[:, 0], "access_int": acc_km[:, 1]})
    out.to_parquet(out_path, index=False)
    for k, kind in enumerate(["dom", "int"]):
        tot = out[f"long_{kind}"].sum()
        LOGGER.info("%s %s: %.4g truck-km on the country's roads (access %.1f%%).", country, kind, tot, 100 * acc_km[:, k].sum() / tot if tot else 0.0)
    by_cls = out.groupby(roads["cls"].to_numpy())[["long_dom", "long_int"]].sum().sum(axis=1)
    LOGGER.info("%s: share by road class %s; %.0f s.", country, (by_cls / by_cls.sum()).round(3).to_dict(), time.time() - t0)


if __name__ == "__main__":
    logging.basicConfig(filename=snakemake.log[0], level=logging.INFO, format="%(levelname)s %(message)s")  # noqa: F821
    epochs = snakemake.params.epochs  # noqa: F821
    versions = snakemake.params.versions  # noqa: F821
    paths = {k: snakemake.input[k] for k in ["grid", "polygons", "nuts_codes", "tonnes", "edges", "nodes", "strip_edges", "strip_nodes",  # noqa: F821
                                             "regions", "etis_nodes", "crossings", "segments"]}  # fmt: skip
    paths |= {f"nuts_{v}": snakemake.input[f"nuts_{v}"] for v in versions}  # noqa: F821
    paths["weights"] = {e: snakemake.input[f"weight_{e}"] for e in epochs}  # noqa: F821
    main(paths, snakemake.wildcards.country, snakemake.params.codes, snakemake.params.routing,  # noqa: F821
         snakemake.params.reference_year, versions, snakemake.output.vkm)  # noqa: F821  # fmt: skip
