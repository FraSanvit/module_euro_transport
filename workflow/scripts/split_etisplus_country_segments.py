"""ETISplus routes cut into their parts inside each country (MULTIYEAR_PLAN.md §6.10, H8d).

One pass over the OD rows. For every country a route touches (origin or destination zone,
or an edge crossing its border), the part(s) inside the country become segments between
two endpoints: a zone of the country (zone ID) or the ETISplus node outside the country of
the crossing edge (-node ID). Writes the segments (country, a, b, kind, trucks [per year];
kind `dom` if both zones are in the country, else `int`) and the crossing edges per
country (edge, outside node, inside node). Nodes are placed in countries by the grid.
"""

import logging
import time

import geopandas as gpd
import numpy as np
import pandas as pd
from _etisplus import ETIS_TO_EUROSTAT, read_edges
from _raster import read_raster
from _road_segments import country_parts, node_countries, orient
from pyproj import Transformer

LOGGER = logging.getLogger(__name__)


def main(od_path, regions_path, edges_path, nodes_path, grid_path, polygons_path, codes: dict, flow_column, chunk_rows, out_segments, out_crossings):
    """Write the country segments and crossings."""
    t0 = time.time()
    country_ids, profile = read_raster(grid_path)
    countries = gpd.read_parquet(polygons_path)["country_id"].tolist()
    nodes = pd.read_csv(nodes_path).drop_duplicates("Network_Node_ID").set_index("Network_Node_ID")
    x, y = Transformer.from_crs("EPSG:4326", profile["crs"], always_xy=True).transform(nodes["Network_Node_X"].to_numpy(), nodes["Network_Node_Y"].to_numpy())
    node_country = pd.Series(node_countries(np.column_stack([x, y]), country_ids, profile["transform"]), index=nodes.index)
    edges = read_edges(edges_path).drop_duplicates("Network_Edge_ID").set_index("Network_Edge_ID")
    ca = node_country.reindex(edges["Network_Node_A_ID"]).fillna(-1).astype(int).to_numpy()
    cb = node_country.reindex(edges["Network_Node_B_ID"]).fillna(-1).astype(int).to_numpy()
    crossing = ca != cb
    edge_countries = {
        int(e): (int(a), int(na), int(b), int(nb))
        for e, a, na, b, nb in zip(edges.index[crossing], ca[crossing], edges["Network_Node_A_ID"].to_numpy()[crossing],
                                   cb[crossing], edges["Network_Node_B_ID"].to_numpy()[crossing], strict=True)
    }  # fmt: skip
    edge_nodes = {int(e): (int(a), int(b)) for e, a, b in zip(edges.index, edges["Network_Node_A_ID"], edges["Network_Node_B_ID"], strict=True)}
    regions = pd.read_csv(regions_path).set_index("ETISPlus_Zone_ID")
    to_iso = {geo: iso for iso, geo in codes.items()}
    zone_iso = regions["Country"].replace(ETIS_TO_EUROSTAT).map(to_iso)
    zone_country = {int(z): (countries.index(c) if isinstance(c, str) and c in countries else -1) for z, c in zone_iso.items()}
    zone_node = {int(z): int(n) for z, n in regions["Network_Node_ID"].items()}
    LOGGER.info("Border-crossing edges: %d; zones in the scope: %d of %d.", len(edge_countries), sum(c >= 0 for c in zone_country.values()), len(zone_country))
    seg = {}
    rows = skipped = 0
    columns = ["ID_origin_region", "ID_destination_region", "Edge_path_E_road", flow_column]
    for chunk in pd.read_csv(od_path, usecols=columns, chunksize=chunk_rows):
        chunk = chunk[chunk[flow_column] > 0]
        paths = chunk["Edge_path_E_road"].astype(str).str.strip("[] ").str.split(",")
        for o, d, p, f in zip(chunk["ID_origin_region"].to_numpy(), chunk["ID_destination_region"].to_numpy(), paths.to_numpy(), chunk[flow_column].to_numpy(), strict=True):  # fmt: skip
            co, cd = zone_country.get(int(o), -1), zone_country.get(int(d), -1)
            path = [int(e) for e in p if e.strip()]
            if co < 0 and cd < 0 and not any(e in edge_countries for e in path):
                continue
            rows += 1
            start, end = orient(path, int(o), int(d), zone_node, edge_nodes)
            cs, ce = (co, cd) if start == int(o) else (cd, co)
            if not path:
                parts = {co: [(int(o), int(d))]} if co >= 0 and co == cd and o != d else {}
                n_skip = 0
            else:
                parts, n_skip = country_parts(path, start, end, cs, ce, edge_countries)
            skipped += n_skip
            for c, pairs in parts.items():
                kind = "dom" if co == c and cd == c else "int"
                for a, b in pairs:
                    key = (c, a, b, kind)
                    seg[key] = seg.get(key, 0.0) + f
        LOGGER.info("%d rows used, %d segments, %.0f s.", rows, len(seg), time.time() - t0)
    out = pd.DataFrame([(countries[c], a, b, k, f) for (c, a, b, k), f in seg.items()], columns=["country", "a", "b", "kind", "trucks"])
    out.to_parquet(out_segments, index=False)
    cross = pd.DataFrame(
        [(countries[c], e, out_node, in_node) for e, (a, na, b, nb) in edge_countries.items()
         for c, out_node, in_node in [(a, nb, na), (b, na, nb)] if c >= 0],
        columns=["country", "edge", "outside_node", "inside_node"],
    )  # fmt: skip
    cross.to_parquet(out_crossings, index=False)
    LOGGER.info("Segments: %d; country parts skipped (odd crossings): %d.", len(out), skipped)
    for country, g in out.groupby("country"):
        LOGGER.info("%s: %d segments, trucks dom %.4g, int %.4g.", country, len(g), g.trucks[g.kind == "dom"].sum(), g.trucks[g.kind == "int"].sum())


if __name__ == "__main__":
    logging.basicConfig(filename=snakemake.log[0], level=logging.INFO, format="%(levelname)s %(message)s")  # noqa: F821
    main(
        od_path=snakemake.input.od_flows,  # noqa: F821
        regions_path=snakemake.input.regions,  # noqa: F821
        edges_path=snakemake.input.edges,  # noqa: F821
        nodes_path=snakemake.input.nodes,  # noqa: F821
        grid_path=snakemake.input.grid,  # noqa: F821
        polygons_path=snakemake.input.polygons,  # noqa: F821
        codes=snakemake.params.codes,  # noqa: F821
        flow_column=snakemake.params.flow_column,  # noqa: F821
        chunk_rows=snakemake.params.chunk_rows,  # noqa: F821
        out_segments=snakemake.output.segments,  # noqa: F821
        out_crossings=snakemake.output.crossings,  # noqa: F821
    )
