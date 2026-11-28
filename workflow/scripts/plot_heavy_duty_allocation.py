"""Diagnostic figure: heavy-duty vkm from national levels to the road network and to shapes, one year.

Summary (3 x 4 maps, MULTIYEAR_PLAN.md §6.10, H8d; `allocation.network: osm`):
  row 1, inputs: national levels, ETISplus 2019 truck trips per zone, the freight weight
         of the short-haul key, the OSM road network;
  row 2, network attribution: ETISplus trips routed on the roads (domestic, international),
         the short-haul walk, and the share of each country's vkm by road class;
  row 3, results: the three components on the 1 km grid and their sum per shape.
Zoom (1 x 4, 200 x 200 km around Benelux / Rhine-Ruhr): roads by class, routed long-haul and
walked short-haul trucks per day on each road for the year, and the 1 km total.

Maps are shown at 5 km (sums of 1 km cells), log colour scales.
"""

import logging
import textwrap

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shapely  # noqa: E402
from _raster import read_raster  # noqa: E402
from _short_haul import short_haul_key  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from prepare_heavy_duty_etisplus_keys import population_for_year  # noqa: E402
from pyproj import Transformer  # noqa: E402

LOGGER = logging.getLogger(__name__)

SURFACE, TEXT, TEXT_2, MUTED, EDGE = (
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#8a8984",
    "#d9d8d3",
)
# One hue per role, light -> dark (sequential).
RAMPS = {
    "input": ["#f1f4f9", "#9fb8dc", "#2a78d6", "#123f7a"],
    "key": ["#f4f1ec", "#d7c3a3", "#9b7a43", "#4a3514"],
    "int": ["#fdf4e1", "#f6cf7a", "#eda100", "#7a5200"],
    "long": ["#fdeee6", "#f5b08c", "#eb6834", "#7a2c0c"],
    "short": ["#eaf2fb", "#93bfe9", "#2a78d6", "#0f3a70"],
    "total": ["#eef6f1", "#8fd0ad", "#1baf7a", "#0b5a3d"],
}
# Road classes, highest first: one hue (ordinal), dark -> light, and line widths.
CLASS_COLOURS = ["#2e1f08", "#8a6430", "#bf9a62", "#dcc6a2", "#ede3d2", "#f5f0e7"]
CLASS_WIDTHS = [0.9, 0.7, 0.45, 0.3, 0.2, 0.15]
BLOCK = 5  # display cell: 5 x 5 km
ZOOM = (3.92e6, 4.12e6, 3.02e6, 3.22e6)  # x0, x1, y0, y1 (EPSG:3035)
COMPONENTS = [
    ("international", "L_int"),
    ("domestic_long", "L_long"),
    ("domestic_short", "L_short"),
]


def cmap(name):
    """Sequential colour map of a role; empty cells in the surface colour."""
    c = LinearSegmentedColormap.from_list(name, RAMPS[name])
    c.set_bad(SURFACE)
    c.set_under(SURFACE)
    return c


def block_sum(a: np.ndarray, f: int) -> np.ndarray:
    """Sum f x f blocks."""
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    return a[:h, :w].reshape(h // f, f, w // f, f).sum(axis=(1, 3))


def frame(ax, title: str, subtitle: str, wrap: int = 62):
    """Europe map frame with title and subtitle."""
    ax.set_xlim(2.5e6, 6.6e6)
    ax.set_ylim(1.35e6, 5.45e6)
    ax.set_axis_off()
    head(ax, title, subtitle, wrap)


def head(ax, title: str, subtitle: str, wrap: int = 62):
    """Panel title and wrapped subtitle above the axes."""
    ax.text(
        0,
        1.10,
        title,
        transform=ax.transAxes,
        fontsize=11,
        color=TEXT,
        fontweight="bold",
        va="bottom",
    )
    ax.text(
        0,
        1.005,
        textwrap.fill(subtitle, wrap),
        transform=ax.transAxes,
        fontsize=7.5,
        color=TEXT_2,
        va="bottom",
    )


def colorbar(ax, mappable, unit: str, box=(0.875, 0.36, 0.022, 0.36)):
    """Vertical colour bar inside the axes (default: east of the Baltic states and Romania)."""
    cax = ax.inset_axes(list(box))
    cb = plt.colorbar(mappable, cax=cax, orientation="vertical")
    cb.ax.tick_params(labelsize=6.5, colors=TEXT_2, length=2)
    cb.outline.set_visible(False)
    cb.set_label(unit, fontsize=7, color=TEXT_2, labelpad=3)


def class_legend(ax, classes: list[str], loc="lower left"):
    """Legend of the road classes."""
    handles = [
        plt.Line2D([], [], color=CLASS_COLOURS[i], linewidth=2.2)
        for i in range(len(classes))
    ]
    leg = ax.legend(handles, classes, loc=loc, fontsize=7, frameon=True, facecolor=SURFACE, edgecolor=EDGE, framealpha=0.92,
                    labelcolor=TEXT_2, handlelength=1.6)  # fmt: skip
    return leg


class Maps:
    """The grid, its countries and a raster map helper."""

    def __init__(self, grid_path, polygons_path):
        """Read the grid raster and the country polygons."""
        self.ids, self.profile = read_raster(grid_path)
        t = self.profile["transform"]
        self.t = t
        self.countries = gpd.read_parquet(polygons_path)
        self.names = self.countries["country_id"].tolist()
        f = BLOCK
        self.extent = (
            t.c,
            t.c + t.a * (self.ids.shape[1] // f) * f,
            t.f + t.e * (self.ids.shape[0] // f) * f,
            t.f,
        )

    def show(self, ax, raster, ramp, title, subtitle, unit, per_km2=True, lo=5):
        """Map a 1 km raster at 5 km on a log scale."""
        data = block_sum(
            np.where(self.ids >= 0, raster, 0.0).astype("float64"), BLOCK
        ) / (BLOCK * BLOCK if per_km2 else 1)
        positive = data[data > 0]
        vmin, vmax = np.percentile(positive, [lo, 99.8]) if positive.size else (1, 10)
        norm = LogNorm(vmin=max(vmin, 1e-12), vmax=max(vmax, vmin * 10))
        im = ax.imshow(
            np.where(data > 0, data, np.nan),
            extent=self.extent,
            cmap=cmap(ramp),
            norm=norm,
            interpolation="nearest",
        )
        self.countries.boundary.plot(ax=ax, color=EDGE, linewidth=0.3)
        frame(ax, title, subtitle)
        colorbar(ax, im, unit)


def zone_trip_ends(segments: pd.DataFrame, regions: pd.DataFrame, crs) -> pd.DataFrame:
    """Trucks per year starting or ending in each ETISplus zone (2019), at the zone centre."""
    ends = pd.concat([segments[["a", "kind", "trucks"]].rename(columns={"a": "zone"}),
                      segments[["b", "kind", "trucks"]].rename(columns={"b": "zone"})])  # fmt: skip
    ends = ends[ends["zone"] > 0].groupby("zone")["trucks"].sum()
    reg = regions.set_index("ETISPlus_Zone_ID").reindex(ends.index)
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(
        reg["Geometric_center_X"].to_numpy(), reg["Geometric_center_Y"].to_numpy()
    )
    return pd.DataFrame({"x": x, "y": y, "trucks": ends.to_numpy()}).dropna()


def edge_factors(
    levels: pd.Series, long: pd.DataFrame, short: pd.DataFrame
) -> tuple[float, float, float]:
    """Factors from the key values of a country's edges to the year's vkm (dom long, int, short)."""
    out = []
    for column, frame_, level in [
        ("long_dom", long, "L_long"),
        ("long_int", long, "L_int"),
        ("short", short, "L_short"),
    ]:
        total = frame_[column].sum()
        out.append(
            levels[level] / total if total > 0 and pd.notna(levels[level]) else 0.0
        )
    return tuple(out)


def road_summary(
    countries: list[str],
    paths: dict,
    levels: pd.DataFrame,
    classes: list[str],
    map_classes: int,
):
    """Per country: vkm of the year by road class; and the top-class road geometries for the map."""
    shares, lines, line_cls = {}, [], []
    for n, country in enumerate(countries, 1):
        edges = gpd.read_parquet(
            paths[f"edges_{country}"], columns=["cls", "length_m", "geometry"]
        )
        long = pd.read_parquet(paths[f"long_{country}"])
        short = pd.read_parquet(paths[f"short_{country}"])
        if country in levels.index:
            f_dom, f_int, f_short = edge_factors(levels.loc[country], long, short)
            vkm = (
                f_dom * long["long_dom"].to_numpy()
                + f_int * long["long_int"].to_numpy()
                + f_short * short["short"].to_numpy()
            )
            by = np.bincount(
                edges["cls"].to_numpy(), weights=vkm, minlength=len(classes)
            )
            if by.sum() > 0:
                shares[country] = by / by.sum()
        top = edges[edges["cls"] < map_classes]
        lines.extend(shapely.get_coordinates(g)[:, :2] for g in top.geometry.to_numpy())
        line_cls.append(top["cls"].to_numpy())
        LOGGER.info(
            "%s (%d/%d): %d edges, %d on the map.",
            country,
            n,
            len(countries),
            len(edges),
            len(top),
        )
    return (
        pd.DataFrame(shares, index=classes).T,
        lines,
        np.concatenate(line_cls) if line_cls else np.zeros(0, int),
    )


def zoom_edges(
    countries: list[str], paths: dict, levels: pd.DataFrame
) -> gpd.GeoDataFrame:
    """Edges inside the zoom box with the year's trucks per day (long-haul + international; short-haul)."""
    x0, x1, y0, y1 = ZOOM
    parts = []
    for country in countries:
        edges = gpd.read_parquet(
            paths[f"edges_{country}"], columns=["cls", "length_m", "geometry"]
        )
        b = edges.total_bounds
        if b[0] > x1 or b[2] < x0 or b[1] > y1 or b[3] < y0:
            continue
        sel = edges.intersects(shapely.box(x0, y0, x1, y1)).to_numpy()
        if not sel.any() or country not in levels.index:
            continue
        long = pd.read_parquet(paths[f"long_{country}"])
        short = pd.read_parquet(paths[f"short_{country}"])
        f_dom, f_int, f_short = edge_factors(levels.loc[country], long, short)
        km = edges["length_m"].to_numpy() / 1e3
        e = edges[sel].copy()
        e["long_day"] = (
            (f_dom * long["long_dom"] + f_int * long["long_int"]).to_numpy() / km
        )[sel] / 365
        e["short_day"] = (f_short * short["short"].to_numpy() / km)[sel] / 365
        parts.append(e)
    return pd.concat(parts, ignore_index=True) if parts else gpd.GeoDataFrame()


def draw_flows(ax, edges: gpd.GeoDataFrame, column: str, ramp: str, unit: str):
    """Roads coloured and widened by a flow column, strongest on top."""
    v = edges[column].to_numpy()
    keep = v > 0
    order = np.argsort(v[keep])  # strongest on top
    e, v = edges[keep].iloc[order], v[keep][order]
    lo, hi = np.percentile(v, [10, 99.9])
    norm = LogNorm(vmin=lo, vmax=hi)
    width = 0.2 + 2.6 * np.clip(np.log(v / lo) / np.log(hi / lo), 0, 1)
    lc = LineCollection([shapely.get_coordinates(g)[:, :2] for g in e.geometry.to_numpy()], colors=cmap(ramp)(norm(v)),
                        linewidths=width, capstyle="round")  # fmt: skip
    ax.add_collection(lc)
    colorbar(
        ax,
        plt.cm.ScalarMappable(cmap=cmap(ramp), norm=norm),
        unit,
        box=(0.93, 0.05, 0.025, 0.4),
    )


def summary(maps: Maps, inputs: dict, year: int, levels_all: pd.DataFrame, codes: dict, classes: list[str],
            countries: list[str], epochs: list, versions: list, out_path, zoom_path, shapes_name: str):  # fmt: skip
    """Draw and save both figures."""
    ids, prof = maps.ids, maps.profile
    lv = levels_all[levels_all["year"] == year].set_index("country_id")
    keys = {
        k: read_raster(inputs[k])[0].astype("float64")
        for k in ["road_long_dom", "road_long_int", "road_short"]
    }
    res = {
        c: read_raster(inputs[f"vkm_{c}"])[0].astype("float64") for c, _ in COMPONENTS
    }
    total = {c: lv[v].sum() / 1e9 for c, v in COMPONENTS}

    fig = plt.figure(figsize=(20, 18.6), facecolor=SURFACE)
    grid = fig.add_gridspec(
        3, 4, left=0.005, right=0.995, top=0.905, bottom=0.008, wspace=0.03, hspace=0.2
    )
    axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(4)] for r in range(3)])
    for ax in axes.flat:
        ax.set_facecolor(SURFACE)

    # 1. National levels.
    ax = axes[0, 0]
    c = maps.countries.assign(total=maps.countries["country_id"].map(lv["total"]) / 1e9)
    c["density"] = c["country_id"].map(lv["total"]) / (c.area / 1e6) / 1e3
    norm = LogNorm(vmin=c["density"].min(), vmax=c["density"].max())
    c.plot(
        column="density",
        ax=ax,
        cmap=cmap("input"),
        norm=norm,
        edgecolor=SURFACE,
        linewidth=0.4,
    )
    for _, row in c.iterrows():
        p = row.geometry.representative_point()
        if row["total"] >= 4:
            ax.text(
                p.x,
                p.y,
                f"{row['country_id']}\n{row['total']:.0f}",
                fontsize=6.5,
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
            )
    filled = lv["filled_L_dom"].astype(str).str.startswith("neighbours")
    c[c["country_id"].map(filled).fillna(False).astype(bool)].plot(
        ax=ax, facecolor="none", edgecolor=TEXT_2, hatch="////", linewidth=0.3
    )
    frame(
        ax,
        "1  National levels",
        f"{year} total per country [bn vkm]; colour: per km² of territory; hatched: domestic level filled from neighbours",
    )
    colorbar(
        ax,
        plt.cm.ScalarMappable(cmap=cmap("input"), norm=norm),
        "thousand vkm per km² of territory",
    )

    # 2. ETISplus demand per zone.
    ax = axes[0, 1]
    seg = pd.read_parquet(inputs["segments"])
    zones = zone_trip_ends(seg, pd.read_csv(inputs["regions"]), prof["crs"])
    zones = zones.sort_values("trucks")
    norm = LogNorm(vmin=zones["trucks"].quantile(0.05), vmax=zones["trucks"].max())
    maps.countries.plot(ax=ax, facecolor="#f3f2ee", edgecolor=EDGE, linewidth=0.3)
    sc = ax.scatter(zones["x"], zones["y"], s=1.5 + 40 * np.sqrt(zones["trucks"] / zones["trucks"].max()), c=zones["trucks"],
                    cmap=cmap("key"), norm=norm, linewidths=0.2, edgecolors=SURFACE)  # fmt: skip
    frame(ax, "2  Demand: ETISplus truck trips per zone",
          f"Trucks per year (2019) starting or ending in each zone, domestic and international; {len(seg):,} country segments of the ETISplus routes")  # fmt: skip
    colorbar(ax, sc, "trucks per year (2019)")

    # 3. Freight weight of the short-haul key.
    weight = population_for_year({e: inputs[f"weight_{e}"] for e in epochs}, year)
    nuts_codes = pd.read_parquet(inputs["nuts_codes"])
    short_key, _ = short_haul_key(weight, ids.astype("int32"), maps.names, {k: codes[k] for k in maps.names},
                                  pd.read_parquet(inputs["tonnes"]), {str(v): read_raster(inputs[f"nuts_{v}"])[0] for v in versions},
                                  {v: g.sort_values("index")["nuts"].tolist() for v, g in nuts_codes.groupby("version")}, year)  # fmt: skip
    maps.show(axes[0, 2], short_key, "key", "3  Freight weight",
              f"Short-haul key of {year}: built-up weight × NUTS-3 tonnes (loaded + unloaded) / 2; start of the walk and of the access trips",
              "tonnes per km² (weight where no data)")  # fmt: skip

    # 4. Road network; 8. vkm by road class.
    shares, lines, line_cls = road_summary(
        countries, inputs, lv, classes, map_classes=3
    )
    ax = axes[0, 3]
    order = np.argsort(-line_cls)  # motorways on top
    ax.add_collection(LineCollection([lines[i] for i in order], colors=[CLASS_COLOURS[k] for k in line_cls[order]],
                                     linewidths=[CLASS_WIDTHS[k] * 0.6 for k in line_cls[order]]))  # fmt: skip
    maps.countries.boundary.plot(ax=ax, color=EDGE, linewidth=0.3)
    frame(ax, "4  Road network (OpenStreetMap)",
          f"{len(classes)} classes routed and walked ({', '.join(classes)}, with links); shown: the top three")  # fmt: skip
    class_legend(ax, classes[:3], loc="upper right")

    # 5-7. Network attribution.
    maps.show(axes[1, 0], keys["road_long_dom"], "long", "5  Domestic trips routed on the roads",
              "ETISplus domestic segments by fastest path (truck speeds per class, toll penalty) from clusters of freight cells; access on all classes",
              "truck-km per km² (2019 trips)")  # fmt: skip
    maps.show(axes[1, 1], keys["road_long_int"], "int", "6  International trips routed on the roads",
              "Each country's part of the ETISplus routes, from its zones to the border crossing (60 km strip of the neighbours) or port",
              "truck-km per km² (2019 trips)")  # fmt: skip
    per_country = np.bincount(
        np.where(ids >= 0, ids, len(maps.names)).ravel(), minlength=len(maps.names) + 1
    )[: len(maps.names)]
    relative = keys["road_short"] * np.where(
        ids >= 0, per_country[np.maximum(ids, 0)], 0
    )
    maps.show(axes[1, 2], relative, "short", "7  Short-haul walk on the roads",
              "Random walk from the freight weight on directed roads (conductance by class); stops at the country's mean short trip length",
              "relative to the country mean", per_km2=False)  # fmt: skip

    ax = axes[1, 3]
    shares = shares.loc[(shares[classes[0]] + shares[classes[1]]).sort_values().index]
    left = np.zeros(len(shares))
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.03, pos.y0, pos.width - 0.04, pos.height * 0.98])
    for i, cls in enumerate(classes):
        ax.barh(
            np.arange(len(shares)),
            shares[cls],
            left=left,
            color=CLASS_COLOURS[i],
            height=0.78,
            edgecolor=SURFACE,
            linewidth=0.6,
            label=cls,
        )
        left += shares[cls].to_numpy()
    ax.set_yticks(np.arange(len(shares)), shares.index, fontsize=6.5, color=TEXT_2)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(shares) - 0.4)
    ax.set_xticks(
        [0, 0.25, 0.5, 0.75, 1],
        ["0", "25", "50", "75", "100%"],
        fontsize=7,
        color=TEXT_2,
    )
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend(ncol=len(classes), fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.07), labelcolor=TEXT_2,
              handlelength=1, columnspacing=0.8)  # fmt: skip
    head(ax, "8  Vehicle-km by road class", f"Share of each country's {year} vkm (all components) by class of the road it is attributed to; "
         "sorted by motorway + trunk share. CYP, ISL, MLT: short-haul only (long-haul on the area key)", wrap=70)  # fmt: skip

    # 9-11. Results.
    maps.show(axes[2, 0], res["international"], "int", f"9  International: {total['international']:.0f} bn vkm",
              "L_int per country over key 6", "vkm per km²")  # fmt: skip
    maps.show(axes[2, 1], res["domestic_long"], "long", f"10  Domestic long-haul: {total['domestic_long']:.0f} bn vkm",
              "L_long per country over key 5", "vkm per km²")  # fmt: skip
    maps.show(axes[2, 2], res["domestic_short"], "short", f"11  Domestic short-haul: {total['domestic_short']:.0f} bn vkm",
              "L_short (trips < 50 km) per country over key 7", "vkm per km²")  # fmt: skip

    # 12. Sum per shape.
    ax = axes[2, 3]
    annual = pd.read_parquet(inputs["annual"])
    by_shape = annual[annual["year"] == year].groupby("shape_id")["vkm"].sum()
    s = gpd.read_parquet(inputs["shapes"]).to_crs(prof["crs"])
    s["density"] = s["shape_id"].map(by_shape) / (s.area / 1e6)
    pos = s["density"][s["density"] > 0]
    norm = LogNorm(vmin=pos.quantile(0.02), vmax=pos.max())
    s.plot(
        column="density",
        ax=ax,
        cmap=cmap("total"),
        norm=norm,
        edgecolor=SURFACE,
        linewidth=0.25,
    )
    frame(ax, f"12  Sum per shape ({shapes_name}): {sum(total.values()):.0f} bn vkm",
          "Each 1 km cell to the shape containing its centre (gregor); any user shape set works")  # fmt: skip
    colorbar(ax, plt.cm.ScalarMappable(cmap=cmap("total"), norm=norm), "vkm per km²")

    fig.text(
        0.012,
        0.99,
        f"Heavy-duty vehicle-km: from national levels to the road network, {year}",
        fontsize=15,
        color=TEXT,
        fontweight="bold",
        va="top",
    )
    fig.text(0.012, 0.972, "Row 1: inputs. Row 2: attribution to the OpenStreetMap roads of each country (ETISplus 2019 trips routed; "
             "short-haul walked). Row 3: each national level spread over its key within the country, and the sum per shape. "
             "Cell = 1 km (EPSG:3035), maps shown at 5 km; log colour scales.", fontsize=8.5, color=TEXT_2, va="top")  # fmt: skip
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)

    # Zoom.
    edges = zoom_edges(countries, inputs, lv)
    t = maps.t
    x0, x1, y0, y1 = ZOOM
    r0, r1 = int((t.f - y1) / -t.e), int((t.f - y0) / -t.e)
    c0, c1 = int((x0 - t.c) / t.a), int((x1 - t.c) / t.a)
    zext = (t.c + c0 * t.a, t.c + c1 * t.a, t.f + r1 * t.e, t.f + r0 * t.e)
    fig2, axs = plt.subplots(1, 4, figsize=(20, 5.9), facecolor=SURFACE)
    for ax in axs:
        ax.set_facecolor(SURFACE)
    ax = axs[0]
    for k in sorted(edges["cls"].unique(), reverse=True):
        e = edges[edges["cls"] == k]
        ax.add_collection(
            LineCollection(
                [shapely.get_coordinates(g)[:, :2] for g in e.geometry.to_numpy()],
                colors=CLASS_COLOURS[k],
                linewidths=CLASS_WIDTHS[k] * 1.2,
            )
        )
    class_legend(ax, classes)
    head(
        ax,
        "a  Road network",
        "OpenStreetMap roads of the configured classes, cut at junctions",
    )
    draw_flows(axs[1], edges, "long_day", "long", "trucks per day")
    head(
        axs[1],
        f"b  Long-haul + international, {year}",
        "Routed truck-km per road / its length, at the year's national levels",
    )
    draw_flows(axs[2], edges, "short_day", "short", "trucks per day")
    head(
        axs[2],
        f"c  Short-haul, {year}",
        "Walked truck-km per road / its length, at the year's national level",
    )
    tot = sum(res[c] for c, _ in COMPONENTS)[r0:r1, c0:c1]
    p = tot[tot > 0]
    im = axs[3].imshow(np.where(tot > 0, tot, np.nan), extent=zext, cmap=cmap("total"), norm=LogNorm(vmin=np.percentile(p, 5), vmax=np.percentile(p, 99.9)),
                       interpolation="nearest")  # fmt: skip
    colorbar(axs[3], im, "vkm per km²", box=(0.93, 0.05, 0.025, 0.4))
    head(
        axs[3],
        f"d  Total on the 1 km grid, {year}",
        "Sum of the three components (row 3 of the summary)",
    )
    for ax in axs:
        maps.countries.boundary.plot(ax=ax, color=MUTED, linewidth=0.6, linestyle="--")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        ax.set_xlabel("")
        ax.set_ylabel("")
        for side in ax.spines.values():
            side.set_color(EDGE)
    fig2.text(
        0.008,
        0.985,
        "Zoom: Benelux and Rhine-Ruhr, 200 × 200 km",
        fontsize=13,
        color=TEXT,
        fontweight="bold",
        va="top",
    )
    fig2.subplots_adjust(left=0.005, right=0.995, top=0.8, bottom=0.02, wspace=0.03)
    fig2.savefig(zoom_path, dpi=150, facecolor=SURFACE)
    plt.close(fig2)


def main(inputs: dict, year: int, codes: dict, classes: list[str], countries: list[str], epochs: list, versions: list,
         network: str, out_path, zoom_path, shapes_name: str):  # fmt: skip
    """Write the summary and the zoom figure."""
    if network != "osm":
        raise ValueError(
            "The allocation summary figure shows the road-network allocation: set heavy_duty.allocation.network: osm."
        )
    maps = Maps(inputs["grid"], inputs["polygons"])
    levels = pd.read_parquet(inputs["levels"])
    summary(
        maps,
        inputs,
        year,
        levels,
        codes,
        classes,
        countries,
        epochs,
        versions,
        out_path,
        zoom_path,
        shapes_name,
    )


if __name__ == "__main__":
    logging.basicConfig(
        filename=snakemake.log[0],
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )  # noqa: F821
    main(
        inputs=dict(snakemake.input.items()),  # noqa: F821
        year=int(snakemake.wildcards.year),  # noqa: F821
        codes=snakemake.params.codes,  # noqa: F821
        classes=snakemake.params.classes,  # noqa: F821
        countries=snakemake.params.countries,  # noqa: F821
        epochs=snakemake.params.epochs,  # noqa: F821
        versions=snakemake.params.versions,  # noqa: F821
        network=snakemake.params.network,  # noqa: F821
        out_path=snakemake.output.figure,  # noqa: F821
        zoom_path=snakemake.output.zoom,  # noqa: F821
        shapes_name=snakemake.wildcards.shapes,  # noqa: F821
    )
