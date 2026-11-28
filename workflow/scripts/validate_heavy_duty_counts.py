"""Diagnostic: heavy-duty trucks per day on the road network vs traffic counts, one country and year.

Count data are not part of the module: the user provides them in a common format
(MULTIYEAR_PLAN.md §6.10, H8d, step 6):

- `counts` (GeoParquet, any CRS): one row per count point (Point) or road section
  (LineString); columns `road` (road number, e.g. "A 1", "M6", "N-II"; matched to the OSM
  `ref`, ignoring case, spaces and hyphens; empty: nearest road), `group` (label used in the
  report, e.g. "motorway"), `trucks_per_day` (annual average, both directions), and for
  sections optionally `length_km`; optionally `corridor` (road identifier for grouping counts
  into corridors when `road` is empty or not an OSM road number; default: `road`).
- `road_vkm` (CSV, may be header only): reference vkm per road group; columns `group`, `vkm`,
  `classes` (OSM classes of the group, separated by ";"), `toll` ("yes": tolled roads only,
  "no": untolled only, empty: both), `source`. With `classes` empty, the group is a group of
  count sections: the model vkm is summed over its matched sections (e.g. toll motorways as
  in the counts' year, when OSM tolls have changed since).

The model value on a road is the year's truck-km per edge (routed long-haul and
international, walked short-haul, each scaled to the country's level as in the allocation)
divided by the edge length and 365. Points take the nearest edge with the road number within
`POINT_BUFFER_M` (and the nearest opposite carriageway when the road is split); sections take
every edge with the road number within `SECTION_BUFFER_M`, by the share of the edge inside.
Counts usually cover all vehicles over 3.5 t; the model is in the scope of the freight survey.
"""

import logging

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shapely  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize  # noqa: E402
from plot_heavy_duty_allocation import edge_factors  # noqa: E402

LOGGER = logging.getLogger(__name__)

POINT_BUFFER_M = 150.0
SECTION_BUFFER_M = 75.0
SURFACE, TEXT, TEXT_2, MUTED, GRID = (
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#8a8984",
    "#e4e3df",
)
GROUP_COLOURS = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
]  # categorical slots 1-4, fixed order
FLOW = LinearSegmentedColormap.from_list(
    "flow", ["#d6e6f7", "#93bfe9", "#2a78d6", "#123f78", "#0b2447"]
)
RATIO = LinearSegmentedColormap.from_list(
    "ratio", ["#1f5fae", "#8fb7ea", "#e9e8e4", "#f4ab86", "#c8461c"]
)


def normalise_ref(ref) -> str:
    """Road number without case, spaces and hyphens ("A 1" -> "A1", "n-ii" -> "NII")."""
    return (
        ""
        if ref is None or (isinstance(ref, float) and np.isnan(ref))
        else str(ref).upper().replace(" ", "").replace("-", "")
    )


def edge_refs(refs: pd.Series) -> list[set]:
    """Set of normalised road numbers of each edge (OSM `ref` may list several, ";"-separated)."""
    return [
        {normalise_ref(r) for r in str(x).split(";")} if isinstance(x, str) else set()
        for x in refs
    ]


def candidates(
    geoms: gpd.GeoSeries,
    roads: gpd.GeoDataFrame,
    refs: list[set],
    wanted: pd.Series,
    buffer_m: float,
) -> pd.DataFrame:
    """Edges within buffer_m of each count, with its road number if it has one: (count, edge)."""
    zones = gpd.GeoDataFrame(geometry=geoms.buffer(buffer_m), crs=roads.crs)
    hit = gpd.sjoin(zones, roads[["geometry"]], predicate="intersects")
    pairs = pd.DataFrame(
        {"count": hit.index.to_numpy(), "edge": hit["index_right"].to_numpy()}
    )
    want = wanted.to_numpy()[pairs["count"].to_numpy()]
    ok = [w == "" or w in refs[e] for w, e in zip(want, pairs["edge"], strict=True)]
    return pairs[ok].reset_index(drop=True)


def match_points(
    points: gpd.GeoSeries,
    wanted: pd.Series,
    roads: gpd.GeoDataFrame,
    refs: list[set],
    aadt: np.ndarray,
) -> np.ndarray:
    """Model trucks per day at count points: nearest edge, + the opposite carriageway of a split road."""
    pairs = candidates(points, roads, refs, wanted, POINT_BUFFER_M)
    out = np.full(len(points), np.nan)
    oneway = roads["oneway"].to_numpy()
    geoms = roads.geometry.to_numpy()
    for i, group in pairs.groupby("count"):
        edges = group["edge"].to_numpy()
        order = edges[np.argsort(shapely.distance(geoms[edges], points.iat[i]))]
        first = order[0]
        value = aadt[first]
        if oneway[first] != 0:
            c0 = shapely.get_coordinates(geoms[first])
            for j in order[1:]:
                c1 = shapely.get_coordinates(geoms[j])
                if (
                    oneway[j] != 0
                    and np.dot(c0[-1] - c0[0], c1[-1] - c1[0])
                    * oneway[j]
                    * oneway[first]
                    < 0
                ):
                    value += aadt[j]
                    break
        out[i] = value
    return out


def match_sections(sections: gpd.GeoSeries, wanted: pd.Series, length_km: np.ndarray, roads: gpd.GeoDataFrame, refs: list[set],
                   vkm: np.ndarray) -> np.ndarray:  # fmt: skip
    """Model trucks per day on count sections: vkm of the edges inside / section length / 365."""
    pairs = candidates(sections, roads, refs, wanted, SECTION_BUFFER_M)
    out = np.full(len(sections), np.nan)
    if not len(pairs):
        return out
    zones = sections.buffer(SECTION_BUFFER_M).to_numpy()
    e = pairs["edge"].to_numpy()
    inside = shapely.length(
        shapely.intersection(
            roads.geometry.to_numpy()[e], zones[pairs["count"].to_numpy()]
        )
    )
    share = np.clip(inside / roads["length_m"].to_numpy()[e], 0, 1)
    total = np.bincount(
        pairs["count"].to_numpy(), weights=vkm[e] * share, minlength=len(sections)
    )
    matched = np.bincount(pairs["count"].to_numpy(), minlength=len(sections)) > 0
    out[matched] = total[matched] / length_km[matched] / 365
    return out


def metrics(table: pd.DataFrame) -> pd.DataFrame:
    """Model / count per group: median, P10, P90, correlation of logs, share within x1.5 (by length for sections)."""
    rows = {}
    for name, g in [*table.groupby("group", sort=False), ("all", table)]:
        ok = g[(g["model"] > 0) & (g["count"] > 0)]
        if not len(ok):
            continue
        ratio = ok["model"] / ok["count"]
        w = (
            ok["length_km"]
            if ok["length_km"].notna().all()
            else pd.Series(1.0, index=ok.index)
        )
        close = (ratio > 1 / 1.5) & (ratio < 1.5)
        rows[name] = {
            "counts": len(g),
            "matched": len(ok),
            "median": ratio.median(),
            "p10": ratio.quantile(0.1),
            "p90": ratio.quantile(0.9),
            "log_r": np.corrcoef(np.log(ok["model"]), np.log(ok["count"]))[0, 1]
            if len(ok) > 2
            else np.nan,
            "within_x1.5": w[close].sum() / w.sum(),
        }
    return pd.DataFrame(rows).T.rename_axis("group")


def road_vkm_table(
    reference: pd.DataFrame,
    roads: pd.DataFrame,
    classes: list[str],
    vkm: np.ndarray,
    table: pd.DataFrame,
) -> pd.DataFrame:
    """Model vkm of each reference road group (edges of its classes, tolled or not; or its count sections)."""
    rows = []
    for r in reference.itertuples():
        if pd.isna(r.classes) or not str(r.classes).strip():
            s = table[
                (table["group"] == r.group)
                & (table["model"] > 0)
                & table["length_km"].notna()
            ]
            if not len(s):
                raise ValueError(
                    f"road_vkm group {r.group!r} has no classes and no matched count sections."
                )
            rows.append(
                {
                    "group": r.group,
                    "reference": float(r.vkm),
                    "model": (s["model"] * s["length_km"]).sum() * 365,
                    "source": r.source,
                }
            )
            continue
        wanted = [
            classes.index(c.strip()) for c in str(r.classes).split(";") if c.strip()
        ]
        sel = np.isin(roads["cls"].to_numpy(), wanted)
        toll = str(r.toll).strip().lower() if pd.notna(r.toll) else ""
        if toll in ("yes", "no"):
            sel &= roads["toll"].to_numpy() == (toll == "yes")
        rows.append(
            {
                "group": r.group,
                "reference": float(r.vkm),
                "model": vkm[sel].sum(),
                "source": r.source,
            }
        )
    out = pd.DataFrame(rows, columns=["group", "reference", "model", "source"])
    if len(out):
        out["reference_share"] = out["reference"] / out["reference"].sum()
        out["model_share"] = out["model"] / out["model"].sum()
    return out


def read_counts(path, crs) -> gpd.GeoDataFrame:
    """User counts in the grid CRS, checked."""
    counts = gpd.read_parquet(path).to_crs(crs)
    missing = {"road", "group", "trucks_per_day"} - set(counts.columns)
    if missing:
        raise ValueError(
            f"{path}: missing columns {sorted(missing)} (see validate_heavy_duty_counts.py)."
        )
    if "length_km" not in counts:
        counts["length_km"] = np.nan
    lines = counts.geom_type.isin(["LineString", "MultiLineString"]).to_numpy()
    counts.loc[lines & counts["length_km"].isna().to_numpy(), "length_km"] = (
        counts.length[lines & counts["length_km"].isna().to_numpy()] / 1e3
    )
    return counts[counts["trucks_per_day"] > 0].reset_index(drop=True)


def draw(table: gpd.GeoDataFrame, roads: gpd.GeoDataFrame, aadt: np.ndarray, border: gpd.GeoDataFrame, stats: pd.DataFrame,
         road_vkm: pd.DataFrame, country: str, year: int, out_path):  # fmt: skip
    """Four panels: model flows, model / count map, scatter by group, vkm by road group."""
    plt.rcParams.update(
        {
            "font.size": 9,
            "text.color": TEXT,
            "axes.labelcolor": TEXT_2,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
        }
    )
    fig = plt.figure(figsize=(15, 14), facecolor=SURFACE)
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.35, 1],
        hspace=0.22,
        wspace=0.12,
        left=0.04,
        right=0.97,
        top=0.9,
        bottom=0.05,
    )
    groups = list(dict.fromkeys(table["group"]))
    colour = {g: GROUP_COLOURS[i % len(GROUP_COLOURS)] for i, g in enumerate(groups)}

    def base(ax, title, subtitle):
        border.plot(ax=ax, color="#f3f2ef", zorder=0)
        border.boundary.plot(ax=ax, color=MUTED, linewidth=0.6)
        ax.set_axis_off()
        ax.set_aspect("equal")
        ax.set_title(
            title, loc="left", fontsize=11, fontweight="bold", color=TEXT, pad=16
        )
        ax.text(
            0,
            1.005,
            subtitle,
            transform=ax.transAxes,
            fontsize=8.5,
            color=TEXT_2,
            va="bottom",
        )

    # a. Model flows on the main roads.
    ax = fig.add_subplot(gs[0, 0])
    base(
        ax,
        f"a  Model, {year}",
        "Heavy-duty trucks per day on the OSM roads (motorway, trunk, primary)",
    )
    main = (roads["cls"].to_numpy() <= 2) & (aadt > 0)
    v = aadt[main]
    order = np.argsort(v)
    lo, hi = max(np.percentile(v, 5), 1.0), np.percentile(v, 99.9)
    norm = LogNorm(vmin=lo, vmax=hi)
    width = 0.15 + 2.2 * np.clip(np.log(v[order] / lo) / np.log(hi / lo), 0, 1) ** 2
    ax.add_collection(LineCollection([shapely.get_coordinates(g) for g in roads.geometry.to_numpy()[main][order]],
                                     colors=FLOW(norm(v[order])), linewidths=width, capstyle="round"))  # fmt: skip
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=FLOW),
        ax=ax,
        orientation="horizontal",
        fraction=0.03,
        pad=0.01,
        aspect=40,
    )
    cb.set_label("trucks per day (both directions, annual average)", color=TEXT_2)
    cb.outline.set_visible(False)

    # b. Model / count.
    ax = fig.add_subplot(gs[0, 1])
    base(
        ax,
        "b  Model / count",
        f"{len(table):,} counts, {int((table['model'] > 0).sum()):,} matched to a road; blue: model too low",
    )
    rnorm = Normalize(vmin=-3, vmax=3)
    ok = table[(table["model"] > 0)]
    ratio = np.log2(ok["model"] / ok["count"])
    lines = ok.geom_type.isin(["LineString", "MultiLineString"]).to_numpy()
    if lines.any():
        ok[lines].plot(ax=ax, color=RATIO(rnorm(ratio[lines])), linewidth=1.6)
    if (~lines).any():
        ax.scatter(
            ok.geometry.x[~lines],
            ok.geometry.y[~lines],
            c=ratio[~lines],
            cmap=RATIO,
            norm=rnorm,
            s=14,
            edgecolors=SURFACE,
            linewidths=0.3,
            zorder=3,
        )
    unmatched = table[~(table["model"] > 0)]
    if len(unmatched):
        unmatched.representative_point().plot(
            ax=ax, color=MUTED, markersize=3, zorder=2
        )
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=rnorm, cmap=RATIO), ax=ax, orientation="horizontal", fraction=0.03, pad=0.01, aspect=40,
                      ticks=[-3, -2, -1, 0, 1, 2, 3])  # fmt: skip
    cb.ax.set_xticklabels(["1/8", "1/4", "1/2", "1", "2", "4", "8"])
    cb.set_label("model / count (grey dots: not matched)", color=TEXT_2)
    cb.outline.set_visible(False)

    # c. Scatter.
    ax = fig.add_subplot(gs[1, 0])
    lo, hi = max(table["count"].min() * 0.8, 5), table["count"].max() * 1.3
    ax.fill_between(
        [lo, hi],
        [lo / 2, hi / 2],
        [lo * 2, hi * 2],
        color=GRID,
        alpha=0.6,
        lw=0,
        label="within ×2",
    )
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1)
    text = []
    for g in groups:
        s = ok[ok["group"] == g]
        ax.scatter(
            s["count"], s["model"], s=9, color=colour[g], alpha=0.75, lw=0, label=g
        )
        if g in stats.index:
            m = stats.loc[g]
            text.append(
                f"{g}: n {int(m['matched'])}, median {m['median']:.2f}, log r {m['log_r']:.2f}, within ×1.5 {m['within_x1.5']:.0%}"
            )
    ax.text(
        0.02,
        0.98,
        "\n".join(text),
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        color=TEXT,
    )
    ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi))
    ax.set_xlabel("counted trucks per day")
    ax.set_ylabel("model trucks per day")
    ax.set_title(
        "c  Model vs count", loc="left", fontsize=11, fontweight="bold", color=TEXT
    )
    ax.grid(color=GRID, lw=0.6)
    ax.set_facecolor(SURFACE)
    for side in ax.spines.values():
        side.set_color(GRID)
    ax.legend(loc="lower right", frameon=False, fontsize=8)

    # d. vkm by road group.
    ax = fig.add_subplot(gs[1, 1])
    ax.set_title(
        "d  Vehicle-km by road group",
        loc="left",
        fontsize=11,
        fontweight="bold",
        color=TEXT,
    )
    ax.set_facecolor(SURFACE)
    for side in ax.spines.values():
        side.set_color(GRID)
    if len(road_vkm):
        y = np.arange(len(road_vkm))
        ax.barh(
            y - 0.2,
            road_vkm["reference"] / 1e9,
            height=0.36,
            color="#8a8984",
            label="reference",
        )
        ax.barh(
            y + 0.2,
            road_vkm["model"] / 1e9,
            height=0.36,
            color=GROUP_COLOURS[0],
            label="model",
        )
        for yi, r in zip(y, road_vkm.itertuples(), strict=True):
            share = (
                f" ({r.reference_share:.0%} | {r.model_share:.0%} of the groups)"
                if len(road_vkm) > 1
                else ""
            )
            ax.text(
                max(r.reference, r.model) / 1e9 * 1.02,
                yi,
                f"{r.reference / 1e9:.2f} | {r.model / 1e9:.2f} bn{share}",
                va="center",
                fontsize=8.5,
            )
            ax.text(
                0,
                yi - 0.43,
                f"{r.group}  ·  {r.source}",
                va="bottom",
                fontsize=8.5,
                color=TEXT,
            )
        ax.set_yticks([])
        ax.set_ylim(len(road_vkm) - 0.5, -0.8)
        ax.set_xlim(0, (road_vkm[["reference", "model"]].to_numpy().max() / 1e9) * 1.7)
        ax.set_xlabel("bn vehicle-km (reference | model)")
        ax.legend(loc="lower right", frameon=False, fontsize=8)
        ax.tick_params(length=0)
    else:
        ax.set_axis_off()
        ax.text(
            0.02,
            0.9,
            "No reference vkm by road group provided (road_vkm.csv is empty).",
            transform=ax.transAxes,
            color=TEXT_2,
        )
    fig.suptitle(
        f"{country} {year}: heavy-duty trucks on the road network vs traffic counts",
        x=0.04,
        ha="left",
        fontsize=14,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(0.04, 0.935, "Model: freight-survey scope (national levels on the routed and walked road keys). "
             "Counts: user-provided, usually all vehicles over 3.5 t. Counts are not used by the model.", fontsize=9.5, color=TEXT_2)  # fmt: skip
    fig.savefig(out_path, dpi=140, facecolor=SURFACE)
    plt.close(fig)


def road_model(paths: dict, country: str, year: int):
    """Country edges with the year's truck-km (vkm) and trucks per day (aadt) per edge."""
    roads = gpd.read_parquet(
        paths["edges"], columns=["cls", "oneway", "ref", "toll", "length_m", "geometry"]
    )
    long = pd.read_parquet(paths["long"])
    short = pd.read_parquet(paths["short"])
    levels = (
        pd.read_parquet(paths["levels"])
        .set_index(["country_id", "year"])
        .loc[(country, year)]
    )
    f_dom, f_int, f_short = edge_factors(levels, long, short)
    vkm = (
        f_dom * long["long_dom"].to_numpy()
        + f_int * long["long_int"].to_numpy()
        + f_short * short["short"].to_numpy()
    )
    aadt = vkm / (roads["length_m"].to_numpy() / 1e3) / 365
    LOGGER.info("%s %d: %.2f bn vkm on the roads (level %.2f).", country, year, vkm.sum() / 1e9,
                (levels["L_long"] + levels["L_int"] + levels["L_short"]) / 1e9)  # fmt: skip
    return roads, vkm, aadt


def model_at_counts(
    counts: gpd.GeoDataFrame, roads: gpd.GeoDataFrame, vkm: np.ndarray, aadt: np.ndarray
) -> gpd.GeoDataFrame:
    """Counts with the model's trucks per day at each (NaN: no edge matched)."""
    refs = edge_refs(roads["ref"])
    wanted = counts["road"].map(normalise_ref)
    model = np.full(len(counts), np.nan)
    lines = counts.geom_type.isin(["LineString", "MultiLineString"]).to_numpy()
    if (~lines).any():
        idx = np.flatnonzero(~lines)
        model[idx] = match_points(
            counts.geometry.iloc[idx].reset_index(drop=True),
            wanted.iloc[idx].reset_index(drop=True),
            roads,
            refs,
            aadt,
        )
    if lines.any():
        idx = np.flatnonzero(lines)
        model[idx] = match_sections(counts.geometry.iloc[idx].reset_index(drop=True), wanted.iloc[idx].reset_index(drop=True),
                                    counts["length_km"].to_numpy()[idx], roads, refs, vkm)  # fmt: skip
    corridor = counts["corridor"] if "corridor" in counts else counts["road"]
    return counts[["group", "road", "length_km", "geometry"]].assign(
        corridor=corridor.to_numpy(),
        count=counts["trucks_per_day"].to_numpy(),
        model=model,
    )


def main(
    paths: dict, country: str, year: int, classes: list[str], out_figure, out_metrics
):
    """Write the validation figure and metrics."""
    roads, vkm, aadt = road_model(paths, country, year)
    table = model_at_counts(read_counts(paths["counts"], roads.crs), roads, vkm, aadt)
    stats = metrics(table)
    reference = pd.read_csv(paths["road_vkm"], dtype={"toll": str, "classes": str})
    road_vkm = road_vkm_table(reference, roads, classes, vkm, table)
    for name, m in stats.iterrows():
        LOGGER.info("%s: %d of %d matched; model / count median %.2f (P10 %.2f, P90 %.2f), log r %.2f, within x1.5 %.0f%%.",
                    name, m["matched"], m["counts"], m["median"], m["p10"], m["p90"], m["log_r"], 100 * m["within_x1.5"])  # fmt: skip
    for r in road_vkm.itertuples():
        LOGGER.info(
            "%s: reference %.2f, model %.2f bn vkm (shares %.1f%% | %.1f%%).",
            r.group,
            r.reference / 1e9,
            r.model / 1e9,
            100 * r.reference_share,
            100 * r.model_share,
        )
    out = pd.concat([stats.reset_index().assign(kind="counts"),
                     road_vkm.rename(columns={"reference": "reference_vkm", "model": "model_vkm"}).assign(kind="road_vkm")], ignore_index=True)  # fmt: skip
    out.insert(0, "year", year)
    out.insert(0, "country_id", country)
    out.to_csv(out_metrics, index=False)
    border = gpd.read_parquet(paths["polygons"]).set_index("country_id").loc[[country]]
    draw(table, roads, aadt, border, stats, road_vkm, country, year, out_figure)


if __name__ == "__main__":
    logging.basicConfig(
        filename=snakemake.log[0],
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )  # noqa: F821
    main(
        paths=dict(snakemake.input.items()),  # noqa: F821
        country=snakemake.wildcards.country,  # noqa: F821
        year=int(snakemake.wildcards.year),  # noqa: F821
        classes=snakemake.params.classes,  # noqa: F821
        out_figure=snakemake.output.figure,  # noqa: F821
        out_metrics=snakemake.output.metrics,  # noqa: F821
    )
