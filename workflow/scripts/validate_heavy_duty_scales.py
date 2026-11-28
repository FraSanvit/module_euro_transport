"""Diagnostic: at which spatial scale is the road-network allocation reliable? One country and year.

Same user-provided counts as `validate_heavy_duty_counts` (MULTIYEAR_PLAN.md §6.10, H8d). The
model / count ratio is computed for single counts and for counts summed over road corridors
(road number within a NUTS-2 region), NUTS-3 and NUTS-2 regions (sections weighted by their
length). The national ratio (survey scope vs counted vehicles) is divided out first, so only
the spatial pattern is tested. Two measures per level: the typical error factor
2^median|log2 ratio| and the correlation of logs.

Null model: the model values are shuffled among counts of the same group (road type), 200
times. Summing reduces any random error; the model has spatial skill at a level where its
error is below the null's.

Optional census (`link_vkm`, GeoParquet points with `vkm` and `group`): measured vkm on every
link of a road network (e.g. DfT AADF, counted and estimated links), compared per region with
the model's vkm on the OSM classes of the group (`road_vkm.csv`) and with a naive baseline
that spreads the same total by road length.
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
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from prepare_heavy_duty_etisplus_keys import cell_index  # noqa: E402
from validate_heavy_duty_counts import model_at_counts, read_counts, road_model  # noqa: E402

LOGGER = logging.getLogger(__name__)

LEVELS = ["count", "corridor", "NUTS-3", "NUTS-2"]
MIN_COUNTS = 3  # counts per corridor or region
DRAWS = 200
SURFACE, TEXT, TEXT_2, MUTED, GRID = (
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#8a8984",
    "#e4e3df",
)
MODEL, CENSUS, NULL, BASELINE = "#2a78d6", "#eb6834", "#8a8984", "#b9b8b3"
RATIO = LinearSegmentedColormap.from_list(
    "ratio", ["#1f5fae", "#8fb7ea", "#e9e8e4", "#f4ab86", "#c8461c"]
).with_extremes(bad=SURFACE)


def region_codes(
    x: np.ndarray, y: np.ndarray, raster: np.ndarray, codes: np.ndarray, transform
) -> np.ndarray:
    """NUTS-3 code at each point ("" outside)."""
    row, col = cell_index(x, y, transform, raster.shape)
    index = np.where(row >= 0, raster[np.maximum(row, 0), np.maximum(col, 0)], -1)
    return np.where(index >= 0, codes[np.maximum(index, 0)], "")


def units(table: pd.DataFrame) -> dict[str, np.ndarray]:
    """Unit label of each count at each level (corridor: None without a corridor or road number)."""
    corridor = table["corridor"].fillna("").astype(str).str.strip()
    return {
        "count": np.arange(len(table)).astype(str),
        "corridor": np.where(corridor != "", corridor + "|" + table["nuts2"], None),
        "NUTS-3": table["nuts3"].to_numpy(),
        "NUTS-2": table["nuts2"].to_numpy(),
    }


def scale_errors(
    count: np.ndarray,
    model: np.ndarray,
    weight: np.ndarray,
    labels: dict[str, np.ndarray],
) -> dict[str, tuple[float, float, int]]:
    """Per level: error factor, correlation of logs, number of units (model scaled to the overall ratio)."""
    k = (model * weight).sum() / (count * weight).sum()
    out = {}
    for level, lab in labels.items():
        df = pd.DataFrame(
            {"u": lab, "c": count * weight, "m": model * weight / k, "n": 1}
        )
        g = df.groupby("u").sum()
        if level != "count":
            g = g[g["n"] >= MIN_COUNTS]
        if len(g) < 3:
            out[level] = (np.nan, np.nan, len(g))
            continue
        lr = np.log2(g["m"] / g["c"])
        out[level] = (
            2 ** np.median(np.abs(lr)),
            np.corrcoef(np.log(g["m"]), np.log(g["c"]))[0, 1],
            len(g),
        )
    return out


def null_errors(
    count, model, weight, groups, labels, draws: int, seed: int = 0
) -> pd.DataFrame:
    """Scale errors of models shuffled within groups: rows draw x level."""
    rng = np.random.default_rng(seed)
    rows = []
    idx = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    for d in range(draws):
        shuffled = model.copy()
        for i in idx:
            shuffled[i] = model[rng.permutation(i)]
        for level, (f, r, n) in scale_errors(count, shuffled, weight, labels).items():
            rows.append(
                {"draw": d, "level": level, "factor": f, "log_r": r, "units": n}
            )
    return pd.DataFrame(rows)


def census_errors(link: gpd.GeoDataFrame, reference: pd.DataFrame, roads: gpd.GeoDataFrame, vkm: np.ndarray, classes: list[str],
                  raster, codes, transform) -> pd.DataFrame:  # fmt: skip
    """Per region: census vkm, model vkm on the group's classes, and road length of those classes."""
    groups = reference.dropna(subset=["classes"])
    groups = groups[groups["classes"].astype(str).str.strip() != ""]
    link = link[link["group"].isin(groups["group"])]
    if not len(link):
        return pd.DataFrame()
    wanted = sorted(
        {
            classes.index(c.strip())
            for cs in groups["classes"]
            for c in str(cs).split(";")
            if c.strip()
        }
    )
    sel = np.isin(roads["cls"].to_numpy(), wanted)
    mid = shapely.line_interpolate_point(
        roads.geometry.to_numpy()[sel], 0.5, normalized=True
    )
    edge_region = region_codes(
        shapely.get_x(mid), shapely.get_y(mid), raster, codes, transform
    )
    pts = link.geometry.representative_point()
    link_region = region_codes(
        pts.x.to_numpy(), pts.y.to_numpy(), raster, codes, transform
    )
    out = pd.DataFrame({
        "census": pd.Series(link["vkm"].to_numpy()).groupby(link_region).sum(),
        "model": pd.Series(vkm[sel]).groupby(edge_region).sum(),
        "length": pd.Series(roads["length_m"].to_numpy()[sel]).groupby(edge_region).sum(),
    })  # fmt: skip
    out = out[(out.index != "") & (out["census"] > 0)].fillna(0.0)
    return out.rename_axis("nuts3")


def census_scale(table: pd.DataFrame) -> pd.DataFrame:
    """Error factor and correlation of logs at NUTS-3 and NUTS-2: model and road-length baseline, as shares."""
    rows = []
    for level, key in [
        ("NUTS-3", table.index.str[:5]),
        ("NUTS-2", table.index.str[:4]),
    ]:
        g = table.groupby(key).sum()
        for name in ["model", "length"]:
            share = g[name] / g[name].sum() * g["census"].sum()
            ok = (share > 0) & (g["census"] > 0)
            lr = np.log2(share[ok] / g["census"][ok])
            rows.append({"level": level, "series": name, "factor": 2 ** np.median(np.abs(lr)),
                         "log_r": np.corrcoef(np.log(share[ok]), np.log(g["census"][ok]))[0, 1], "units": int(ok.sum())})  # fmt: skip
    return pd.DataFrame(rows)


def draw(
    country,
    year,
    level_k,
    model_err,
    null,
    census,
    census_tab,
    table,
    labels,
    raster,
    codes,
    border,
    transform,
    out_path,
):
    """Six panels: error vs scale, correlation vs scale, NUTS-3 ratio map, NUTS-3 scatter, census scatter, findings."""
    plt.rcParams.update(
        {
            "font.size": 9,
            "text.color": TEXT,
            "axes.labelcolor": TEXT_2,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
        }
    )
    fig = plt.figure(figsize=(17, 11), facecolor=SURFACE)
    gs = fig.add_gridspec(
        2, 3, hspace=0.32, wspace=0.22, left=0.05, right=0.98, top=0.87, bottom=0.06
    )
    x = np.arange(len(LEVELS))

    def style(ax, title):
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TEXT)
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, lw=0.6)
        for side in ax.spines.values():
            side.set_color(GRID)

    q = (
        null.groupby("level")[["factor", "log_r"]]
        .quantile([0.05, 0.5, 0.95])
        .unstack()
        .reindex(LEVELS)
    )
    for col, (key, title, ylabel) in enumerate([("factor", "a  Error shrinks with the scale", "typical error factor  2^median|log2(model / count)|"),
                                                 ("log_r", "b  Spatial pattern vs the scale", "correlation of logs (model vs count)")]):  # fmt: skip
        ax = fig.add_subplot(gs[0, col])
        style(ax, title)
        ax.fill_between(
            x,
            q[(key, 0.05)],
            q[(key, 0.95)],
            color=NULL,
            alpha=0.22,
            lw=0,
            label="shuffled model, 5–95% of 200 draws",
        )
        ax.plot(
            x,
            q[(key, 0.5)],
            color=NULL,
            lw=1.2,
            ls="--",
            label="shuffled model, median",
        )
        y = [model_err[lv][0 if key == "factor" else 1] for lv in LEVELS]
        ax.plot(x, y, color=MODEL, lw=2, marker="o", ms=7, label="model at the counts")
        for xi, yi in zip(x, y, strict=True):
            if np.isfinite(yi):
                ax.annotate(
                    f"{'×' if key == 'factor' else ''}{yi:.2f}",
                    (xi, yi),
                    textcoords="offset points",
                    xytext=(-16, 7),
                    ha="center",
                    fontsize=8.5,
                    color=MODEL,
                )
        if len(census):
            for series, colour, label, marker in [
                ("model", CENSUS, "model vs census (regions)", "s"),
                ("length", BASELINE, "road length vs census", "D"),
            ]:
                c = (
                    census[census["series"] == series]
                    .set_index("level")[key]
                    .reindex(LEVELS)
                )
                ax.plot(
                    x,
                    c,
                    color=colour,
                    lw=0,
                    marker=marker,
                    ms=7,
                    mfc=colour if series == "model" else SURFACE,
                    mec=colour,
                    mew=1.5,
                    label=label,
                )
        ax.set_xticks(x, [f"{lv}\n{model_err[lv][2]} units" for lv in LEVELS])
        ax.set_ylabel(ylabel)
        if key == "factor":
            ax.set_ylim(
                1, max(np.nanmax(q[(key, 0.95)].to_numpy()), np.nanmax(y)) * 1.12
            )
        else:
            ax.set_ylim(min(0, np.nanmin(q[(key, 0.05)].to_numpy())) - 0.05, 1.02)
        ax.legend(
            loc="upper right" if key == "factor" else "lower right",
            frameon=False,
            fontsize=7.5,
        )

    # c. NUTS-3 ratio map.
    ax = fig.add_subplot(gs[0, 2])
    w = table["weight"].to_numpy()
    g = (
        pd.DataFrame(
            {
                "u": labels["NUTS-3"],
                "c": table["count"] * w,
                "m": table["model"] * w / level_k,
                "n": 1,
                "w": w,
            }
        )
        .groupby("u")
        .sum()
    )
    g = g[g["n"] >= MIN_COUNTS]
    lut = np.full(len(codes) + 1, np.nan)
    pos = {c: i for i, c in enumerate(codes)}
    for code, r in (g["m"] / g["c"]).items():
        if code in pos:
            lut[pos[code]] = np.log2(r)
    b = border.total_bounds
    r0, c0 = cell_index(np.array([b[0]]), np.array([b[3]]), transform, raster.shape)
    r1, c1 = cell_index(np.array([b[2]]), np.array([b[1]]), transform, raster.shape)
    sub = raster[max(r0[0], 0) : r1[0] + 1, max(c0[0], 0) : c1[0] + 1]
    img = np.where(sub >= 0, lut[np.where(sub >= 0, sub, len(codes))], np.nan)
    ext = (
        transform.c + transform.a * max(c0[0], 0),
        transform.c + transform.a * (c1[0] + 1),
        transform.f + transform.e * (r1[0] + 1),
        transform.f + transform.e * max(r0[0], 0),
    )
    norm = Normalize(-1.5, 1.5)
    border.plot(ax=ax, color="#f3f2ef", zorder=0)
    ax.imshow(img, extent=ext, cmap=RATIO, norm=norm, interpolation="nearest", zorder=1)
    border.boundary.plot(ax=ax, color=MUTED, lw=0.6, zorder=2)
    ax.set_xlim(b[0], b[2])
    ax.set_ylim(b[1], b[3])
    ax.set_axis_off()
    ax.set_title(
        "c  NUTS-3 regions: model / count",
        loc="left",
        fontsize=11,
        fontweight="bold",
        color=TEXT,
    )
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=RATIO),
        ax=ax,
        orientation="horizontal",
        fraction=0.04,
        pad=0.02,
        ticks=[-1.5, -1, -0.5, 0, 0.5, 1, 1.5],
    )
    cb.ax.set_xticklabels(["×0.35", "×0.5", "×0.7", "1", "×1.4", "×2", "×2.8"])
    cb.set_label(
        f"counts summed per region (≥ {MIN_COUNTS}), national ratio divided out;\nblank: too few counts",
        fontsize=8,
        color=TEXT_2,
    )
    cb.outline.set_visible(False)

    # d. Scatter: single counts and NUTS-3 sums.
    ax = fig.add_subplot(gs[1, 0])
    style(ax, "d  Single counts vs NUTS-3 sums")
    ok = (table["model"] > 0).to_numpy()
    ax.scatter(
        table["count"][ok],
        table["model"][ok] / level_k,
        s=5,
        color=NULL,
        alpha=0.35,
        lw=0,
        label="single counts (trucks per day)",
    )
    mean = g.assign(
        c=g["c"] / g["w"], m=g["m"] / g["w"]
    )  # length-weighted for sections
    ax.scatter(
        mean["c"],
        mean["m"],
        s=22,
        color=MODEL,
        lw=0.4,
        edgecolors=SURFACE,
        label="NUTS-3: mean over its counts (by length for sections)",
    )
    lo, hi = np.nanpercentile(table["count"], 0.5), table["count"].max() * 1.3
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1)
    ax.fill_between(
        [lo, hi],
        [lo / 1.5, hi / 1.5],
        [lo * 1.5, hi * 1.5],
        color=GRID,
        alpha=0.6,
        lw=0,
        label="within ×1.5",
    )
    ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi))
    ax.set_xlabel("counted trucks per day")
    ax.set_ylabel("model trucks per day (national ratio divided out)")
    ax.legend(loc="lower right", frameon=False, fontsize=7.5)

    # e. Census.
    ax = fig.add_subplot(gs[1, 1])
    style(ax, "e  Regional vkm vs a road census")
    if len(census_tab):
        t = census_tab
        model_share = t["model"] / t["model"].sum() * t["census"].sum()
        length_share = t["length"] / t["length"].sum() * t["census"].sum()
        ax.scatter(
            t["census"] / 1e6,
            length_share / 1e6,
            s=16,
            marker="D",
            facecolors=SURFACE,
            edgecolors=BASELINE,
            lw=1,
            label="road length (naive)",
        )
        ax.scatter(
            t["census"] / 1e6,
            model_share / 1e6,
            s=18,
            color=CENSUS,
            lw=0.4,
            edgecolors=SURFACE,
            label="model",
        )
        lo, hi = (t["census"] / 1e6).min() * 0.7, (t["census"] / 1e6).max() * 1.4
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1)
        ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi))
        ax.set_xlabel("census vkm per NUTS-3 region [million]")
        ax.set_ylabel("allocated vkm (same total) [million]")
        ax.legend(loc="lower right", frameon=False, fontsize=7.5)
        ax.text(
            0.02,
            0.98,
            f"{len(t)} NUTS-3 regions with census links",
            transform=ax.transAxes,
            va="top",
            fontsize=8.5,
        )
    else:
        # No census: distribution of model / count at each level.
        ax.set_title(
            "e  Model / count narrows with the scale",
            loc="left",
            fontsize=11,
            fontweight="bold",
            color=TEXT,
        )
        bins = np.linspace(-4, 4, 41)
        shades = ["#bcd4f0", "#7aa9e3", "#2a78d6", "#123f78"]
        for level, shade in zip(LEVELS, shades, strict=True):
            d = (
                pd.DataFrame(
                    {
                        "u": labels[level],
                        "c": table["count"] * w,
                        "m": table["model"] * w / level_k,
                        "n": 1,
                    }
                )
                .groupby("u")
                .sum()
            )
            if level != "count":
                d = d[d["n"] >= MIN_COUNTS]
            ax.hist(np.clip(np.log2(d["m"] / d["c"]), -4, 4), bins=bins, density=True, histtype="step", lw=2, color=shade,
                    label=f"{level} ({len(d)})")  # fmt: skip
        ax.set_xticks(
            [-4, -3, -2, -1, 0, 1, 2, 3, 4],
            ["1/16", "1/8", "1/4", "1/2", "1", "2", "4", "8", "16"],
        )
        ax.set_xlabel("model / count (national ratio divided out)")
        ax.set_ylabel("density")
        ax.legend(loc="upper right", frameon=False, fontsize=7.5)
        ax.text(
            0.02,
            0.98,
            "No road census provided (link_vkm.parquet is empty)",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
            color=TEXT_2,
        )

    # f. Findings.
    ax = fig.add_subplot(gs[1, 2])
    ax.set_axis_off()
    ax.set_title("f  Reading", loc="left", fontsize=11, fontweight="bold", color=TEXT)
    lines = [
        f"National ratio model / count: {level_k:.2f} (survey scope vs all counted vehicles > 3.5 t); divided out above.",
        "",
    ]
    for lv in LEVELS:
        f, r, n = model_err[lv]
        nf = q.loc[lv, ("factor", 0.5)]
        skill = "beats" if f < q.loc[lv, ("factor", 0.05)] else "does not beat"
        lines.append(
            f"{lv}: typical error ×{f:.2f} (shuffled ×{nf:.2f}), log r {r:.2f}; {skill} the shuffled model."
        )
    reliable = [lv for lv in LEVELS if model_err[lv][0] <= 1.3]
    lines += [
        "",
        f"Finest level with a typical error within ×1.3: {reliable[0] if reliable else 'none'}.",
    ]
    if len(census):
        c3 = census.set_index(["level", "series"])
        lines += [f"Census, NUTS-3: model ×{c3.loc[('NUTS-3', 'model'), 'factor']:.2f} (r {c3.loc[('NUTS-3', 'model'), 'log_r']:.2f}), "
                  f"road length ×{c3.loc[('NUTS-3', 'length'), 'factor']:.2f} (r {c3.loc[('NUTS-3', 'length'), 'log_r']:.2f})."]  # fmt: skip
    lines += ["", "Counts sample the traffic at their locations: summed counts test the pattern of the counted roads in a region, "
              "not its total vkm (the census does that). With few regions (NUTS-2) the shuffled model keeps each region's mix "
              "of road types and comes close: the test loses power there."]  # fmt: skip
    ax.text(
        0,
        0.98,
        "\n".join(textwrap.fill(s, 66) if s else "" for s in lines),
        transform=ax.transAxes,
        va="top",
        fontsize=8.8,
        color=TEXT,
        linespacing=1.4,
    )
    fig.suptitle(
        f"{country} {year}: at which scale is the road-network allocation reliable?",
        x=0.05,
        ha="left",
        fontsize=14,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(0.05, 0.915, "Model / count from single count locations to corridors (road number within a NUTS-2 region), NUTS-3 and NUTS-2 regions. "
             "Null: model values shuffled among counts of the same road type.", fontsize=9.5, color=TEXT_2)  # fmt: skip
    fig.savefig(out_path, dpi=140, facecolor=SURFACE)
    plt.close(fig)


def main(
    paths: dict,
    country: str,
    year: int,
    classes: list[str],
    versions: list,
    out_figure,
    out_metrics,
):
    """Write the scale figure and metrics."""
    roads, vkm, aadt = road_model(paths, country, year)
    table = model_at_counts(read_counts(paths["counts"], roads.crs), roads, vkm, aadt)
    table = table[table["model"] > 0].reset_index(drop=True)
    grid, profile = read_raster(paths["grid"])
    transform = profile["transform"]
    version = max([v for v in versions if int(v) <= year] or [min(versions)])
    raster = read_raster(paths[f"nuts_{version}"])[0]
    codes = pd.read_parquet(paths["nuts_codes"])
    codes = (
        codes[codes["version"] == str(version)].sort_values("index")["nuts"].to_numpy()
    )
    pts = table.geometry.representative_point()
    table["nuts3"] = region_codes(
        pts.x.to_numpy(), pts.y.to_numpy(), raster, codes, transform
    )
    prefix = (
        table.loc[table["nuts3"] != "", "nuts3"].str[:2].mode().iat[0]
    )  # the country's NUTS code
    table = table[table["nuts3"].str[:2] == prefix].reset_index(
        drop=True
    )  # counts across the border dropped
    table["nuts2"] = table["nuts3"].str[:4]
    table["weight"] = table["length_km"].fillna(1.0).to_numpy()
    labels = units(table)
    count, model, weight = (
        table["count"].to_numpy(),
        table["model"].to_numpy(),
        table["weight"].to_numpy(),
    )
    level_k = (model * weight).sum() / (count * weight).sum()
    model_err = scale_errors(count, model, weight, labels)
    null = null_errors(count, model, weight, table["group"].to_numpy(), labels, DRAWS)
    reference = pd.read_csv(paths["road_vkm"], dtype={"toll": str, "classes": str})
    link = gpd.read_parquet(paths["link_vkm"])
    census_tab = (
        census_errors(
            link.to_crs(roads.crs),
            reference,
            roads,
            vkm,
            classes,
            raster,
            codes,
            transform,
        )
        if len(link)
        else pd.DataFrame()
    )
    census = census_scale(census_tab) if len(census_tab) else pd.DataFrame()
    rows = []
    for lv in LEVELS:
        f, r, n = model_err[lv]
        nq = null[null["level"] == lv][["factor", "log_r"]].quantile([0.05, 0.5, 0.95])
        rows.append({"source": "counts", "level": lv, "series": "model", "factor": f, "log_r": r, "units": n,
                     "null_factor_p05": nq.loc[0.05, "factor"], "null_factor_p50": nq.loc[0.5, "factor"], "null_factor_p95": nq.loc[0.95, "factor"],
                     "null_log_r_p50": nq.loc[0.5, "log_r"]})  # fmt: skip
        LOGGER.info("%s: error x%.2f (shuffled x%.2f, P5 x%.2f), log r %.2f (shuffled %.2f), %d units.",
                    lv, f, nq.loc[0.5, "factor"], nq.loc[0.05, "factor"], r, nq.loc[0.5, "log_r"], n)  # fmt: skip
    for row in census.to_dict("records"):
        rows.append({"source": "census", **row})
        LOGGER.info(
            "census %s %s: error x%.2f, log r %.2f, %d regions.",
            row["level"],
            row["series"],
            row["factor"],
            row["log_r"],
            row["units"],
        )
    out = pd.DataFrame(rows)
    out.insert(0, "national_ratio", level_k)
    out.insert(0, "year", year)
    out.insert(0, "country_id", country)
    out.to_csv(out_metrics, index=False)
    border = gpd.read_parquet(paths["polygons"]).set_index("country_id").loc[[country]]
    draw(
        country,
        year,
        level_k,
        model_err,
        null,
        census,
        census_tab,
        table,
        labels,
        raster,
        codes,
        border,
        transform,
        out_figure,
    )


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
        versions=snakemake.params.versions,  # noqa: F821
        out_figure=snakemake.output.figure,  # noqa: F821
        out_metrics=snakemake.output.metrics,  # noqa: F821
    )
