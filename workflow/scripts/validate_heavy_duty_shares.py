"""Diagnostic: how far is the road allocation from the observed distribution of truck-km? One country and year.

The allocation spreads a national total, so its quality is the distribution, not the level:
every split below divides the same total, and each is compared with an observed
distribution of heavy-vehicle vkm over regions (MULTIYEAR_PLAN.md §6.10, H8d).

Observed distributions (user files, see `validate_heavy_duty_counts.py` for the counts):
- link census (`link_vkm`): vkm on every link of a road network (e.g. DfT AADF); the model's
  vkm on the OSM classes of the census groups (`road_vkm.csv`);
- count sections (`counts`, lines with `length_km`), where no link census is given: vkm on the
  counted network (trucks per day x length x 365); the model's trucks per day on the same
  sections;
- regional totals (`region_vkm.csv`: `region` NUTS code at any level, `vkm`, `source`, optional
  `classes`, OSM classes separated by ';'): the model's vkm and road length on those classes, or
  on all edges without them; the only reference where neither of the above is given (e.g. a
  section census without geometry summed per district).

Splits: the road model; road length (of the same classes, or of the sections); population
(the module's GHS-POP raster); GDP (Eurostat nama_10r_3gdp, or `gdp.csv`: `region`, `gdp`,
`source` where Eurostat has none, e.g. the United Kingdom), spread over its NUTS version
with population and summed over the analysis regions.

Measure: misallocated share = ½ Σ_r |share_r - observed share_r|, the share of the total
placed in the wrong region, at NUTS-3, NUTS-2 and NUTS-1.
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
from matplotlib.colors import ListedColormap, Normalize  # noqa: E402
from validate_heavy_duty_counts import model_at_counts, read_counts, road_model  # noqa: E402
from validate_heavy_duty_scales import (  # noqa: E402
    GRID,
    MODEL,
    MUTED,
    RATIO,
    SURFACE,
    TEXT,
    TEXT_2,
    census_errors,
    region_codes,
)

LOGGER = logging.getLogger(__name__)
SPLITS = ["model", "road length", "population", "GDP"]
LABEL = {
    "model": "Road model",
    "road length": "Road length",
    "population": "Population",
    "GDP": "GDP",
}
LEVELS = [("NUTS-3", 5), ("NUTS-2", 4), ("NUTS-1", 3)]
STYLE = {  # the model in colour; the simple splits in ink greys, told apart by marker and label
    "model": {"color": MODEL, "marker": "o", "lw": 2.4, "ms": 8},
    "road length": {"color": TEXT_2, "marker": "s", "lw": 1.4, "ms": 7},
    "population": {"color": MUTED, "marker": "^", "lw": 1.4, "ms": 8},
    "GDP": {"color": "#b9b8b3", "marker": "D", "lw": 1.4, "ms": 7},
}


def shares(table: pd.DataFrame, k: int) -> pd.DataFrame:
    """Columns summed over regions by the first `k` characters of the code, as shares of their totals."""
    t = table.groupby(table.index.str[:k]).sum()
    return t / t.sum()


def misallocated(table: pd.DataFrame, k: int, reference: str = "reference") -> dict:
    """½ Σ |share - reference share| per split column at code length `k`."""
    s = shares(table, k)
    return {
        c: 0.5 * float((s[c] - s[reference]).abs().sum())
        for c in table.columns
        if c != reference
    }


def spread(values: pd.Series, src: np.ndarray, src_codes: np.ndarray, weight: np.ndarray,
           dst: np.ndarray, dst_codes: np.ndarray) -> pd.Series:  # fmt: skip
    """Region values (codes of raster `src`) spread over cells by `weight` and summed per region of raster `dst`.

    Regions without weight are spread evenly over their cells; codes not in `src` are lost
    (logged).
    """
    cell = np.flatnonzero(
        (src >= 0) & np.isin(src, np.flatnonzero(np.isin(src_codes, values.index)))
    )
    region = src_codes[src.ravel()[cell]]
    w = pd.Series(np.nan_to_num(weight.ravel()[cell]))
    total = w.groupby(region).transform("sum").to_numpy()
    count = pd.Series(1.0, index=w.index).groupby(region).transform("sum").to_numpy()
    share = np.where(
        total > 0, w.to_numpy() / np.where(total > 0, total, 1.0), 1.0 / count
    )
    lost = values[~values.index.isin(region)]
    if len(lost):
        LOGGER.warning("Regions not on the raster, dropped: %s (%.1f%% of the total).",
                       sorted(lost.index), 100 * lost.sum() / values.sum())  # fmt: skip
    cell_value = values.reindex(region).to_numpy() * share
    target = dst.ravel()[cell]
    keep = target >= 0
    return pd.Series(cell_value[keep]).groupby(dst_codes[target[keep]]).sum()


def gdp_table(
    eurostat: pd.DataFrame, user: pd.DataFrame, prefix: str, year: int
) -> tuple[pd.Series, str]:
    """NUTS-3 GDP of the country: the user file if it has rows, else Eurostat (nearest year with the most regions)."""
    if len(user):
        return user.set_index("region")["gdp"].astype(float), str(
            user["source"].iloc[0]
        )
    e = eurostat[
        (eurostat["geo"].str.len() == 5) & eurostat["geo"].str.startswith(prefix)
    ].dropna(subset=["OBS_VALUE"])
    if e.empty:
        raise ValueError(
            f"No NUTS-3 GDP for {prefix} in Eurostat nama_10r_3gdp; provide gdp.csv."
        )
    n = e.groupby("TIME_PERIOD")["geo"].nunique()
    best = n[n == n.max()].index.to_numpy()
    chosen = int(best[np.argmin(np.abs(best - year))])
    e = e[e["TIME_PERIOD"] == chosen]
    return e.set_index("geo")["OBS_VALUE"].astype(
        float
    ), f"Eurostat nama_10r_3gdp {chosen}"


def best_version(codes: pd.Index, versions: dict) -> str:
    """The NUTS version whose codes overlap most with `codes` (Jaccard)."""

    def overlap(v):
        have = set(versions[v])
        return len(have & set(codes)) / len(have | set(codes))

    return max(versions, key=overlap)


def regional_table(regions: pd.DataFrame, roads: gpd.GeoDataFrame, vkm: np.ndarray,
                   edge_region: np.ndarray, classes: list[str]) -> pd.DataFrame:  # fmt: skip
    """Observed vkm per region and the model's vkm and road length on the same classes (all edges without `classes`).

    Region codes are cut to the most common code length; codes not met by any edge keep a
    model value of zero (logged).
    """
    k = int(regions["region"].str.len().mode().iat[0])
    sel = np.ones(len(roads), dtype=bool)
    if "classes" in regions and regions["classes"].notna().any():
        wanted = {c.strip() for cs in regions["classes"].dropna() for c in cs.split(";") if c.strip()}  # fmt: skip
        sel = np.isin(roads["cls"].to_numpy(), [classes.index(c) for c in wanted])
    er = pd.Series(edge_region).str[:k].to_numpy()[sel]
    keep = regions.groupby(regions["region"].str[:k])["vkm"].sum().astype(float)
    out = pd.DataFrame({
        "reference": keep,
        "model": pd.Series(vkm[sel]).groupby(er).sum(),
        "road length": pd.Series(roads["length_m"].to_numpy()[sel]).groupby(er).sum(),
    }).reindex(keep.index).fillna(0.0)  # fmt: skip
    missing = out.index[out["road length"] == 0]
    if len(missing):
        LOGGER.warning("Regional totals without model roads (other NUTS version?): %s (%.1f%% of the observed total).",
                       sorted(missing), 100 * keep[missing].sum() / keep.sum())  # fmt: skip
    return out


def label_positions(ends: dict, gap: float) -> dict:
    """End-label heights at least `gap` apart, in the order of the values (direct labels without overlap)."""
    order = sorted(ends, key=ends.get)
    out, last = {}, -np.inf
    for c in order:
        out[c] = max(ends[c], last + gap)
        last = out[c]
    return out


def draw(
    path,
    country: str,
    year: int,
    primary: str,
    tables: dict,
    maps: dict,
    notes: list[str],
) -> None:
    """Misallocated share by level, regional shares, NUTS-3 ratio maps."""
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2,
                         "ytick.color": TEXT_2, "text.color": TEXT, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})  # fmt: skip
    base = tables[primary]
    raster, codes = maps["raster"], maps["codes"]
    s3 = shares(base, 5)
    cells = np.isin(raster, np.flatnonzero(np.isin(codes, s3.index)))
    rows, cols = np.where(cells)
    win = (
        slice(max(rows.min() - 5, 0), rows.max() + 6),
        slice(max(cols.min() - 5, 0), cols.max() + 6),
    )
    sub, land = raster[win], cells[win]
    map_ratio = float(
        np.clip(1.15 * sub.shape[0] / sub.shape[1] / 1.6, 0.7, 1.15)
    )  # map row height follows the country's shape
    fig = plt.figure(figsize=(17, 6.3 + 5.2 * map_ratio))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, map_ratio], hspace=0.28, wspace=0.3)
    ax = fig.add_subplot(gs[0, :2])
    levels = [(n, k) for n, k in LEVELS if base.groupby(base.index.str[:k]).ngroups > 1]
    m = {n: misallocated(base, k) for n, k in levels}
    x = np.arange(len(levels))
    ends = {}
    for c in SPLITS:
        y = [100 * m[n][c] for n, _ in levels]
        ax.plot(x, y, **STYLE[c], mec=SURFACE, mew=1.5, zorder=3 if c == "model" else 2)
        ends[c] = y[-1]
    for c, y in label_positions(
        ends, 0.045 * max(100 * max(v.values()) for v in m.values())
    ).items():
        ax.annotate(LABEL[c], (x[-1], ends[c]), xytext=(x[-1] + 0.06, y), textcoords="data", va="center",
                    color=TEXT if c == "model" else TEXT_2, fontweight="bold" if c == "model" else "normal")  # fmt: skip
    top = 100 * max(max(v.values()) for v in m.values())
    for i, (n, _) in enumerate(levels):
        y = 100 * m[n]["model"]
        crowded = any(
            0 < 100 * m[n][c] - y < 0.12 * top for c in SPLITS if c != "model"
        )
        ax.annotate(f"{y:.0f}%", (i, y), xytext=(0, -17 if crowded and y > 0.08 * top else 11),
                    textcoords="offset points", ha="center", color=MODEL, fontweight="bold")  # fmt: skip
    units = {n: base.groupby(base.index.str[:k]).ngroups for n, k in levels}
    ax.set_xticks(x, [f"{n}\n{units[n]} regions" for n, _ in levels])
    ax.set_xlim(-0.25, len(levels) - 0.45)
    ax.set_ylim(0, None)
    ax.set_ylabel(
        f"HGV vkm placed in the wrong region\n(% of the observed total, {primary})"
    )
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(
        f"a   Misallocated share = ½ Σ |share − observed share|, {primary}",
        loc="left",
        fontsize=11,
    )

    ax = fig.add_subplot(gs[0, 2:])
    name, table = (
        ("regional totals", tables["regional totals"])
        if "regional totals" in tables
        else (primary, base)
    )
    k = min(len(table.index[0]), 3) if name == "regional totals" else 3
    s = shares(table, k).sort_values("reference")
    mb = misallocated(table, k)
    yy = np.arange(len(s))
    ax.barh(
        yy, 100 * s["reference"], height=0.62, color=GRID, label=f"Observed ({name})"
    )
    for c in ["GDP", "population", "road length", "model"]:
        st = STYLE[c]
        ax.plot(100 * s[c], yy, ls="none", marker=st["marker"], ms=st["ms"] - (0 if c == "model" else 1), color=st["color"],
                mec=SURFACE, mew=1.2, label=f"{LABEL[c]}  ({100 * mb[c]:.0f}% misallocated)", zorder=3 if c == "model" else 2)  # fmt: skip
    ax.set_yticks(yy, s.index)
    ax.set_xlabel("Share of the observed total (%)")
    ax.set_xlim(0, 100 * s.max().max() * 1.6)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    level = {5: "NUTS-3", 4: "NUTS-2", 3: "NUTS-1", 2: "NUTS-0"}[k]
    ax.set_title(
        f"b   {level} regions, {name}: observed share (bar) and each split",
        loc="left",
        fontsize=11,
    )

    norm = Normalize(-1.5, 1.5)
    m3 = misallocated(base, 5)
    for i, c in enumerate(SPLITS):
        ax = fig.add_subplot(gs[1, i])
        ratio = np.log2(s3[c] / s3["reference"]).replace([np.inf, -np.inf], np.nan)
        lut = pd.Series(codes).map(ratio).to_numpy(dtype=float)
        img = np.where(land, lut[np.maximum(sub, 0)], np.nan)
        ax.imshow(
            np.where(sub >= 0, 0.0, np.nan),
            cmap=ListedColormap([GRID]),
            interpolation="nearest",
        )
        im = ax.imshow(img, cmap=RATIO, norm=norm, interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(
            f"{'cdef'[i]}   {LABEL[c]}: {100 * m3[c]:.0f}% misallocated",
            loc="left",
            fontsize=11,
            color=MODEL if c == "model" else TEXT,
            fontweight="bold" if c == "model" else "normal",
        )
    cb = fig.colorbar(
        im,
        ax=fig.axes[-4:],
        orientation="horizontal",
        fraction=0.035,
        pad=0.02,
        aspect=60,
    )
    ticks = [-1.5, -1, -0.5, 0, 0.5, 1, 1.5]
    cb.set_ticks(ticks, labels=[f"×{2**t:.2g}" for t in ticks])
    cb.set_label(
        f"Share given to the NUTS-3 region ÷ observed share ({primary}); grey: no observation",
        color=TEXT_2,
    )
    cb.outline.set_visible(False)
    fig.suptitle(f"How far is each split from the observed distribution of HGV vkm?  {country}, {year}",
                 x=0.06, ha="left", fontsize=14, fontweight="bold", y=0.995)  # fmt: skip
    best = min((c for c in SPLITS if c != "model"), key=lambda c: m3[c])
    text = (f"Each split distributes the same total. The road model puts {100 * m3['model']:.0f}% of the observed vkm in the wrong NUTS-3 "
            f"region; the best simple split ({LABEL[best].lower()}) {100 * m3[best]:.0f}%. " + " ".join(notes))  # fmt: skip
    fig.text(
        0.06, 0.962, textwrap.fill(text, 200), color=TEXT_2, fontsize=10.5, va="top"
    )
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main(paths: dict, country: str, year: int, classes: list[str], versions: list, epochs: list,
         out_figure, out_metrics) -> None:  # fmt: skip
    """Write the share figure and metrics."""
    roads, vkm, aadt = road_model(paths, country, year)
    transform = read_raster(paths["grid"])[1]["transform"]
    all_codes = pd.read_parquet(paths["nuts_codes"])
    code_of = {
        str(v): all_codes[all_codes["version"] == str(v)]
        .sort_values("index")["nuts"]
        .to_numpy()
        for v in versions
    }
    version = str(max([v for v in versions if int(v) <= year] or [min(versions)]))
    raster = {str(v): read_raster(paths[f"nuts_{v}"])[0] for v in versions}
    nuts, codes = raster[version], code_of[version]
    epoch = min(epochs, key=lambda e: abs(int(e) - year))
    pop = read_raster(paths[f"population_{epoch}"])[0]

    mid = shapely.line_interpolate_point(
        roads.geometry.to_numpy(), 0.5, normalized=True
    )
    edge_region = region_codes(
        shapely.get_x(mid), shapely.get_y(mid), nuts, codes, transform
    )
    tables, notes = {}, []
    reference = pd.read_csv(paths["road_vkm"], dtype={"toll": str, "classes": str})
    link = gpd.read_parquet(paths["link_vkm"])
    if len(link):
        t = census_errors(
            link.to_crs(roads.crs),
            reference,
            roads,
            vkm,
            classes,
            nuts,
            codes,
            transform,
        )
        tables["link census"] = t.rename(
            columns={"census": "reference", "length": "road length"}
        )
    else:
        counts = model_at_counts(
            read_counts(paths["counts"], roads.crs), roads, vkm, aadt
        )
        sec = counts[
            counts["length_km"].notna()
            & counts["model"].notna()
            & counts.geom_type.isin(["LineString", "MultiLineString"])
        ]
        if len(sec):
            pts = sec.geometry.representative_point()
            region = region_codes(
                pts.x.to_numpy(), pts.y.to_numpy(), nuts, codes, transform
            )
            km = sec["length_km"].to_numpy()
            tables["count sections"] = pd.DataFrame({
                "reference": pd.Series(sec["count"].to_numpy() * km * 365).groupby(region).sum(),
                "model": pd.Series(sec["model"].to_numpy() * km * 365).groupby(region).sum(),
                "road length": pd.Series(km).groupby(region).sum(),
            })  # fmt: skip
            notes.append(f"Observed: {len(sec)} count sections, {km.sum():,.0f} km; road length = length of the counted sections "
                         "(it knows which roads are counted, a demanding baseline).")  # fmt: skip
    regions = pd.read_csv(paths["region_vkm"], dtype={"region": str, "classes": str})
    if len(regions):
        tables["regional totals"] = regional_table(
            regions, roads, vkm, edge_region, classes
        )
        on = (
            f" ({regions['classes'].iloc[0].replace(';', ', ')})"
            if regions.get("classes", pd.Series(dtype=str)).notna().any()
            else ""
        )
        notes.append(f"Regional totals: {regions['source'].iloc[0]}{on}.")
    if not tables:
        raise ValueError(
            f"{country}: no link census (link_vkm), no count sections with a length and no regional totals "
            "(region_vkm.csv); nothing to compare."
        )
    primary = next(iter(tables))
    base = tables[primary]
    base = base[(base.index != "") & (base["reference"] > 0)]
    prefix = base.index.str[:2].value_counts().idxmax()

    ok = nuts >= 0
    pop_r = pd.Series(pop[ok]).groupby(codes[nuts[ok]]).sum()
    gdp_values, gdp_source = gdp_table(
        pd.read_csv(paths["gdp_eurostat"]), pd.read_csv(paths["gdp"]), prefix, year
    )
    gdp_version = best_version(gdp_values.index, code_of)
    gdp_r = spread(
        gdp_values, raster[gdp_version], code_of[gdp_version], pop, nuts, codes
    )
    notes.append(
        f"GDP: {gdp_source} (NUTS {gdp_version}); population: GHS-POP {epoch}."
    )
    for name, t in tables.items():
        t = t[(t.index != "") & (t["reference"] > 0)]
        t = t[t.index.str[:2] == prefix]  # regions across the border dropped
        k = len(t.index[0])
        tables[name] = t.assign(
            population=pop_r.groupby(pop_r.index.str[:k]).sum().reindex(t.index).fillna(0.0),
            GDP=gdp_r.groupby(gdp_r.index.str[:k]).sum().reindex(t.index).fillna(0.0),
        )[["reference", *SPLITS]]  # fmt: skip

    rows = []
    for name, table in tables.items():
        for level, k in LEVELS:
            if (
                len(table.index[0]) < k
                or table.groupby(table.index.str[:k]).ngroups < 2
            ):
                continue
            m = misallocated(table, k)
            n = table.groupby(table.index.str[:k]).ngroups
            for split in SPLITS:
                rows.append({"country_id": country, "year": year, "reference": name, "level": level, "split": split,
                             "misallocated": m[split], "units": n})  # fmt: skip
            LOGGER.info("%s %s: misallocated %s (%d regions).", name, level,
                        ", ".join(f"{s} {100 * m[s]:.1f}%" for s in SPLITS), n)  # fmt: skip
    pd.DataFrame(rows).to_csv(out_metrics, index=False)
    draw(
        out_figure,
        country,
        year,
        primary,
        tables,
        {"raster": nuts, "codes": codes},
        notes,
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
        epochs=snakemake.params.epochs,  # noqa: F821
        out_figure=snakemake.output.figure,  # noqa: F821
        out_metrics=snakemake.output.metrics,  # noqa: F821
    )
