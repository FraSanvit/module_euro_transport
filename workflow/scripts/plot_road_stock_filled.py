"""Diagnostic plot: module road vehicle stock of one segment, coloured by how each value was obtained.

One panel per country (own y scale), one bar per year: the module stock
(`fill_national_road_stock`; heavy duty corrected to active vehicles). The bar colour
(and hatch, for values filled in the gap-filling step) tells where the value comes from:
Eurostat as reported, Eurostat with the tractors or mopeds estimated from shares, DfT or
JRC-IDEES 2023 scaled to Eurostat, interpolation, the country's own ratio to cars, or the
neighbours' ratio to cars. Lines: Eurostat registered as reported (solid) and JRC-IDEES 2023
(dashed, EU27).
"""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from plot_heavy_duty_split import SURFACE, TEXT, TEXT_2, country_order, style_axis  # noqa: E402
from plot_road_stock import TITLES  # noqa: E402

JRC_COLOR = "#7a7a7a"
SECOND = {"heavy_duty": "road tractors", "motorcycle": "mopeds"}
# Method -> (label, colour, hatch). Order = legend order.
METHODS = {
    "eurostat": ("Eurostat", "#2a78d6", None),
    "eurostat_second_share": ("Eurostat, {second} from shares", "#9cc3ee", None),
    "dft": ("DfT, scaled to Eurostat", "#7b5ea7", None),
    "jrc": ("JRC-IDEES 2023, scaled to Eurostat", "#1a9e77", None),
    "interpolated": ("Interpolated", "#f2a541", "////"),
    "car_ratio": ("Own ratio to cars", "#d95f02", "\\\\\\\\"),
    "neighbour_ratio": ("Neighbours' ratio to cars", "#b3261e", "xxxx"),
}


def methods(df: pd.DataFrame) -> pd.Series:
    """Fill method of the gap-filling step where filled, else the origin of the value."""
    filled = df["filled"].where(df["filled"] != "observed")
    return filled.fillna(df["origin"]).where(df["module"].notna())


def draw_panel(ax, data: pd.DataFrame, years: list[int]) -> None:
    """Bars coloured by method, the Eurostat and JRC-IDEES lines of one country."""
    data = data.set_index("year").reindex(years)
    x = np.arange(len(years))
    module = (data["module"] / 1e3).to_numpy(dtype=float)
    for i, method in enumerate(data["method"].to_numpy()):
        if pd.isna(method) or not np.isfinite(module[i]):
            continue
        _, color, hatch = METHODS.get(method, ("", "#cccccc", None))
        ax.bar(x[i], module[i], width=0.8, color=color, edgecolor=SURFACE if hatch is None else "white",
               linewidth=0.4, hatch=hatch)  # fmt: skip
    eurostat = (data["stock"] / 1e3).to_numpy(dtype=float)
    jrc = (data["jrc"] / 1e3).to_numpy(dtype=float)
    ax.plot(x, eurostat, color=TEXT, linewidth=1.0, marker="o", markersize=1.8, zorder=4)
    ax.plot(x, jrc, color=JRC_COLOR, linewidth=1.0, linestyle=(0, (3, 1.5)), zorder=3)
    top = np.nanmax(np.r_[module, eurostat, jrc, 1e-9])
    ax.set_ylim(0, top * 1.15)
    ax.set_xlim(-0.6, len(years) - 0.4)


def plot(stock: pd.DataFrame, category: str, reference_year: int, output_path: str, ncols: int = 6) -> None:
    """Write the small-multiples figure of one segment."""
    df = stock[stock["vehicle_category"] == category].copy()
    df["method"] = methods(df)
    df["total"] = df["module"]
    years = sorted(df["year"].unique())
    countries = country_order(df, reference_year)
    nrows = math.ceil(len(countries) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.15 * ncols, 1.55 * nrows + 1.3), facecolor=SURFACE, squeeze=False)
    for ax, country in zip(axes.flat, countries):
        data = df[df["country_id"] == country]
        style_axis(ax, years)
        draw_panel(ax, data, years)
        ref = data.loc[data["year"] == reference_year, "module"]
        label = f"{ref.iloc[0] / 1e3:,.0f}k in {reference_year}" if ref.notna().any() else f"none in {reference_year}"
        n_filled = int(data["method"].isin(["interpolated", "car_ratio", "neighbour_ratio"]).sum())
        if n_filled:
            label += f", {n_filled} filled"
        ax.set_title(country, loc="left", fontsize=8, color=TEXT, fontweight="bold", pad=3)
        ax.text(1.0, 1.02, label, transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=TEXT_2)
    for ax in axes.flat[len(countries):]:
        ax.set_visible(False)

    present = [m for m in METHODS if (df["method"] == m).any()]
    handles = [Patch(facecolor=METHODS[m][1], edgecolor="white", hatch=METHODS[m][2],
                     label=METHODS[m][0].format(second=SECOND.get(category, "second part"))) for m in present]  # fmt: skip
    handles += [Line2D([], [], color=TEXT, linewidth=1.0, marker="o", markersize=2.2, label="Eurostat registered, as reported"),
                Line2D([], [], color=JRC_COLOR, linewidth=1.0, linestyle=(0, (3, 1.5)), label="JRC-IDEES 2023 (EU27)")]  # fmt: skip
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 1 - 0.45 / fig.get_figheight()),
               ncol=5, frameon=False, fontsize=7, labelcolor=TEXT, handlelength=1.4, columnspacing=1.5)  # fmt: skip
    fig.text(0.01, 1 - 0.12 / fig.get_figheight(), f"{TITLES[category]} stock: where each value comes from",
             fontsize=11, color=TEXT, fontweight="bold", va="top")  # fmt: skip
    note = "active vehicles (registered corrected by age, to be investigated)" if category == "heavy_duty" else "registered vehicles"
    fig.text(0.01, 1 - 0.32 / fig.get_figheight(),
             f"Thousand vehicles per year. Bars: module stock, {note}; colour = source, hatch = filled in the gap-filling "
             f"step. Each panel has its own scale; countries ordered by {reference_year} module stock.",
             fontsize=7.5, color=TEXT_2, va="top")  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.1 / fig.get_figheight()), h_pad=1.2, w_pad=0.8)
    fig.savefig(output_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    plot(
        stock=pd.read_parquet(snakemake.input.stock),  # noqa: F821
        category=snakemake.wildcards.category,  # noqa: F821
        reference_year=snakemake.params.reference_year,  # noqa: F821
        output_path=snakemake.output.figure,  # noqa: F821
    )
