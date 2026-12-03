"""Diagnostic plot: road vehicle stock of one segment per country and year, with plausibility flags.

One panel per country (own y scale), stacked bars per year: the Eurostat main part and the
second part of the segment as registered (`_road_stock.SEGMENTS`, from `prepare_road_stock`).
The solid line is the module stock (second part filled, heavy and light duty corrected to
active vehicles, exclusions and gaps filled); the dashed line is JRC-IDEES 2023 (EU27,
comparison only). Flagged years carry the letters of their flags (`_road_stock.FLAGS`).
"""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _road_stock import FLAGS, SEGMENTS  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from plot_heavy_duty_split import SURFACE, TEXT, TEXT_2, country_order, style_axis  # noqa: E402

FLAG_COLOR = "#b3261e"
COLORS = {"main": "#2a78d6", "second": "#eb6834"}
JRC_COLOR = "#7a7a7a"
TITLES = {
    "heavy_duty": "Heavy-duty vehicle",
    "light_duty": "Light-duty vehicle",
    "passenger_car": "Passenger car",
    "bus": "Bus and coach",
    "motorcycle": "Motorcycle and moped",
}


def draw_panel(ax, data: pd.DataFrame, years: list[int], parts: list[str]) -> None:
    """Stacked bars, the module and JRC-IDEES lines and the flag letters of one country."""
    data = data.set_index("year").reindex(years)
    x = np.arange(len(years))
    bottom = np.zeros(len(years))
    for column in parts:
        values = (data[column] / 1e3).fillna(0).to_numpy()
        ax.bar(x, values, bottom=bottom, width=0.78, color=COLORS[column], edgecolor=SURFACE, linewidth=0.5)
        bottom += values
    module = (data["module"] / 1e3).to_numpy(dtype=float)
    jrc = (data["jrc"] / 1e3).to_numpy(dtype=float)
    if np.isfinite(jrc).any():
        ax.plot(x, jrc, color=JRC_COLOR, linewidth=1.0, linestyle=(0, (3, 1.5)), zorder=3)
    if np.isfinite(module).any():
        ax.plot(x, module, color=TEXT, linewidth=1.2, marker="o", markersize=2.2, zorder=4)
    current = np.fmax(module, jrc)
    top = np.nanmax(np.r_[bottom, module, jrc, 1e-9])
    for i, letters in enumerate(data["flags"].fillna("").to_numpy()):
        if letters:
            level = np.nanmax([bottom[i], current[i] if np.isfinite(current[i]) else 0])
            ax.text(x[i], level + top * 0.03, letters, rotation=90, ha="center", va="bottom",
                    fontsize=5.5, color=FLAG_COLOR, fontweight="bold")  # fmt: skip
    ax.set_ylim(0, top * 1.45)
    ax.set_xlim(-0.6, len(years) - 0.4)


def plot(stock: pd.DataFrame, category: str, reference_year: int, output_path: str, ncols: int = 6) -> None:
    """Write the small-multiples figure of one segment."""
    df = stock[stock["vehicle_category"] == category].assign(total=lambda d: d["module"].fillna(d["stock"]))
    main, second = SEGMENTS[category]
    parts = ["main"] + (["second"] if second else [])
    labels = {"main": main[2], "second": second[2] if second else ""}
    years = sorted(df["year"].unique())
    countries = country_order(df, reference_year)
    nrows = math.ceil(len(countries) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.15 * ncols, 1.55 * nrows + 1.5), facecolor=SURFACE, squeeze=False)
    for ax, country in zip(axes.flat, countries):
        data = df[df["country_id"] == country]
        style_axis(ax, years)
        draw_panel(ax, data, years, parts)
        ref = data.loc[data["year"] == reference_year, "total"]
        label = f"{ref.iloc[0] / 1e3:,.0f}k in {reference_year}" if ref.notna().any() else f"none in {reference_year}"
        n_flags = int((data["flags"].fillna("") != "").sum())
        if n_flags:
            label += f", {n_flags} flagged"
        ax.set_title(country, loc="left", fontsize=8, color=TEXT, fontweight="bold", pad=3)
        ax.text(1.0, 1.02, label, transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=TEXT_2)
    for ax in axes.flat[len(countries):]:
        ax.set_visible(False)

    handles = [Patch(facecolor=COLORS[p], edgecolor=COLORS[p], label=f"{labels[p]} (Eurostat)") for p in parts]
    handles.append(Line2D([], [], color=TEXT, linewidth=1.2, marker="o", markersize=2.5, label="Module stock"))
    handles.append(Line2D([], [], color=JRC_COLOR, linewidth=1.0, linestyle=(0, (3, 1.5)),
                          label="JRC-IDEES 2023 (EU27, comparison)"))  # fmt: skip
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 1 - 0.45 / fig.get_figheight()),
               ncol=4, frameon=False, fontsize=7, labelcolor=TEXT, handlelength=1.2, columnspacing=1.5)  # fmt: skip
    fig.text(0.01, 1 - 0.12 / fig.get_figheight(), f"{TITLES[category]} stock and plausibility flags",
             fontsize=11, color=TEXT, fontweight="bold", va="top")  # fmt: skip
    fig.text(0.01, 1 - 0.32 / fig.get_figheight(),
             "Thousand vehicles per year. Bars: registered (Eurostat). Module stock: second part filled, "
             + ("corrected to active vehicles by age (to be investigated), " if category in ("heavy_duty", "light_duty") else "")
             + f"exclusions and gaps filled. Each panel has its own scale; countries ordered by {reference_year} stock.",
             fontsize=7.5, color=TEXT_2, va="top")  # fmt: skip
    codes = [c for c in FLAGS if second or c not in "TM"]
    if category == "passenger_car":
        codes.remove("C")
    flag_text = "Flags (red letters above the bar):  " + "   ".join(f"{c} {FLAGS[c]}" for c in codes)
    fig.text(0.01, 1 - 0.78 / fig.get_figheight(), flag_text, fontsize=6.5, color=FLAG_COLOR, va="top", wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.3 / fig.get_figheight()), h_pad=1.2, w_pad=0.8)
    fig.savefig(output_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    plot(
        stock=pd.read_parquet(snakemake.input.stock),  # noqa: F821
        category=snakemake.wildcards.category,  # noqa: F821
        reference_year=snakemake.params.reference_year,  # noqa: F821
        output_path=snakemake.output.figure,  # noqa: F821
    )
