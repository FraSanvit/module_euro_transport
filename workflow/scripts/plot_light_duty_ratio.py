"""Diagnostic plot: light duty vehicles per passenger car, per country and year.

One panel per country, all on the same scale. Line and points: the module ratio
(light duty / passenger cars of `fill_national_road_stock`); each point is coloured by
how the light duty value was obtained (as in `plot_road_stock_filled`). Dashed: the
JRC-IDEES 2023 ratio (EU27). Grey band and line, the same in every panel: the
interquartile range and median of the countries whose light duty stock is reported
that year (not filled in the gap-filling step), to see whether a country, and in
particular a filled one, sits within the range of the others.
"""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from plot_heavy_duty_split import SURFACE, TEXT, TEXT_2, style_axis  # noqa: E402
from plot_road_stock_filled import JRC_COLOR, METHODS, methods  # noqa: E402

FILLED = ["interpolated", "car_ratio", "neighbour_ratio"]
BAND = "#e3e3e3"
MEDIAN = "#9a9a9a"
LINE = "#5a5a5a"


def ratios(stock: pd.DataFrame) -> pd.DataFrame:
    """Per country and year: module and JRC-IDEES ratio, light duty method."""
    light = stock[stock["vehicle_category"] == "light_duty"].copy()
    light["method"] = methods(light)
    cars = stock[stock["vehicle_category"] == "passenger_car"]
    out = light.merge(cars[["country_id", "year", "module", "jrc"]], on=["country_id", "year"], suffixes=("", "_car"))
    out["ratio"] = out["module"] / out["module_car"]
    out["jrc_ratio"] = out["jrc"] / out["jrc_car"]
    return out[["country_id", "year", "ratio", "jrc_ratio", "method"]]


def reference_band(df: pd.DataFrame) -> pd.DataFrame:
    """Quartiles of the ratio per year over the countries with reported light duty."""
    reported = df[df["ratio"].notna() & ~df["method"].isin(FILLED)]
    return reported.groupby("year")["ratio"].quantile([0.25, 0.5, 0.75]).unstack()


def plot(stock: pd.DataFrame, reference_year: int, output_path: str, ncols: int = 6) -> None:
    """Write the small-multiples figure."""
    df = ratios(stock)
    years = sorted(df["year"].unique())
    x = np.arange(len(years))
    band = reference_band(df).reindex(years)
    order = df[df["year"] == reference_year].set_index("country_id")["ratio"]
    countries = order.sort_values(ascending=False, na_position="last").index.tolist()
    countries += sorted(set(df["country_id"]) - set(countries))
    top = min(np.nanmax(df[["ratio", "jrc_ratio"]].to_numpy()) * 1.08, 0.5)
    nrows = math.ceil(len(countries) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.15 * ncols, 1.55 * nrows + 1.3), facecolor=SURFACE,
                             squeeze=False, sharey=True)  # fmt: skip
    for ax, country in zip(axes.flat, countries):
        data = df[df["country_id"] == country].set_index("year").reindex(years)
        style_axis(ax, years)
        ax.fill_between(x, band[0.25], band[0.75], color=BAND, linewidth=0, zorder=1)
        ax.plot(x, band[0.5], color=MEDIAN, linewidth=0.8, zorder=2)
        ax.plot(x, data["jrc_ratio"], color=JRC_COLOR, linewidth=1.0, linestyle=(0, (3, 1.5)), zorder=3)
        ax.plot(x, data["ratio"], color=LINE, linewidth=1.0, zorder=4)
        for i, method in enumerate(data["method"].to_numpy()):
            if pd.notna(method) and np.isfinite(data["ratio"].iloc[i]):
                ax.scatter(x[i], data["ratio"].iloc[i], s=9, color=METHODS[method][1], edgecolor=SURFACE,
                           linewidth=0.4, zorder=5)  # fmt: skip
        ax.set_ylim(0, top)
        ax.set_xlim(-0.6, len(years) - 0.4)
        ref = data.loc[reference_year, "ratio"]
        label = f"{ref:.2f} in {reference_year}" if np.isfinite(ref) else f"none in {reference_year}"
        n_filled = int(data["method"].isin(FILLED).sum())
        if n_filled == data["method"].notna().sum() and n_filled:
            label += ", all filled"
        elif n_filled:
            label += f", {n_filled} filled"
        ax.set_title(country, loc="left", fontsize=8, color=TEXT, fontweight="bold", pad=3)
        ax.text(1.0, 1.02, label, transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=TEXT_2)
    for ax in axes.flat[len(countries):]:
        ax.set_visible(False)

    present = [m for m in METHODS if (df["method"] == m).any()]
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=4, markerfacecolor=METHODS[m][1],
                      markeredgecolor=SURFACE, label=f"light duty: {METHODS[m][0]}") for m in present]  # fmt: skip
    handles += [Line2D([], [], color=JRC_COLOR, linewidth=1.0, linestyle=(0, (3, 1.5)), label="JRC-IDEES 2023 (EU27)"),
                Patch(facecolor=BAND, label="interquartile range, countries with reported light duty"),
                Line2D([], [], color=MEDIAN, linewidth=0.8, label="median, same countries")]  # fmt: skip
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 1 - 0.45 / fig.get_figheight()),
               ncol=4, frameon=False, fontsize=7, labelcolor=TEXT, handlelength=1.4, columnspacing=1.5)  # fmt: skip
    fig.text(0.01, 1 - 0.12 / fig.get_figheight(), "Light duty vehicles per passenger car",
             fontsize=11, color=TEXT, fontweight="bold", va="top")  # fmt: skip
    fig.text(0.01, 1 - 0.32 / fig.get_figheight(),
             "Module stock (registered vehicles); point colour = how the light duty value was obtained. Same scale in "
             f"every panel; countries ordered by {reference_year} ratio.",
             fontsize=7.5, color=TEXT_2, va="top")  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.15 / fig.get_figheight()), h_pad=1.2, w_pad=0.8)
    fig.savefig(output_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    plot(
        stock=pd.read_parquet(snakemake.input.stock),  # noqa: F821
        reference_year=snakemake.params.reference_year,  # noqa: F821
        output_path=snakemake.output.figure,  # noqa: F821
    )
