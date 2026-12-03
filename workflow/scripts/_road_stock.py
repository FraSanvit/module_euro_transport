"""Road vehicle stock: Eurostat backbone and plausibility checks for the five segments (MULTIYEAR_PLAN.md §6.12).

One definition for every country (Eurostat `road_eqs`, number of vehicles):
- heavy_duty: lorries > 3.5 t (`road_eqs_lorroa` LOR_GT3P5, age TOTAL) + road tractors (TRC);
- light_duty: goods vehicles <= 3.5 t (`road_eqs_lorroa` VG_LE3P5);
- passenger_car: `road_eqs_carmot` (mot_nrg and engine TOTAL);
- bus: motor coaches, buses and trolley buses (`road_eqs_busveh` TOTAL);
- motorcycle: motorcycles (`road_eqs_mopeds` MOTO) + mopeds (MOP).
Each country-year is checked against simple indicators; values outside the checks are
flagged and logged, never changed.

The module stock (`prepare_eurostat_road_stock`) then fills a missing second part from
its share of the main part (`fill_second_part`), extends a country from another source
scaled to Eurostat (`extend_from`), and corrects heavy and light duty from registered to
active vehicles with the age structure (`age_factors`, to be investigated further).
"""

import logging

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)
KEYS = ["country_id", "year", "vehicle_category"]
# Age classes of `road_eqs_lorroa` with a known age, and the class counted as old.
AGE_CLASSES = ["Y_LT2", "Y2-5", "Y5-10", "Y10-20", "Y_GT20"]
OLD_CLASS = "Y_GT20"

# Segment -> (main part, second part or None); a part is (table, vehicle code or None, label).
# The stock is the main part plus the second part where reported (flag M where it is not).
SEGMENTS = {
    "heavy_duty": (
        ("lorroa", "LOR_GT3P5", "Lorries > 3.5 t"),
        ("lorroa", "TRC", "Road tractors"),
    ),
    "light_duty": (("lorroa", "VG_LE3P5", "Goods vehicles <= 3.5 t"), None),
    "passenger_car": (("carmot", None, "Passenger cars"), None),
    "bus": (("busveh", None, "Buses, coaches and trolley buses"), None),
    "motorcycle": (("mopeds", "MOTO", "Motorcycles"), ("mopeds", "MOP", "Mopeds")),
}

# Flag code -> meaning (one letter each, shown in the diagnostic figures).
FLAGS = {
    "P": "vehicles per person far from the other countries",
    "C": "vehicles per car far from the other countries",
    "V": "vkm per vehicle far from the other countries or outside its bounds",
    "T": "share of the second part (tractors, mopeds) far from the other countries",
    "J": "year-on-year change above the limit",
    "S": "JRC-IDEES 2023 disagrees with Eurostat",
    "M": "second part missing (tractors, mopeds)",
}


def _part(tables: dict[str, pd.DataFrame], spec: tuple) -> pd.Series:
    name, vehicle, _ = spec
    table = tables[name]
    if vehicle is not None:
        table = table[table["vehicle"] == vehicle]
    return table.groupby(["geo", "year"])["value"].sum(min_count=1)


def eurostat_stock(
    tables: dict[str, pd.DataFrame], codes: dict[str, str]
) -> pd.DataFrame:
    """Main and second part per country, year and segment.

    `tables`: `lorroa, carmot, busveh, mopeds` with columns `geo, year, value` (and
    `vehicle` where needed); `codes`: ISO3 -> Eurostat geo. Returns `country_id, year,
    vehicle_category, main, second, stock`; rows without the main part are dropped.
    """
    to_iso = {geo: iso for iso, geo in codes.items()}
    frames = []
    for category, (main, second) in SEGMENTS.items():
        df = _part(tables, main).rename("main").to_frame()
        df["second"] = (
            _part(tables, second) if second else np.nan
        )  # aligned on (geo, year)
        df = df.dropna(subset=["main"]).reset_index()
        frames.append(df.assign(vehicle_category=category))
    df = pd.concat(frames, ignore_index=True)
    df = df[df["geo"].isin(to_iso)]
    df["country_id"] = df["geo"].map(to_iso)
    df["year"] = df["year"].astype(int)
    df["stock"] = df["main"] + df["second"].fillna(0.0)
    columns = ["country_id", "year", "vehicle_category", "main", "second", "stock"]
    return df[columns].sort_values(columns[:3]).reset_index(drop=True)


def robust_outliers(values: pd.Series, groups: pd.Series, limit: float) -> pd.Series:
    """True where log(value) is more than `limit` robust standard deviations from its group's median.

    Robust standard deviation = 1.4826 x median absolute deviation of the logs, over the
    countries in the same group (segment and year). Missing or non-positive values are
    never flagged.
    """
    logs = np.log(values.where(values > 0))
    median = logs.groupby(groups).transform("median")
    mad = (logs - median).abs().groupby(groups).transform("median") * 1.4826
    z = (logs - median) / mad.where(mad > 0)
    return (z.abs() > limit).fillna(False)


def jumps(stock: pd.DataFrame, limit: float) -> pd.Series:
    """True where the stock changes by more than `limit` from the previous year (consecutive years only)."""
    df = stock.sort_values(["vehicle_category", "country_id", "year"])
    keys = [df["vehicle_category"], df["country_id"]]
    previous = df.groupby(keys)["stock"].shift()
    consecutive = df.groupby(keys)["year"].diff() == 1
    change = (df["stock"] / previous - 1).abs()
    return ((change > limit) & consecutive).reindex(stock.index)


def indicators(
    stock: pd.DataFrame,
    population: pd.DataFrame,
    cars: pd.DataFrame,
    vkm: pd.DataFrame,
    jrc: pd.DataFrame,
) -> pd.DataFrame:
    """Add the indicators checked per segment, country and year.

    `population`, `cars`: `country_id, year` + one value column; `vkm`: `country_id, year,
    vehicle_category, vkm`; `jrc`: the JRC-IDEES stock (`jrc`) per `country_id, year,
    vehicle_category`, for comparison.
    """
    keys = ["country_id", "year", "vehicle_category"]
    df = stock.merge(population, on=keys[:2], how="left").merge(
        cars, on=keys[:2], how="left"
    )
    df = df.merge(vkm, on=keys, how="left").merge(jrc, on=keys, how="left")
    df["per_1000_people"] = df["stock"] / df["population"] * 1e3
    df["per_1000_cars"] = (df["stock"] / df["cars"] * 1e3).where(
        df["vehicle_category"] != "passenger_car"
    )
    df["vkm_per_vehicle_1000"] = df["vkm"] / df["stock"] / 1e3
    df["second_share"] = df["second"] / df["stock"]
    df["jrc_ratio"] = df["jrc"] / df["stock"]
    return df


def flag(df: pd.DataFrame, checks: dict) -> pd.DataFrame:
    """Add a `flags` column (letters of FLAGS, in that order) from the indicator columns."""
    z = checks["robust_z"]
    groups = df["vehicle_category"] + df["year"].astype(str)
    bounds = df["vehicle_category"].map(checks["vkm_per_vehicle_1000"])
    low = bounds.map(lambda b: b[0] if isinstance(b, list | tuple) else np.nan)
    high = bounds.map(lambda b: b[1] if isinstance(b, list | tuple) else np.nan)
    lo_ratio, hi_ratio = checks["source_ratio"]
    has_second = df["vehicle_category"].map(lambda c: SEGMENTS[c][1] is not None)
    rules = {
        "P": robust_outliers(df["per_1000_people"], groups, z),
        "C": robust_outliers(df["per_1000_cars"], groups, z),
        "V": robust_outliers(df["vkm_per_vehicle_1000"], groups, z)
        | (df["vkm_per_vehicle_1000"] < low)
        | (df["vkm_per_vehicle_1000"] > high),
        "T": robust_outliers(df["second_share"], groups, z),
        "J": jumps(df, checks["jump"]),
        "S": (df["jrc_ratio"] < lo_ratio) | (df["jrc_ratio"] > hi_ratio),
        "M": has_second & df["second"].isna() & df["main"].notna(),
    }
    out = df.copy()
    letters = pd.DataFrame(
        {code: mask.fillna(False).astype(bool) for code, mask in rules.items()}
    )
    out["flags"] = letters.apply(
        lambda row: "".join(code for code in FLAGS if row[code]), axis=1
    )
    return out


def hold(values: pd.Series) -> pd.Series:
    """Interpolate inner gaps linearly and hold the first and last value at the edges (index = year)."""
    if values.notna().sum() == 0:
        return values
    return values.interpolate(method="index", limit_area="inside").ffill().bfill()


def _span(years) -> str:
    years = sorted(int(y) for y in years)
    return f"{years[0]}-{years[-1]} ({len(years)})" if len(years) > 1 else str(years[0])


def fill_second_part(stock: pd.DataFrame, neighbours: dict) -> pd.DataFrame:
    """Fill the missing second part (tractors, mopeds) from its share of the main part.

    `stock`: output of `eurostat_stock`. The share second / main is taken, in order,
    from: the country's own years (interpolated, edges held); the mean of its
    `neighbours`; the median of all countries in the same year. Every filled
    country-category is logged. Returns the table with `second` filled and `stock` updated.
    """
    df = stock.sort_values(["vehicle_category", "country_id", "year"]).reset_index(
        drop=True
    )
    df["origin"] = "eurostat"
    df["share"] = df["second"] / df["main"]
    df["own"] = np.nan
    for (category, _), group in df.groupby(["vehicle_category", "country_id"]):
        if SEGMENTS[category][1] is not None:
            df.loc[group.index, "own"] = hold(
                group.set_index("year")["share"]
            ).to_numpy()
    for (category, country), group in df.groupby(["vehicle_category", "country_id"]):
        missing = group["second"].isna() & group["main"].notna()
        if SEGMENTS[category][1] is None or not missing.any():
            continue
        share, method = group["own"], "own share"
        if share.isna().all():
            same = df[df["vehicle_category"] == category]
            near = same[same["country_id"].isin(neighbours.get(country, []))]
            if near["own"].notna().any():
                by_year, method = (
                    near.groupby("year")["own"].mean(),
                    f"neighbours {sorted(near['country_id'].unique())}",
                )
            else:
                by_year, method = (
                    same.groupby("year")["share"].median(),
                    "median of all countries",
                )
            full = hold(
                by_year.reindex(sorted(set(by_year.index) | set(group["year"])))
            )
            share = group["year"].map(full)
        idx = missing[missing].index
        df.loc[idx, "second"] = df.loc[idx, "main"] * share.loc[idx]
        df.loc[idx, "origin"] = "eurostat_second_share"
        LOGGER.info("%s %s: second part filled in %s from the %s (%.3g of the main part on average).",
                    country, category, _span(group.loc[idx, "year"]), method, float(share.loc[idx].mean()))  # fmt: skip
    df["stock"] = df["main"] + df["second"].fillna(0.0)
    return df.drop(columns=["share", "own"])


def extend_from(
    stock: pd.DataFrame,
    other: pd.DataFrame,
    origin: str,
    categories: list[str] | None = None,
    tolerance: float | None = None,
) -> pd.DataFrame:
    """Add the years `stock` lacks from `other`, scaled to `stock`, labelled `origin`.

    Per country and category (in `categories`, default all), the scale is the mean ratio
    stock / other over the years both have; without common years nothing is added. With
    `tolerance`, a country-category is extended only if that ratio is within 1 +-
    `tolerance` in every common year. Both tables have `KEYS` + `stock`; `stock` also
    has `origin`.
    """
    added = []
    for (country, category), series in other.groupby(
        ["country_id", "vehicle_category"]
    ):
        if categories is not None and category not in categories:
            continue
        series = series.set_index("year")["stock"]
        mine = stock[
            (stock["country_id"] == country) & (stock["vehicle_category"] == category)
        ]
        mine = mine.set_index("year")["stock"]
        common, new = (
            series.index.intersection(mine.index),
            series.index.difference(mine.index),
        )
        if common.empty or new.empty:
            continue
        ratio = mine[common] / series[common]
        if tolerance is not None and (ratio - 1).abs().max() > tolerance:
            LOGGER.info("%s %s: not extended from %s (ratio %.2f-%.2f, outside 1 +- %.2f).",
                        country, category, origin, ratio.min(), ratio.max(), tolerance)  # fmt: skip
            continue
        scale = float(ratio.mean())
        LOGGER.info(
            "%s %s: years %s added from %s x %.3f.",
            country,
            category,
            _span(new),
            origin,
            scale,
        )
        added.append(pd.DataFrame({"country_id": country, "year": new, "vehicle_category": category,
                                   "stock": series[new].to_numpy() * scale, "origin": origin}))  # fmt: skip
    return pd.concat([stock, *added], ignore_index=True) if added else stock


def old_shares(
    lorroa: pd.DataFrame, codes: dict[str, str], min_known: float
) -> pd.DataFrame:
    """Share of vehicles older than 20 years among those of known age, per country, year and segment.

    `lorroa`: `road_eqs_lorroa` with columns `geo, vehicle, age, year, value`. Heavy duty
    sums lorries and tractors per age class. Country-years where less than `min_known` of
    the total has a known age are left out. Returns `KEYS` + `old_share`.
    """
    to_iso = {geo: iso for iso, geo in codes.items()}
    parts = {"heavy_duty": ["LOR_GT3P5", "TRC"], "light_duty": ["VG_LE3P5"]}
    frames = []
    for category, vehicles in parts.items():
        table = lorroa[lorroa["vehicle"].isin(vehicles) & lorroa["geo"].isin(to_iso)]
        wide = table.pivot_table(
            index=["geo", "year"], columns="age", values="value", aggfunc="sum"
        )
        wide = wide.reindex(columns=["TOTAL", *AGE_CLASSES])
        known = wide[AGE_CLASSES].sum(axis=1, min_count=1)
        share = (wide[OLD_CLASS] / known).where(known >= min_known * wide["TOTAL"])
        frames.append(
            share.rename("old_share")
            .dropna()
            .reset_index()
            .assign(vehicle_category=category)
        )
    out = pd.concat(frames, ignore_index=True)
    out["country_id"] = out.pop("geo").map(to_iso)
    return out[[*KEYS, "old_share"]]


def age_factors(stock: pd.DataFrame, shares: pd.DataFrame, settings: dict) -> pd.Series:
    """Active / registered factor for each row of `stock` (1 where not corrected).

    factor = 1 - max(0, old share - reference share). The old share is the country's own
    (interpolated, edges held); the reference is the yearly median over the `reference`
    countries (without their `reference_exclude` years, edges held). Countries without
    age data keep factor 1, logged.
    """
    shares = shares[shares["vehicle_category"].isin(settings["categories"])]
    ref_rows = shares[shares["country_id"].isin(settings["reference"])]
    for country, years in settings.get("reference_exclude", {}).items():
        ref_rows = ref_rows[
            ~((ref_rows["country_id"] == country) & ref_rows["year"].isin(years))
        ]
    reference = ref_rows.groupby(["vehicle_category", "year"])["old_share"].median()
    factor = pd.Series(1.0, index=stock.index)
    for (category, country), group in stock.groupby(["vehicle_category", "country_id"]):
        if category not in settings["categories"]:
            continue
        own = shares[
            (shares["vehicle_category"] == category) & (shares["country_id"] == country)
        ]
        own = own.set_index("year")["old_share"]
        if own.empty:
            LOGGER.warning(
                "%s %s: no age structure, registered stock kept (factor 1).",
                country,
                category,
            )
            continue
        years = sorted(set(group["year"]) | set(own.index))
        ref = reference.loc[category]
        ref = hold(ref.reindex(sorted(set(ref.index) | set(years)))).reindex(years)
        excess = (hold(own.reindex(years)) - ref).clip(lower=0)
        factor.loc[group.index] = (1 - excess).reindex(group["year"]).to_numpy()
        LOGGER.info("%s %s: active / registered %.2f-%.2f (age data %s).", country, category,
                    factor.loc[group.index].min(), factor.loc[group.index].max(), _span(own.index))  # fmt: skip
    return factor
