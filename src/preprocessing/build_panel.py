"""Build the corrected NTA x ACS-vintage panel (Phase 3).

One row per residential 2020 NTA and ACS 5-year vintage. It fixes the defects
listed in docs/METHODOLOGICAL_AUDIT.md (section A):

* A3  only residential NTAs (``patches.keep_nta_types``);
* A4  aggregation by NTA code only (no duplicated NTA-years);
* A5  2010-tract vintages are apportioned to 2020 NTAs through the Census
      2020<->2010 tract relationship file (land-area weights), not a GEOID join;
* A9  renter severe crowding from the renter cells of B25014.

Additive counts are apportioned and summed. Medians and the Gini index are not
additive: they are approximated by a count-weighted mean of tract values and the
columns carry a ``_wavg`` suffix. Margins of error of summed counts follow the
Census Bureau's approximation (root sum of squares, with only the largest MOE
among zero estimates); the target's MOE uses the proportion formula.

Evictions (calendar year) and ZORI (Dec(t-1)..Nov(t) window, i.e. data published
by 31 Dec t) are written to separate tables keyed by NTA and calendar year,
because they are indexed by event time, not by ACS vintage.

    python -m src.preprocessing.build_panel
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from src.preprocessing.spatial_alignment import load_tract_relationship, tract10_to_nta20_weights
from src.utils.config import base_parser, config_from_args, get_path, study_counties
from src.utils.ledger import write_json
from src.utils.logging_utils import setup_logging

# Non-additive tract statistics -> the count used to weight them.
WAVG = {
    "median_hh_income": "total_occupied_units",
    "renter_median_income": "renter_occupied",
    "median_gross_rent": "renter_occupied",
    "median_contract_rent": "renter_occupied",
    "gini_coefficient": "total_occupied_units",
}
BURDEN_BANDS = ["rent_burden_30_34", "rent_burden_35_39", "rent_burden_40_49", "rent_burden_50plus"]
ID_COLS = {"state_fips", "county_fips", "tract_code", "tract_name", "year", "geoid", "borough",
           "tract_vintage", "release_date", "release_date_from_table"}


def residential_ntas(cfg: dict) -> pd.DataFrame:
    """Residential 2020 NTAs in the study counties: ``nta_code, nta_name, borough, county_fips``."""
    nta = gpd.read_file(get_path(cfg, "boundaries") / "nta2020.geojson")
    keep = [str(t) for t in cfg["patches"]["keep_nta_types"]]
    nta = nta[nta["countyfips"].astype(str).isin(study_counties(cfg)) & nta["ntatype"].astype(str).isin(keep)]
    return (nta.rename(columns={"nta2020": "nta_code", "ntaname": "nta_name", "boroname": "borough",
                                "countyfips": "county_fips"})
            [["nta_code", "nta_name", "borough", "county_fips"]].sort_values("nta_code").reset_index(drop=True))


def tract_weights(cfg: dict) -> dict[int, pd.DataFrame]:
    """Tract -> 2020 NTA weights for each tract vintage: ``geoid, nta_code, weight``."""
    b = get_path(cfg, "boundaries")
    eq = pd.read_csv(b / "tract2020_nta2020.csv", dtype=str)
    eq20 = eq[["geoid", "ntacode"]].rename(columns={"geoid": "geoid20", "ntacode": "nta_code"})
    rel = load_tract_relationship(b / cfg["boundaries"]["census_tract_relationship"]["filename"],
                                  cfg["study_area"]["state_fips"])
    w10 = tract10_to_nta20_weights(rel, eq, list(cfg["study_area"]["counties"]))
    return {
        2010: w10.rename(columns={"geoid10": "geoid"}),
        2020: eq20.rename(columns={"geoid20": "geoid"}).assign(weight=1.0),
    }


def _moe_sum(df: pd.DataFrame, est: str, moe: str, key: list[str]) -> pd.Series:
    """Census approximation for the MOE of a sum of (weighted) estimates."""
    sq = np.where(df[est] > 0, df[moe] ** 2, 0.0)
    zero_moe = np.where(df[est] == 0, df[moe], 0.0)
    g = pd.DataFrame({"sq": sq, "z": zero_moe}).join(df[key]).groupby(key)
    return np.sqrt(g["sq"].sum() + g["z"].max() ** 2)


def aggregate_acs(acs: pd.DataFrame, weights: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Apportion tract estimates to 2020 NTAs for every vintage."""
    est_cols = [c for c in acs.columns if c not in ID_COLS and not c.endswith("_moe")]
    count_cols = [c for c in est_cols if c not in WAVG]
    parts = []
    for vint, w in weights.items():
        a = acs[acs["tract_vintage"] == vint].merge(w, on="geoid", how="inner")
        for c in count_cols:
            a[c] = a[c] * a["weight"]
            if f"{c}_moe" in a:
                a[f"{c}_moe"] = a[f"{c}_moe"] * a["weight"]
        parts.append(a)
    m = pd.concat(parts, ignore_index=True)
    key = ["nta_code", "year"]
    out = m.groupby(key)[count_cols].sum(min_count=1)
    for c in count_cols:
        if f"{c}_moe" in m:
            out[f"{c}_moe"] = _moe_sum(m, c, f"{c}_moe", key)
    for c, wcol in WAVG.items():
        ww = m[wcol].where(m[c].notna() & (m[c] >= 0))
        num = (m[c].clip(lower=0) * ww).groupby([m["nta_code"], m["year"]]).sum(min_count=1)
        den = ww.groupby([m["nta_code"], m["year"]]).sum(min_count=1)
        out[f"{c}_wavg"] = num / den.replace(0, np.nan)
    out["n_source_tracts"] = m.groupby(key)["geoid"].nunique()
    meta = acs.groupby("year")[["tract_vintage", "release_date", "release_date_from_table"]].first()
    return out.reset_index().merge(meta, left_on="year", right_index=True).rename(columns={"year": "vintage"})


def add_rates(p: pd.DataFrame) -> pd.DataFrame:
    """Derived shares. Denominators of zero give NaN, never 0."""
    def div(a, b):
        return p[a] / p[b].where(p[b] > 0)

    p["rent_burden_50plus_pct"] = div("rent_burden_50plus", "renter_hh_total")       # target (published definition)
    computed = p["renter_hh_total"] - p["rent_burden_not_computed"]
    p["rent_burden_50plus_pct_computed"] = p["rent_burden_50plus"] / computed.where(computed > 0)  # A6 alternative
    p["rent_burden_30plus_pct"] = p[BURDEN_BANDS].sum(axis=1, min_count=1) / p["renter_hh_total"].where(p["renter_hh_total"] > 0)
    p["vacancy_rate"] = div("vacant_units", "total_housing_units")
    p["renter_share"] = div("renter_occupied", "total_occupied_units")
    p["unemployment_rate"] = div("unemployed", "labor_force")
    p["transit_commute_rate"] = div("transit_workers", "total_workers")
    crowded = p["renter_crowded_151_200"] + p["renter_crowded_201plus"]
    p["renter_severe_crowding_rate"] = crowded / p["renter_crowding_universe"].where(p["renter_crowding_universe"] > 0)
    p["renter_income_ratio"] = p["renter_median_income_wavg"] / p["median_hh_income_wavg"]
    p["rent_to_income"] = 12 * p["median_gross_rent_wavg"] / p["renter_median_income_wavg"]
    # MOE of the target share (Census proportion formula; ratio formula if the radicand is negative).
    y, den = p["rent_burden_50plus_pct"], p["renter_hh_total"].where(p["renter_hh_total"] > 0)
    num_m, den_m = p["rent_burden_50plus_moe"], p["renter_hh_total_moe"]
    rad = num_m ** 2 - y ** 2 * den_m ** 2
    rad = rad.where(rad >= 0, num_m ** 2 + y ** 2 * den_m ** 2)
    p["rent_burden_50plus_pct_moe"] = np.sqrt(rad) / den
    return p


def eviction_table(cfg: dict, ntas: gpd.GeoDataFrame) -> tuple[pd.DataFrame, dict]:
    """Executed residential evictions per NTA and calendar year (point-in-polygon)."""
    path = get_path(cfg, "socioeconomic") / "evictions" / "evictions_executed.csv"
    ev = pd.read_csv(path, usecols=["executed_date", "residential_commercial_ind", "latitude", "longitude"])
    ev = ev[ev["residential_commercial_ind"].str.lower() == "residential"]
    n_all = len(ev)
    ev = ev[ev["latitude"].notna() & ev["longitude"].notna()]
    pts = gpd.GeoDataFrame(ev.assign(year=ev["executed_date"].str[:4].astype(int)),
                           geometry=gpd.points_from_xy(ev["longitude"], ev["latitude"]), crs="EPSG:4326")
    j = gpd.sjoin(pts.to_crs(ntas.crs), ntas[["nta_code", "geometry"]], predicate="within", how="inner")
    counts = j.groupby(["nta_code", "year"]).size().rename("evictions_executed")
    years = sorted(pts["year"].unique())
    full = pd.MultiIndex.from_product([ntas["nta_code"], years], names=["nta_code", "year"])
    out = counts.reindex(full, fill_value=0).reset_index()
    stats = {"records_residential": int(n_all), "with_coordinates": int(len(pts)),
             "inside_residential_ntas": int(len(j)), "years": [int(y) for y in years]}
    return out, stats


def zori_table(cfg: dict, ntas: gpd.GeoDataFrame, min_months: int = 9) -> pd.DataFrame:
    """ZIP-level ZORI mapped to NTAs through MODZCTA polygons (area weights).

    For calendar year t the value is the mean of months Dec(t-1)..Nov(t), the data
    available by 31 Dec t. ``zori_coverage`` is the share of the NTA's area covered by
    ZIPs with at least ``min_months`` months; ``zori`` is the area-weighted mean over
    the covered part and is NaN when coverage is zero. No imputation.
    """
    z = pd.read_csv(get_path(cfg, "socioeconomic") / "zillow" / "zori_zip_monthly_nyc.csv")
    z["zip"] = z["zip_code"].astype(str).str.zfill(5)
    me = pd.to_datetime(z["month_end"])
    z["window_year"] = me.dt.year + (me.dt.month == 12).astype(int)        # Dec -> next window
    g = z.groupby(["zip", "window_year"])["zori"].agg(["mean", "count"])
    g = g[g["count"] >= min_months]["mean"]

    mz = gpd.read_file(get_path(cfg, "boundaries") / "modzcta.geojson").to_crs(ntas.crs)
    zips = mz.set_index("modzcta")["zcta"].astype(str).apply(lambda s: [x.strip() for x in s.split(",")])
    pieces = gpd.overlay(ntas[["nta_code", "geometry"]], mz[["modzcta", "geometry"]], how="intersection")
    pieces["area"] = pieces.geometry.area
    nta_area = ntas.set_index("nta_code").geometry.area

    rows = []
    for yr in sorted(g.index.get_level_values(1).unique()):
        gy = g.xs(yr, level=1)
        val = zips.apply(lambda zs: gy.reindex(zs).mean())                   # MODZCTA value (mean of its ZIPs)
        pc = pieces.assign(zori=pieces["modzcta"].map(val))
        cov = pc[pc["zori"].notna()]
        a = cov.groupby("nta_code")["area"].sum()
        v = (cov["zori"] * cov["area"]).groupby(cov["nta_code"]).sum() / a
        rows.append(pd.DataFrame({"nta_code": ntas["nta_code"], "year": yr})
                    .assign(zori=lambda d: d["nta_code"].map(v),
                            zori_coverage=lambda d: (d["nta_code"].map(a).fillna(0) / d["nta_code"].map(nta_area)).clip(0, 1)))
    return pd.concat(rows, ignore_index=True)


def main(argv: list[str] | None = None) -> dict[str, Path]:
    args = base_parser(__doc__).parse_args(argv)
    cfg = config_from_args(args)
    log = setup_logging("build_panel", get_path(cfg, "logs"), args.log_level)
    out_dir = get_path(cfg, "processed")
    crs = cfg["study_area"]["metric_crs"]

    res = residential_ntas(cfg)
    acs = pd.read_csv(get_path(cfg, "socioeconomic") / "acs" / "acs_tract_long.csv", dtype={"geoid": str})
    panel = aggregate_acs(acs, tract_weights(cfg))
    panel = res.merge(panel, on="nta_code", how="left")
    panel = add_rates(panel).sort_values(["nta_code", "vintage"])
    assert not panel.duplicated(["nta_code", "vintage"]).any()
    paths = {"panel": out_dir / "nta_acs_panel.csv"}
    panel.to_csv(paths["panel"], index=False)
    log.info("ACS panel: %d NTAs x %d vintages = %d rows -> %s", panel["nta_code"].nunique(),
             panel["vintage"].nunique(), len(panel), paths["panel"])

    geo = gpd.read_file(get_path(cfg, "boundaries") / "nta2020.geojson").rename(columns={"nta2020": "nta_code"})
    geo = geo[geo["nta_code"].isin(res["nta_code"])][["nta_code", "geometry"]].to_crs(crs).reset_index(drop=True)
    ev, ev_stats = eviction_table(cfg, geo)
    paths["evictions"] = out_dir / "nta_evictions_year.csv"
    ev.to_csv(paths["evictions"], index=False)
    log.info("evictions: %s", ev_stats)
    zo = zori_table(cfg, geo)
    paths["zori"] = out_dir / "nta_zori_year.csv"
    zo.to_csv(paths["zori"], index=False)

    y = panel["rent_burden_50plus_pct"]
    summary = {
        "n_ntas": int(panel["nta_code"].nunique()),
        "vintages": sorted(int(v) for v in panel["vintage"].unique()),
        "rows": int(len(panel)),
        "target_missing": int(y.isna().sum()),
        "target_exact_0_or_1": int(((y == 0) | (y == 1)).sum()),
        "target_mean_by_vintage": panel.groupby("vintage")["rent_burden_50plus_pct"].mean().round(4).to_dict(),
        "renter_households_min": float(panel["renter_hh_total"].min()),
        "target_moe_median": float(panel["rent_burden_50plus_pct_moe"].median()),
        "renter_severe_crowding_rate_mean": float(panel["renter_severe_crowding_rate"].mean()),
        "evictions": ev_stats,
        "zori_coverage_positive_share_by_year": zo.groupby("year")["zori_coverage"].apply(lambda s: round(float((s > 0).mean()), 3)).to_dict(),
    }
    write_json(get_path(cfg, "metadata") / "panel_summary.json", summary)
    log.info("summary: %s", {k: summary[k] for k in ("n_ntas", "rows", "target_missing", "target_exact_0_or_1", "target_moe_median")})
    return paths


if __name__ == "__main__":
    main()
