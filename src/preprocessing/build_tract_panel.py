"""Tract-level panel on 2020 census tracts (tract-level audit, direction C).

Inputs: data/raw/socioeconomic/acs/acs_tract_long.csv (download_acs),
        data/raw/socioeconomic/acs_extra/acs_extra_long.csv (download_acs_extra),
        data/raw/boundaries/{tab20_tract20_tract10_st36.txt, tracts2020.geojson},
        data/metadata/patches_naip.geojson.
Geography: every vintage is expressed on 2020 tracts of the four study boroughs.
  * vintages <= 2019 (2010 tracts) are apportioned to 2020 tracts by land-area share
    (src.preprocessing.spatial_alignment.tract10_to_tract20_weights): counts are
    multiplied by the share; MOEs by the share and combined with the Census sum
    approximation; medians are averaged with apportioned household weights.
    These rows carry crosswalked = True (extra, unquantified interpolation error;
    most NYC 2010 tracts map to a single 2020 tract or are split).
  * vintages >= 2020 are native 2020 tracts.
Targets (y, with sampling variance psi from the MOEs, psi = (MOE/1.645)^2 on the
target's scale):
  log_housing_density  log(housing units / land km2)     [land area: Census AREALAND]
  log_pop_density      log(population / land km2)
  log_median_income    log(median household income)      [B19013]
  poverty_rate         below poverty / poverty universe   [B17001]
  bachelors_plus       BA or higher / population 25+      [B15003_022..025]
  rent_burden_50plus   renters paying >= 50% / renter hh  [B25070]
Validity: a target is NaN where its denominator is below a minimum (population < 200;
renter households < 50 for rent burden; housing units < 50 for densities).
Also writes the chip -> tract table (patch centroid within 2020 tract).

Outputs: data/processed/tract_panel.csv, data/processed/patch_tract.csv,
         data/metadata/tract_panel_summary.json
    python -m src.preprocessing.build_tract_panel
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd

from src.preprocessing.build_panel import WAVG, _moe_sum
from src.preprocessing.spatial_alignment import load_tract_relationship, tract10_to_tract20_weights
from src.utils.config import get_path, load_config, study_counties

COUNTS = ["population", "total_housing_units", "renter_hh_total", "rent_burden_50plus", "rent_burden_not_computed",
          "total_occupied_units", "renter_occupied", "owner_occupied", "vacant_units", "labor_force", "unemployed",
          "renter_crowding_universe", "renter_crowded_151_200", "renter_crowded_201plus", "total_workers",
          "transit_workers", "poverty_universe", "below_poverty", "edu_universe_25plus", "edu_bachelors",
          "edu_masters", "edu_professional", "edu_doctorate"]
MEDIANS = {k: v for k, v in WAVG.items()}                # median -> household weight column
TARGETS = ["log_housing_density", "log_pop_density", "log_median_income", "poverty_rate",
           "bachelors_plus", "rent_burden_50plus"]


def _prop_moe(num, num_m, den, den_m):
    p = num / den
    rad = num_m ** 2 - p ** 2 * den_m ** 2
    rad = rad.where(rad >= 0, num_m ** 2 + p ** 2 * den_m ** 2)
    return np.sqrt(rad) / den


def load_acs(cfg) -> pd.DataFrame:
    raw = get_path(cfg, "socioeconomic")
    a = pd.read_csv(raw / "acs" / "acs_tract_long.csv", dtype={"geoid": str})
    x = pd.read_csv(raw / "acs_extra" / "acs_extra_long.csv", dtype={"geoid": str})
    keep = [c for c in x.columns if c.startswith(("poverty", "below_poverty", "edu_"))]
    a = a.merge(x[["geoid", "year"] + keep], on=["geoid", "year"], how="left", validate="1:1")
    return a[a.geoid.str[2:5].isin(list(study_counties(cfg)))]


def to_2020(a: pd.DataFrame, w: pd.DataFrame) -> pd.DataFrame:
    """Apportion 2010-tract rows to 2020 tracts; returns one row per geoid20 x year."""
    m = a.merge(w, left_on="geoid", right_on="geoid10", how="inner")
    for c in COUNTS:
        m[c] = m[c] * m["weight"]
        if f"{c}_moe" in m:
            m[f"{c}_moe"] = m[f"{c}_moe"] * m["weight"]
    key = ["geoid20", "year"]
    out = m.groupby(key)[COUNTS].sum(min_count=1)
    for c in COUNTS:
        if f"{c}_moe" in m:
            out[f"{c}_moe"] = _moe_sum(m, c, f"{c}_moe", key)
    for med, wcol in MEDIANS.items():
        ww = m[wcol].where(m[med].notna() & (m[med] >= 0))
        out[med] = (m[med].clip(lower=0) * ww).groupby([m.geoid20, m.year]).sum(min_count=1) / \
            ww.groupby([m.geoid20, m.year]).sum(min_count=1).replace(0, np.nan)
        # relative MOE averaged with the same weights (approximation, flagged by `crosswalked`)
        rel = (m[f"{med}_moe"] / m[med]).where(m[med] > 0)
        out[f"{med}_moe"] = out[med] * (rel * ww).groupby([m.geoid20, m.year]).sum(min_count=1) / \
            ww.groupby([m.geoid20, m.year]).sum(min_count=1).replace(0, np.nan)
    out["n_source_tracts"] = m.groupby(key)["geoid"].nunique()
    return out.reset_index().rename(columns={"geoid20": "geoid"})


def main():
    cfg = load_config(None)
    b = get_path(cfg, "boundaries")
    a = load_acs(cfg)
    rel = load_tract_relationship(b / cfg["boundaries"]["census_tract_relationship"]["filename"],
                                  cfg["study_area"]["state_fips"])
    w = tract10_to_tract20_weights(rel, list(study_counties(cfg)))
    old = to_2020(a[a.tract_vintage == 2010], w).assign(crosswalked=True)
    new = a[a.tract_vintage == 2020][["geoid", "year"] + COUNTS + [f"{c}_moe" for c in COUNTS if f"{c}_moe" in a]
                                     + list(MEDIANS) + [f"{m}_moe" for m in MEDIANS]].assign(crosswalked=False, n_source_tracts=1)
    p = pd.concat([old, new], ignore_index=True)

    land = rel.drop_duplicates("GEOID_TRACT_20").set_index("GEOID_TRACT_20").AREALAND_TRACT_20 / 1e6
    t = gpd.read_file(b / "tracts2020.geojson").to_crs(2263)
    t = t[t.geoid.str[2:5].isin(list(study_counties(cfg)))]
    cen = t.set_index("geoid").geometry.centroid
    attrs = pd.DataFrame({"geoid": t.geoid.values, "nta_code": t.nta2020.values, "borough": t.boroname.values,
                          "x_km": cen.loc[t.geoid].x.values * 0.0003048, "y_km": cen.loc[t.geoid].y.values * 0.0003048})
    attrs["land_km2"] = attrs.geoid.map(land)
    p = p.merge(attrs, on="geoid", how="inner")

    q = lambda m: (m / 1.645) ** 2  # noqa: E731
    ok_units = p.total_housing_units >= 50
    p["log_housing_density"] = np.log(p.total_housing_units / p.land_km2).where(ok_units & (p.land_km2 > 0))
    p["log_housing_density_psi"] = q(p.total_housing_units_moe / p.total_housing_units)
    ok_pop = p.population >= 200
    p["log_pop_density"] = np.log(p.population / p.land_km2).where(ok_pop & (p.land_km2 > 0))
    p["log_pop_density_psi"] = q(p.population_moe / p.population)
    p["log_median_income"] = np.log(p.median_hh_income).where(ok_pop & (p.median_hh_income > 0))
    p["log_median_income_psi"] = q(p.median_hh_income_moe / p.median_hh_income)
    p["poverty_rate"] = (p.below_poverty / p.poverty_universe).where(ok_pop & (p.poverty_universe > 0))
    p["poverty_rate_psi"] = q(_prop_moe(p.below_poverty, p.below_poverty_moe, p.poverty_universe, p.poverty_universe_moe))
    ba = ["edu_bachelors", "edu_masters", "edu_professional", "edu_doctorate"]
    num = p[ba].sum(axis=1, min_count=4)
    num_m = np.sqrt(sum(np.where(p[c] > 0, p[f"{c}_moe"] ** 2, 0) for c in ba)
                    + np.max(np.c_[[np.where(p[c] == 0, p[f"{c}_moe"], 0) for c in ba]].T, axis=1) ** 2)
    p["bachelors_plus"] = (num / p.edu_universe_25plus).where(ok_pop & (p.edu_universe_25plus > 0))
    p["bachelors_plus_psi"] = q(_prop_moe(num, num_m, p.edu_universe_25plus, p.edu_universe_25plus_moe))
    ok_r = p.renter_hh_total >= 50
    p["rent_burden_50plus"] = (p.rent_burden_50plus / p.renter_hh_total).where(ok_r)
    p["rent_burden_50plus_psi"] = q(_prop_moe(p.rent_burden_50plus.where(ok_r) * p.renter_hh_total,
                                              p.rent_burden_50plus_moe, p.renter_hh_total, p.renter_hh_total_moe))
    # Census covariates used by the leakage audit (same definitions as the NTA panel)
    p["vacancy_rate"] = p.vacant_units / p.total_housing_units.where(p.total_housing_units > 0)
    p["renter_share"] = p.renter_occupied / p.total_occupied_units.where(p.total_occupied_units > 0)
    p["unemployment_rate"] = p.unemployed / p.labor_force.where(p.labor_force > 0)
    p["transit_commute_rate"] = p.transit_workers / p.total_workers.where(p.total_workers > 0)
    p["renter_severe_crowding_rate"] = (p.renter_crowded_151_200 + p.renter_crowded_201plus) / \
        p.renter_crowding_universe.where(p.renter_crowding_universe > 0)
    p["log_renter_median_income"] = np.log(p.renter_median_income.where(p.renter_median_income > 0))
    p["log_median_gross_rent"] = np.log(p.median_gross_rent.where(p.median_gross_rent > 0))
    p["log_median_contract_rent"] = np.log(p.median_contract_rent.where(p.median_contract_rent > 0))
    p["gini_coefficient"] = p["gini_coefficient"]
    p["rent_to_income"] = 12 * p.median_gross_rent / p.renter_median_income.where(p.renter_median_income > 0)
    proc = get_path(cfg, "processed")
    p.sort_values(["year", "geoid"]).to_csv(proc / "tract_panel.csv", index=False)

    pt = gpd.read_file(get_path(cfg, "metadata") / "patches_naip.geojson").to_crs(2263)
    pt["geometry"] = pt.centroid
    j = gpd.sjoin(pt[["patch_id", "geometry"]], t[["geoid", "geometry"]], predicate="within", how="left")
    j[["patch_id", "geoid"]].to_csv(proc / "patch_tract.csv", index=False)

    summ = {"rows": len(p), "tracts": int(p.geoid.nunique()), "years": sorted(map(int, p.year.unique())),
            "crosswalked_years": sorted(map(int, p[p.crosswalked].year.unique())),
            "patches_in_a_tract": int(j.geoid.notna().sum()), "tracts_with_patch": int(j.geoid.nunique()),
            "targets": {c: {"n_valid": int(p[c].notna().sum()), "mean": float(p[c].mean()), "sd": float(p[c].std()),
                            "median_psi_over_var": float((p[f"{c}_psi"] / p.groupby("year")[c].transform("var")).median())}
                        for c in TARGETS}}
    (get_path(cfg, "metadata") / "tract_panel_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
