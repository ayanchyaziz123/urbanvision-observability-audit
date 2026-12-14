"""Unit tests for the Phase 3 panel, sample and graph builders (synthetic inputs only)."""
from datetime import date

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from src.preprocessing.build_graph import contiguity_edges
from src.preprocessing.build_panel import _moe_sum, add_rates
from src.preprocessing.forecast_samples import build_samples, latest_admissible

REL = {2018: date(2019, 12, 19), 2019: date(2020, 12, 10), 2020: date(2022, 3, 17), 2021: date(2022, 12, 8)}


def test_latest_admissible_respects_covid_delay():
    avail = set(REL)
    assert latest_admissible(date(2020, 12, 31), REL, avail) == 2019
    assert latest_admissible(date(2021, 12, 31), REL, avail) == 2019      # 2020 vintage not yet out
    assert latest_admissible(date(2022, 12, 31), REL, avail) == 2021
    assert latest_admissible(date(2022, 3, 17), REL, avail) == 2019       # strict
    assert latest_admissible(date(2022, 3, 17), REL, avail, inclusive=True) == 2020


def test_moe_sum_uses_only_largest_zero_moe():
    df = pd.DataFrame({"k": ["a"] * 3, "e": [10.0, 0.0, 0.0], "m": [3.0, 17.0, 12.0]})
    got = _moe_sum(df, "e", "m", ["k"])["a"]
    assert np.isclose(got, np.sqrt(3 ** 2 + 17 ** 2))


def _panel_row(**kw):
    base = dict(renter_hh_total=100.0, rent_burden_50plus=30.0, rent_burden_not_computed=10.0,
                rent_burden_30_34=5.0, rent_burden_35_39=5.0, rent_burden_40_49=10.0,
                vacant_units=5.0, total_housing_units=105.0, renter_occupied=100.0, total_occupied_units=100.0,
                unemployed=5.0, labor_force=50.0, transit_workers=20.0, total_workers=40.0,
                renter_crowded_151_200=2.0, renter_crowded_201plus=1.0, renter_crowding_universe=100.0,
                renter_median_income_wavg=40000.0, median_hh_income_wavg=50000.0, median_gross_rent_wavg=1500.0,
                rent_burden_50plus_moe=8.0, renter_hh_total_moe=12.0)
    base.update(kw)
    return base


def test_add_rates_values_and_zero_denominators():
    p = add_rates(pd.DataFrame([_panel_row(), _panel_row(renter_hh_total=0.0, renter_crowding_universe=0.0)]))
    assert np.isclose(p.loc[0, "rent_burden_50plus_pct"], 0.30)
    assert np.isclose(p.loc[0, "rent_burden_50plus_pct_computed"], 30 / 90)
    assert np.isclose(p.loc[0, "renter_severe_crowding_rate"], 0.03)
    assert np.isclose(p.loc[0, "rent_burden_50plus_pct_moe"], np.sqrt(8 ** 2 - 0.09 * 12 ** 2) / 100)
    assert np.isnan(p.loc[1, "rent_burden_50plus_pct"]) and np.isnan(p.loc[1, "renter_severe_crowding_rate"])


def test_build_samples_uses_only_admissible_vintage():
    ntas = ["A", "B"]
    rows = []
    for v in range(2018, 2023):
        for i, n in enumerate(ntas):
            r = {c: 1.0 for c in ["rent_burden_50plus_pct_computed", "rent_burden_30plus_pct", "vacancy_rate",
                                   "renter_share", "unemployment_rate", "transit_commute_rate",
                                   "renter_severe_crowding_rate", "renter_income_ratio", "rent_to_income",
                                   "median_hh_income_wavg", "renter_median_income_wavg", "median_gross_rent_wavg",
                                   "gini_coefficient_wavg", "population"]}
            r.update(nta_code=n, vintage=v, borough="X", renter_hh_total=1000.0,
                     rent_burden_50plus_pct=v / 10000 + i, rent_burden_50plus_pct_moe=0.01)
            rows.append(r)
    panel = pd.DataFrame(rows)
    ev = pd.DataFrame({"nta_code": ntas * 2, "year": [2021, 2021, 2020, 2020], "evictions_executed": [5, 7, 1, 2]})
    zo = pd.DataFrame({"nta_code": ntas, "year": [2021, 2021], "zori": [2000.0, np.nan], "zori_coverage": [1.0, 0.0]})
    rel = {**REL, 2022: date(2023, 12, 7)}
    s = build_samples(panel, ev, zo, rel)
    s21 = s[s["t"] == 2021].set_index("nta_code")
    assert (s21["acs_vintage"] == 2019).all() and (s21["acs_age_years"] == 3).all()
    assert np.isclose(s21.loc["A", "y_persist"], 2019 / 10000)
    assert np.isclose(s21.loc["A", "eviction_rate_t"], 5.0)
    assert np.isnan(s21.loc["B", "zori_t"]) and s21.loc["B", "zori_coverage_t"] == 0
    assert s[s["t"] == 2019]["evictions_t"].isna().all()                 # before records start -> missing, not 0


def test_contiguity_snaps_small_gaps_and_links_islands():
    geo = gpd.GeoDataFrame({"nta_code": ["a", "b", "c"]},
                           geometry=[box(0, 0, 100, 100), box(120, 0, 220, 100), box(5000, 0, 5100, 100)],
                           crs="EPSG:32618")
    e, isolated = contiguity_edges(geo, snap_m=50, k_isolated=1)
    assert ("a", "b") in set(zip(e["src"], e["dst"])) and isolated == ["c"]
    assert set(e.loc[e["src"] == "c", "kind"]) == {"knn"}


def test_chip_stats_and_manifest_admissibility():
    from src.preprocessing.image_manifest import chip_stats, manifest
    arr = np.full((4, 10, 10), 100, dtype=np.uint8)
    arr[:, :5, :] = 0                                                   # half outside the mosaic
    s = chip_stats(arr)
    assert s["valid_frac"] == 0.5 and s["mean_nir"] == 100
    chips = pd.DataFrame({"nta_code": ["A"] * 3, "year": [2019, 2021, 2021], "patch_id": ["p", "p", "q"],
                          "acquisition_date": ["2019-08-30", "2021-10-20", "2021-11-05"], "quality": [1.0, 0.9, 0.7]})
    samples = pd.DataFrame({"nta_code": ["A", "A", "A"], "t": [2018, 2020, 2021],
                            "cutoff": ["2018-12-31", "2020-12-31", "2021-11-01"]})
    m = manifest(samples, chips).set_index("t")
    assert m.loc[2018, "has_naip"] == 0 and np.isnan(m.loc[2018, "age_naip_years"])
    assert m.loc[2020, "naip_year"] == 2019
    assert m.loc[2021, "naip_year"] == 2019                             # one 2021 chip flown after the cutoff


def test_scores_persistence_has_zero_skill_and_perfect_model_one():
    from src.evaluation.metrics import scores
    y, yp = np.array([0.2, 0.3, 0.25, 0.4]), np.array([0.21, 0.28, 0.27, 0.37])
    assert scores(y, yp, yp)["skill_vs_persistence"] == 0
    s = scores(y, y, yp)
    assert s["skill_vs_persistence"] == 1 and np.isclose(s["r2_change"], 1)
