"""Unit tests for the collectors' parsing and transformation logic (SYNTHETIC inputs)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_collection import download_acs as acs
from src.data_collection.download_osm import build_query, parse_counts, poly_strings
from src.data_collection.download_zillow import annualise, tidy_zori
from src.data_collection.import_legacy_panel import audit_panel


# ----------------------------------------------------------------- legacy audit
def test_audit_detects_planted_issues(synthetic_panel):
    a = audit_panel(synthetic_panel)
    assert "eviction_count" in a["all_zero_columns"]
    assert "zillow_rent_index" in a["constant_within_year_columns"]
    assert "median_gross_rent" not in a["constant_within_year_columns"]
    assert a["rent_burden_30plus_contains_target_numerator"] is True
    assert a["persistence_r2_all_years"] == pytest.approx(1.0)
    assert a["lag_columns_match_previous_year"]["median_gross_rent_lag1"] is True
    assert a["duplicate_unit_years"] == 0


def test_audit_counts_duplicates(synthetic_panel):
    dup = pd.concat([synthetic_panel, synthetic_panel.iloc[[0]]])
    assert audit_panel(dup)["duplicate_unit_years"] == 1


# ------------------------------------------------------------------------- ACS
def test_acs_variable_ids_include_moe(cfg):
    ids = acs.variable_ids(cfg)
    assert ids["rent_burden_50plus"] == "B25070_010E"
    assert ids["rent_burden_50plus_moe"] == "B25070_010M"
    assert len(ids) == 2 * len(cfg["acs"]["variables"])


def test_acs_sentinels_become_nan():
    s = acs.clean_values(pd.Series(["100", "-666666666", "", "12.5"]))
    assert s.tolist()[0] == 100 and np.isnan(s.iloc[1]) and np.isnan(s.iloc[2]) and s.iloc[3] == 12.5


def test_acs_fetch_merges_chunks(cfg, monkeypatch):
    cfg["acs"]["max_vars_per_call"] = 7  # force several API calls

    def fake_get_json(url, params, **kw):
        cols = params["get"].split(",")
        header = cols + ["state", "county", "tract"]
        rows = [header]
        for tract in ("000100", "000200"):
            rows.append([("Census Tract X" if c == "NAME" else "5") for c in cols] + ["36", "061", tract])
        return rows

    monkeypatch.setattr(acs, "get_json", fake_get_json)
    df = acs.fetch_county_year(cfg, 2021, "061", "dummy", session=None)
    assert len(df) == 2
    assert set(acs.variable_ids(cfg)) <= set(df.columns)
    assert df["geoid"].tolist() == ["36061000100", "36061000200"]
    assert df["year"].eq(2021).all()


def test_acs_requires_key(cfg, monkeypatch):
    monkeypatch.delenv(cfg["acs"]["api_key_env"], raising=False)
    with pytest.raises(acs.MissingCredentials):
        acs.api_key(cfg)


def test_acs_release_date_fallback():
    assert acs.release_date(2022, {2022: "2023-12-07"}) == ("2023-12-07", True)
    assert acs.release_date(2025, {2025: None}) == ("2027-01-31", False)


def test_compare_with_legacy():
    legacy = pd.DataFrame({"county_fips": ["61"], "tract_code": ["100"], "year": [2019], "median_gross_rent": [1500.0]})
    new = pd.DataFrame({"geoid": ["36061000100"], "year": [2019], "median_gross_rent": [1500.0]})
    rep = acs.compare_with_legacy(new, legacy)
    assert rep["matched_tract_years"] == 1
    assert rep["columns"]["median_gross_rent"]["share_equal"] == 1.0


# ----------------------------------------------------------------------- Zillow
def test_zillow_tidy_and_annualise():
    wide = pd.DataFrame({
        "RegionID": [1, 2], "SizeRank": [1, 2], "RegionName": [10001, 90210], "RegionType": ["zip", "zip"],
        "StateName": ["NY", "CA"], "State": ["NY", "CA"], "City": ["New York", "LA"], "Metro": ["m", "m"],
        "CountyName": ["New York County", "Los Angeles County"],
        "2019-01-31": [3000.0, 5000.0], "2019-02-28": [3100.0, 5000.0], "2020-01-31": [np.nan, 5000.0],
    })
    long = tidy_zori(wide, ["New York County"])
    assert long["zip_code"].unique().tolist() == ["10001"]
    ann = annualise(long)
    row = ann[ann["year"] == 2019].iloc[0]
    assert row["zori_mean"] == pytest.approx(3050.0) and row["n_months"] == 2
    assert 2020 not in ann["year"].tolist()  # missing months are not invented


# -------------------------------------------------------------------------- OSM
def test_osm_query_and_parse():
    from shapely.geometry import box

    polys = poly_strings(box(-74.0, 40.7, -73.99, 40.71), 0.0)
    assert polys[0].startswith("40.700000 -74.000000") or "40.7" in polys[0]
    q = build_query(polys, {"buildings": 'nwr["building"]', "shops": 'nwr["shop"]'}, "2019-07-01T00:00:00Z")
    assert '[date:"2019-07-01T00:00:00Z"]' in q and q.count("out count") == 2
    resp = {"elements": [{"type": "count", "tags": {"total": "7"}}, {"type": "count", "tags": {"total": "3"}}]}
    assert parse_counts(resp, ["buildings", "shops"]) == {"buildings": 7, "shops": 3}
    with pytest.raises(ValueError):
        parse_counts({"elements": []}, ["buildings"])
