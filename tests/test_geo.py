"""Tests for crosswalks, patch sampling, tiling and Earth Engine guards (SYNTHETIC geometry)."""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from src.data_collection import gee_utils
from src.data_collection.download_satellite import plan, season_window
from src.preprocessing.cloud_masking import scl_cloud_fraction, valid_fraction
from src.preprocessing.image_patching import sample_patch_footprints
from src.preprocessing.spatial_alignment import apportion_counts, tract10_to_nta20_weights, tract10_to_tract20_weights


# ------------------------------------------------------------------- crosswalk
@pytest.fixture
def rel():
    # 2010 tract A splits 75/25 into 2020 tracts X and Y; 2010 tract B maps wholly to Y.
    return pd.DataFrame({
        "GEOID_TRACT_10": ["36061000100", "36061000100", "36061000200"],
        "GEOID_TRACT_20": ["36061000101", "36061000102", "36061000102"],
        "AREALAND_TRACT_10": [400.0, 400.0, 100.0],
        "AREALAND_TRACT_20": [300.0, 200.0, 200.0],
        "AREALAND_PART": [300.0, 100.0, 100.0],
        "AREAWATER_PART": [0.0, 0.0, 0.0],
    })


def test_tract_weights_sum_to_one(rel):
    w = tract10_to_tract20_weights(rel)
    assert w.groupby("geoid10")["weight"].sum().tolist() == pytest.approx([1.0, 1.0])
    assert w.loc[(w.geoid10 == "36061000100") & (w.geoid20 == "36061000101"), "weight"].item() == pytest.approx(0.75)


def test_apportion_conserves_totals(rel):
    equiv = pd.DataFrame({"geoid": ["36061000101", "36061000102"], "ntacode": ["MN0101", "MN0102"]})
    w = tract10_to_nta20_weights(rel, equiv)
    tracts = pd.DataFrame({"geoid": ["36061000100", "36061000200"], "renters": [400.0, 100.0]})
    out = apportion_counts(tracts, w, ["renters"], "geoid", "geoid10")
    assert out["renters"].sum() == pytest.approx(500.0)
    assert out.set_index("nta_code").loc["MN0101", "renters"] == pytest.approx(300.0)


def test_equivalency_must_be_one_to_one(rel):
    equiv = pd.DataFrame({"geoid": ["36061000101", "36061000101"], "ntacode": ["A", "B"]})
    with pytest.raises(ValueError):
        tract10_to_nta20_weights(rel, equiv)


# ------------------------------------------------------------------- patching
@pytest.fixture
def ntas():
    # Two adjacent 2 km x 1 km neighbourhoods and one tiny 100 m one (UTM 18N).
    x0, y0 = 580_000, 4_500_000
    return gpd.GeoDataFrame({"nta2020": ["A", "B", "T"]}, geometry=[
        box(x0, y0, x0 + 2000, y0 + 1000), box(x0 + 2000, y0, x0 + 4000, y0 + 1000),
        box(x0 + 5000, y0, x0 + 5100, y0 + 100)], crs="EPSG:32618")


def test_patches_unique_non_overlapping_and_capped(ntas):
    p = sample_patch_footprints(ntas, footprint_m=224, n_per_nta=20, min_inside_fraction=0.5)
    regular = p[~p["fallback_centre"]]
    assert p.groupby("nta_code").size()[["A", "B"]].max() <= 20
    assert not regular.duplicated(["grid_row", "grid_col"]).any()           # one NTA per cell
    j = gpd.sjoin(regular[["patch_id", "geometry"]], regular[["patch_id", "geometry"]], predicate="overlaps")
    assert (j["patch_id_left"] != j["patch_id_right"]).sum() == 0          # no overlapping footprints
    assert p["patch_id"].is_unique


def test_small_nta_gets_one_fallback_patch(ntas):
    p = sample_patch_footprints(ntas, footprint_m=224, n_per_nta=20)
    t = p[p["nta_code"] == "T"]
    assert len(t) == 1 and bool(t["fallback_centre"].iloc[0])


def test_patches_deterministic(ntas):
    a = sample_patch_footprints(ntas, footprint_m=224, n_per_nta=5, strategy="random", seed=1)
    b = sample_patch_footprints(ntas, footprint_m=224, n_per_nta=5, strategy="random", seed=1)
    assert a["patch_id"].tolist() == b["patch_id"].tolist()
    assert np.allclose(a["x_center"], b["x_center"])


def test_patches_need_metric_crs(ntas):
    with pytest.raises(ValueError):
        sample_patch_footprints(ntas.to_crs("EPSG:4326"))


# --------------------------------------------------------------------- tiling
def test_tile_grid_is_pixel_aligned_and_covers_area():
    geom = box(-74.02, 40.70, -73.95, 40.76)
    tiles = gee_utils.make_tile_grid(geom, "EPSG:32618", tile_size_px=256, scale_m=10)
    assert tiles
    for t in tiles:
        xmin, ymin, xmax, ymax = t["bounds"]
        assert xmax - xmin == 2560 and ymax - ymin == 2560
        assert xmin % 2560 == 0 and ymin % 2560 == 0
    union = gpd.GeoSeries([box(*t["bounds"]) for t in tiles], crs="EPSG:32618").union_all()
    target = gpd.GeoSeries([geom], crs="EPSG:4326").to_crs("EPSG:32618").iloc[0]
    assert union.contains(target)
    assert gee_utils.crs_transform(tiles[0]["bounds"], 10)[:2] == [10, 0]


def test_satellite_plan_offline(cfg):
    p = plan(cfg)  # no boundaries on disk -> bbox fallback
    assert p["n_tiles_per_composite"] > 0 and p["bands"][-1] == "valid_obs"


def test_season_window_end_is_exclusive(cfg):
    assert season_window(cfg, 2020, "summer") == ("2020-06-01", "2020-10-01")


def test_gee_requires_project(cfg, monkeypatch):
    monkeypatch.delenv("EE_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with pytest.raises(gee_utils.GEEUnavailable):
        gee_utils.initialize_ee(cfg)


def test_quality_helpers():
    assert valid_fraction(np.array([[0, 1], [2, 3]]), min_obs=2) == 0.5
    assert scl_cloud_fraction(np.array([0, 4, 9, 3])) == pytest.approx(2 / 3)
