# UrbanVision dataset validation report

Generated 2026-12-13T02:24:23 by `python -m src.data_collection.validate_collection`. All values are computed from files on disk.

## 1. Source status

| Source | Status | Detail |
|---|---|---|
| Legacy panel (published study) | collected | ledger {'done': 7} |
| NYC boundaries + tract crosswalks | collected | ledger {'done': 7} |
| ACS 5-year (Census API) | blocked: credentials | set CENSUS_API_KEY (free key: https://api.census.gov/data/key_signup.html) |
| Zillow ZORI (ZIP) | collected | 155 ZIPs, 2015-01-31..2026-10-31 |
| Executed evictions (NYC Open Data) | collected | 126636 records 2017-01-03..2026-12-11 |
| Sentinel-2 L2A composites (GEE) | blocked: credentials | Earth Engine project/auth required (docs/GEE_AUTHENTICATION.md) |
| NAIP aerial chips (GEE) | blocked: credentials | Earth Engine project/auth required (docs/GEE_AUTHENTICATION.md) |
| OpenStreetMap attic counts (optional) | partial | ledger {'done': 1} |
| Mapillary street-level (optional) | disabled | ledger {} |

## 2. Legacy panel audit (`nta_panel_final.csv`)

- Rows per year: {'2012': 224, '2013': 224, '2014': 224, '2015': 224, '2016': 224, '2017': 224, '2018': 224, '2019': 224, '2020': 240, '2021': 240, '2022': 240}
- NTAs: 239 (16 without all years); by borough {'Bronx': 50, 'Brooklyn': 69, 'Manhattan': 39, 'Queens': 82}
- Duplicate NTA-years: 11
- **All-zero columns:** ['eviction_count', 'eviction_rate']
- **Columns constant within every year (no spatial variation):** ['eviction_count', 'eviction_rate', 'zillow_rent_index', 'covid_year']
- **`rent_burden_30plus_pct` contains the target's numerator:** True (same-year r = 0.9118)
- Target exactly 0: 487, exactly 1: 3; rows with zero renter households: 433 (target recorded as [0.0])
- Rows with fewer than 200 renter households: 514
- **Persistence baseline R² (y_t → y_t+1), all years:** 0.9002

| Transition | Persistence R² | n |
|---|---|---|
| 2012->2013 | 0.9729 | 222 |
| 2013->2014 | 0.9116 | 222 |
| 2014->2015 | 0.8955 | 222 |
| 2015->2016 | 0.9761 | 222 |
| 2016->2017 | 0.9754 | 222 |
| 2017->2018 | 0.6835 | 222 |
| 2018->2019 | 0.6714 | 222 |
| 2019->2020 | 0.9457 | 222 |
| 2020->2021 | 0.9768 | 238 |
| 2021->2022 | 0.9822 | 238 |

**Legacy tract→NTA join coverage by ACS vintage (naive GEOID match to 2020 crosswalk):**

| Vintage | Tracts | Share matched |
|---|---|---|
| 2012 | 2057 | 0.9431 |
| 2013 | 2057 | 0.9431 |
| 2014 | 2057 | 0.9431 |
| 2015 | 2057 | 0.9431 |
| 2016 | 2057 | 0.9431 |
| 2017 | 2057 | 0.9431 |
| 2018 | 2057 | 0.9431 |
| 2019 | 2057 | 0.9431 |
| 2020 | 2201 | 1.0 |
| 2021 | 2201 | 1.0 |
| 2022 | 2201 | 1.0 |

Legacy eviction file: keyed by NTA codes? False (examples ['Allerton-Pelham Gardens', 'Allerton-Pelham Gardens', 'Allerton-Pelham Gardens']); keys matching panel codes: 0.

Previously reported LightGBM R² values (kept verbatim, not re-computed): {'published_lightgbm_test_r2': 0.9302, 'published_lightgbm_test_rmse': 0.03372, 'published_lightgbm_test_mae': 0.0185, 'superseded_manuscript_lightgbm_test_r2': 0.9258, 'superseded_readme_lightgbm_test_r2': 0.9214}

### 2b. Same audit restricted to residential NTAs (2020 NTA type 0)

- NTAs: 181; duplicate NTA-years: 11; target exactly 0: 0, exactly 1: 0; zero-renter rows: 0
- **Persistence R², all years:** 0.9098

| Transition | Persistence R² | n |
|---|---|---|
| 2012->2013 | 0.8983 | 178 |
| 2013->2014 | 0.9171 | 178 |
| 2014->2015 | 0.9346 | 178 |
| 2015->2016 | 0.9064 | 178 |
| 2016->2017 | 0.92 | 178 |
| 2017->2018 | 0.9493 | 178 |
| 2018->2019 | 0.9056 | 178 |
| 2019->2020 | 0.8523 | 178 |
| 2020->2021 | 0.8844 | 180 |
| 2021->2022 | 0.91 | 180 |

## 3. Boundaries and crosswalk

- 2020 NTAs: 262 by borough {'Queens': 82, 'Brooklyn': 69, 'Bronx': 50, 'Manhattan': 38, 'Staten Island': 23}; by type {'0 (residential)': 197, '9 (park/open space)': 40, '7 (cemetery)': 14, '6 (special-use (military, Navy Yard, UN, rail yards))': 8, '8 (airport)': 2, '5 (correctional (Rikers Island))': 1}
- NTA land area (km²): {'min': 0.059, 'p10': 0.813, 'median': 2.29, 'p90': 5.715, 'max': 19.439}; invalid geometries: 0
- Legacy panel: Panel identifiers are 2020 NTA codes. Panel NTAs by NTA type: {'0': 181, '9': 34, '7': 14, '6': 7, '8': 2, '5': 1}
- 2010-vintage tracts matched by naive GEOID join: 0.9431; via Census relationship file: 0.999; 2010 tracts split across ≥2 NTAs: 91

## 4. Patch footprints

| Source | Footprint (m) | NTAs | Patches | Per-NTA min/median/max | NTAs below target | Overlapping pairs |
|---|---|---|---|---|---|---|
| naip | 224.0 | 181 | 3591 | 11/20.0/20 | 7 | 0 |
| sentinel2 | 640.0 | 181 | 1176 | 1/6.0/18 | 181 | 2 |

## 5. Temporal overlap of labels and imagery

- Label years (legacy panel): [2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022]
- Imagery years (config (proposed, NOT yet verified)): [2018, 2019, 2020, 2021, 2022, 2023, 2024]
- Input years t with both imagery at t and a label at t+1: [2018, 2019, 2020, 2021] → **4 transitions**
