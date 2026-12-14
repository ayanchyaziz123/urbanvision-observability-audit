# Dataset collection guide

Every collector is resumable. Completed work is recorded in `data/metadata/ledger_<source>.jsonl` and skipped on rerun, and partial downloads continue from their `.part` file. Each collector refuses to start a download if free disk space would drop below `download.min_free_gb`.

Run everything (steps without credentials are skipped and reported):

```bash
python -m src.data_collection.run_all
```

| Step | Command | Credentials | Output |
|---|---|---|---|
| Legacy panel import and audit | `python -m src.data_collection.import_legacy_panel` | none (set `legacy.source_dir`) | `data/raw/socioeconomic/legacy/`, `data/metadata/legacy_{schema,audit}.json` |
| Boundaries and crosswalks | `python -m src.data_collection.download_boundaries` | none | `data/raw/boundaries/*`, `data/processed/crosswalk_tract2010_nta2020.csv`, `data/metadata/boundary_inspection.json` |
| Patch footprints | `python -m src.preprocessing.image_patching --source naip` (or `sentinel2`) | none | `data/metadata/patches_<source>.geojson` and summary |
| ACS 5-year tracts | `python -m src.data_collection.download_acs --verify-against-legacy` | `CENSUS_API_KEY` | `data/raw/socioeconomic/acs/acs_tract_long.csv`, `data/metadata/acs_legacy_comparison.json` |
| Zillow ZORI | `python -m src.data_collection.download_zillow` | none | `data/raw/socioeconomic/zillow/` |
| Executed evictions | `python -m src.data_collection.download_evictions` | none | `data/raw/socioeconomic/evictions/` |
| Sentinel-2 L2A composites | `python -m src.data_collection.download_satellite [--probe-only \| --dry-run \| --export-to-drive]` | Earth Engine | `data/raw/satellite/sentinel2/<year>_<season>/` |
| NAIP chips | `python -m src.data_collection.download_naip [--probe-only] [--max-chips N]` | Earth Engine | `data/raw/aerial/naip/<year>/<patch_id>.tif` |
| OSM attic counts (optional) | `python -m src.data_collection.download_osm --set osm.enabled=true` | none (slow public server) | `data/raw/socioeconomic/osm/osm_counts.csv` |
| Mapillary (optional) | `python -m src.data_collection.download_mapillary --set mapillary.enabled=true` | `MAPILLARY_ACCESS_TOKEN` | `data/raw/streetview/mapillary/` |
| Validation report | `python -m src.data_collection.validate_collection` | none | `data/metadata/dataset_validation_report.{md,json}` |

## Credentials

- **Census API key** (free): https://api.census.gov/data/key_signup.html, then `export CENSUS_API_KEY=...`. Keys are passed as a query parameter and redacted from all logs and error messages.
- **Earth Engine**: see [GEE_AUTHENTICATION.md](GEE_AUTHENTICATION.md).
- **Mapillary**: https://www.mapillary.com/dashboard/developers, then `export MAPILLARY_ACCESS_TOKEN=MLY|...`. The token is sent in a header, never in URLs.

## Source-specific notes

- **Sentinel-2.** The collection is `COPERNICUS/S2_SR_HARMONIZED`. Each summer composite (1 Jun – 30 Sep) is a median over clear pixels: by default, Cloud Score+ `cs_cdf ≥ 0.60` removes cloud and cloud shadow, and scenes are first filtered to `CLOUDY_PIXEL_PERCENTAGE < 60`. The `valid_obs` band counts clear observations per pixel and is used later as an image-quality indicator. Tiles are pixel-aligned to one EPSG:32618 grid, so a pixel always sits in the same tile across years. The availability probe records scene counts, acquisition dates and MGRS tiles. Years with fewer than `min_images_per_composite` scenes are skipped and recorded, not filled in.
- **NAIP** is not annual. The probe records the real years, dates, bands and native resolutions over NYC. Chips are resampled to a constant 1 m GSD over fixed 224 m footprints, and each chip is tagged with its DOQQ acquisition date.
- **ACS.** The variables reproduce the legacy columns (see `acs.variables`) plus margins of error. Census sentinel values (−666666666 and similar) become missing. `--verify-against-legacy` compares every overlapping tract-year with the legacy file; check `acs_legacy_comparison.json` before trusting the mapping. Vintages ≤ 2019 use 2010 tracts and are mapped to 2020 NTAs through the Census relationship file.
- **Zillow ZORI.** History is revised by Zillow, so this is not real-time data. Coverage is limited to ZIPs with enough listings.
- **Evictions.** Executed marshal evictions from 2017 onward. Only non-identifying fields are kept (no addresses, docket numbers or names). There is a structural break during the 2020–2022 moratoria.

## Licences and terms

ACS and the Census relationship files are U.S. Government works. NYC Open Data is public. Sentinel-2 data are Copernicus open data. NAIP is USDA public domain. Zillow Research data are free with attribution, under Zillow's terms of use. OSM is ODbL. Mapillary images are CC BY-SA 4.0.
