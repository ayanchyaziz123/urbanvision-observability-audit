# UrbanVision

**Explainable Multimodal Geospatial Learning for Housing Affordability Forecasting Using Satellite Imagery and Socioeconomic Indicators**

UrbanVision extends *AI-Driven Housing Affordability Forecasting in New York City: An NTA-Level Panel Analysis using Ensemble Machine Learning*. It forecasts the share of renter households paying ≥ 50% of income on housing (`rent_burden_50plus_pct`, ACS B25070) one year ahead for NYC Neighborhood Tabulation Areas. It combines Sentinel-2 and NAIP imagery with socioeconomic indicators.

> **Read first:** [docs/METHODOLOGICAL_AUDIT.md](docs/METHODOLOGICAL_AUDIT.md). The audit of the legacy data found defects and leakage risks that change how the study must be designed.

> **Architecture:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) maps the framework diagram to planned modules. The model is not implemented yet.

## Status

| Phase | Scope | Status |
|---|---|---|
| 1 | Repository, configuration, dependencies | **done** |
| 2 | Automated dataset collection and validation | **done**. Collectors needing credentials (ACS, Earth Engine, Mapillary) are implemented and tested offline; they have not been run against the live services |
| 3 | Geographic alignment, image preprocessing, manifest | partly done: tract crosswalk, patch footprints, cloud masking |
| 4–8 | Embeddings and baselines, UrbanVision model, training and evaluation, ablation/robustness/XAI, figures | not started |

`train.py`, `evaluate.py`, `src/models`, `src/training`, `src/evaluation` and `src/explainability` do not exist yet. They will be added in their phases.

## Installation

```bash
python3.11 -m venv .venv && source .venv/bin/activate   # Python 3.11 recommended; 3.12 also works
pip install -r requirements.txt
pytest -q                                                 # 31 tests, synthetic inputs only
```

## Data collection

```bash
export CENSUS_API_KEY=...            # free: https://api.census.gov/data/key_signup.html
export EE_PROJECT=...                # Earth Engine project, see docs/GEE_AUTHENTICATION.md
python -m src.data_collection.run_all                         # everything; steps without credentials are skipped
python -m src.data_collection.download_satellite --probe-only # real Sentinel-2 availability
python -m src.data_collection.download_satellite              # summer composites, resumable tiles
python -m src.data_collection.download_naip --probe-only      # real NAIP years over NYC
python -m src.data_collection.validate_collection             # data/metadata/dataset_validation_report.md
```

Per-source details, outputs and licences are in [docs/DATA_COLLECTION.md](docs/DATA_COLLECTION.md). Colab users can start from `notebooks/01_data_collection_colab.ipynb`.

## Configuration

Everything lives in `configs/default.yaml`. Override any key from the command line, for example `--set study_area.include_staten_island=true` or `--set time.imagery_years=[2019,2024]`. ACS release dates (used for the forecast cutoff) are in `configs/acs_release_dates.yaml` and still need verification.

## Repository layout (current)

```
configs/            default.yaml, acs_release_dates.yaml
docs/               ARCHITECTURE.md (framework diagram + plan), METHODOLOGICAL_AUDIT.md, DATA_COLLECTION.md, GEE_AUTHENTICATION.md, LIMITATIONS.md
src/utils/          config, logging, resumable HTTP with retries, task ledger
src/data_collection import_legacy_panel, download_{boundaries,acs,zillow,evictions,satellite,naip,osm,mapillary},
                    gee_utils, validate_collection, run_all
src/preprocessing/  spatial_alignment (tract crosswalk), image_patching (footprints), cloud_masking
tests/              unit and integration tests (synthetic data only)
data/               raw/, processed/, metadata/ (generated, not versioned)
```

## Reproducibility rules

- Synthetic data is used only in `tests/` for software testing and is labelled as such. No reported number comes from synthetic data.
- The earlier study's published results (Rahman et al. 2026, *Applied Spatial Analysis and Policy* 19:178; LightGBM test R² 0.9302) are stored in the config. They are never presented as new results.
- Every collector records sources, hashes and failures in ledgers. The validation report is generated from files on disk.

## Citation

Previous study: Rahman, A. *AI-Driven Housing Affordability Forecasting in New York City: An NTA-Level Panel Analysis using Ensemble Machine Learning* (Springer). Add the full reference (journal, volume, DOI) before release.
