# Reproducibility: tract-level observability and shortcut audit (Direction C)

This document covers the paper in `paper_c/`. Every number in it comes from the files in
`results/tract_audit/` and `results/cv_audit/`, which the commands below write. No result
uses synthetic data. Synthetic smoke runs (`UV_SMOKE=1`) write only to `results/_smoke/`.

## 1. Environment

| Item | Value |
|---|---|
| Hardware used | Apple M2, 8 cores, 8.6 GB RAM, MPS GPU (embedding only) |
| Python | 3.12.2 (`.venv/`) |
| Key packages | torch 2.12.0, torchvision 0.27.0, transformers 5.12.1, scikit-learn 1.5.2, numpy 2.2.6, pandas 2.2.3, scipy 1.14.1, libpysal |
| Full list | `requirements.txt` |

All analysis after embedding runs on the CPU. We used `OMP_NUM_THREADS=2` when three jobs ran at once.

## 2. Credentials (not in the repository)

| Source | Needed for | How it is supplied |
|---|---|---|
| Google Earth Engine | NAIP chip download | `docs/GEE_AUTHENTICATION.md` |
| US Census API key | ACS download | environment variable `CENSUS_API_KEY` |

No key is stored in the repository or in any log.

## 3. Data sources

| Data | Source | Script | Output |
|---|---|---|---|
| NAIP 2017, 2019, 2021, 2022 | USDA/NAIP/DOQQ via Earth Engine. Chips are 224 px at 1 m GSD (224 m on a side). | `src/data_collection/download_naip.py` | `data/raw/imagery/naip/`, `patches_naip.geojson` |
| ACS 5-year 2012–2024 (tract), core tables | Census API | `src/data_collection/download_acs.py` | `data/raw/socioeconomic/` |
| ACS B17001 (poverty), B15003 (education) | Census API | `src/data_collection/download_acs_extra.py` | `data/raw/socioeconomic/acs_extra/` and ledger |
| 2010→2020 tract relationship file, 2020 tracts | Census TIGER | `src/data_collection/download_boundaries.py` | `data/raw/boundaries/` |

Request ledgers (`*.jsonl`) record each URL (without the key), its timestamp and the row count.

## 4. Pipeline (run from the repository root)

```bash
# 4.1 Panel: tracts x years, targets with sampling variances psi = (MOE/1.645)^2
python -m src.preprocessing.build_tract_panel           # -> data/processed/tract_panel.csv

# 4.2 Embeddings (frozen encoders; MPS or CPU)
python scripts/extract_embeddings.py                    # DINOv2-small (CLS + mean)
python scripts/extract_embeddings_alt.py --model clip
python scripts/extract_embeddings_alt.py --model resnet50
python scripts/extract_embeddings_alt.py --model satlas

# 4.3 Main audit (four holdout schemes, four encoders, six targets; B = 1000)
python -m src.experiments.tract_framework --tag _a --targets log_housing_density log_median_income rent_burden_50plus
python -m src.experiments.tract_framework --tag _b --targets log_pop_density bachelors_plus poverty_rate
python -m scripts.merge_tract_runs                      # -> metrics.csv, indicators.csv (verified identical)

# 4.4 Further analyses
python -m src.experiments.tract_temporal                # 2017/19 -> 2021/22 transfer
python -m src.experiments.lag_decomposition             # Census lag decomposition E1-E3
python -m src.experiments.tract_fh                      # Fay-Herriot + data fission
python -m src.experiments.tract_fh_sensitivity          # psi scaled by c in {0.5,1,2,4}
python -m src.experiments.tract_coverage                # chip-coverage strata + dose-response
python -m src.experiments.tract_ablation                # head, PCA, DINOv2 pooling, fusion, blocks

# 4.5 Figures
python scripts/make_fig_framework_c.py
python scripts/make_fig_tract_audit.py
python scripts/make_fig_tract_extra.py
python scripts/make_fig_tract_more.py           # holdout-scale, temporal, example chips
python scripts/make_fig_map_c.py              # map figure + results/tract_audit/map_residual_moran.csv

# 4.6 Manuscript
cd paper_c && tectonic main.tex
```

## 5. Model identifiers (pinned)

| Encoder | Identifier | Revision | Feature |
|---|---|---|---|
| DINOv2-small | `facebook/dinov2-small` | `ed25f3a31f01632728cabb09d1542f84ab7b0056` | CLS ⊕ mean patch token, 768-d |
| CLIP | `openai/clip-vit-base-patch16` | `57c216476eefef5ab752ec549e440a49ae4ae5f3` | pooled image output, 768-d |
| ResNet50 | torchvision `IMAGENET1K_V2` | (torchvision 0.27.0) | global average pool, 2048-d |
| SatlasPretrain aerial Swin-v2-B (single image, NAIP) | `torchgeo/satlas` `aerial_swinb_si-e4169eb1.pth` | `081d6607431bf36bdb59c223777cbb267131b8f2` | pooled backbone, 1024-d |

The CLIP weights were deleted after extraction to free disk space. The cached
embeddings (`data/processed/embeddings/naip_clip.npz`) and the pinned revision above are kept.
Re-extraction downloads the same revision.

## 6. Randomness

| Component | Seed / rule |
|---|---|
| Spatial blocks | KMeans(10, `n_init=20`, `random_state=0`) on NTA centroids. The same blocks are used at NTA and tract level. |
| Tract and NTA 5-fold | GroupKFold (deterministic given the sort order) |
| Block bootstrap | `common.nta_bootstrap`, `default_rng(seed=0)`, resampling tracts (all years of a tract together), B = 1000 (main) and B = 500 (coverage, ablation) |
| Gaussian process | `random_state=0`; hyperparameters fit on a 400-location subsample, also seeded |
| Data fission | `default_rng(7919·rep + 13)`, rep = 0..7 (`tract_fh`); `default_rng(104729·rep + 100c)`, rep = 0..5 (`tract_fh_sensitivity`) |
| Coverage dose-response | chip subsets drawn with `default_rng(100 + draw)` |
| Gradient boosting (ablation) | `random_state=0` |

## 7. Runtimes (Apple M2)

| Step | Time |
|---|---|
| Embedding: DINOv2 / CLIP / ResNet50 / Satlas (14,364 chips) | 3.5 / 11 / 4 / 22 min |
| `tract_framework` per run (3 targets × 4 encoders × 4 schemes) | about 12 min |
| `tract_fh`, `tract_fh_sensitivity` | about 10 min and about 25 min |
| `tract_coverage`, `tract_ablation` | about 15 min and about 60 min |

## 8. Output files used by the paper

| Paper item | File |
|---|---|
| Table 2, Fig. 2 | `results/tract_audit/metrics.csv`, `indicators.csv`, `reliability.json` |
| Table 3 | `results/tract_audit/temporal.csv` |
| Fig. 3 | `results/tract_audit/lag_decomposition.csv`, `lag_gradient.csv`, `lag_selfcov.csv` |
| Table 4 | `results/tract_audit/fay_herriot.csv`, `fh_sensitivity.csv` |
| Table 5, Fig. 4 | `results/tract_audit/coverage_strata.csv`, `coverage_dose.csv` |
| Table 6 | `results/tract_audit/ablation.csv` |
| NTA background (Sec. 5.1) | `results/cv_audit/` |

## 9. Known limits on reproducibility

- **NAIP via Earth Engine.** Earth Engine re-tiles imagery, so a re-download may differ
  in the last bit. Chip footprints are in `data/metadata/patches_naip.geojson` and the export ledger in
  `data/metadata/ledger_naip.jsonl`.
- **ACS revisions.** The Census Bureau occasionally revises published ACS values. The
  request ledgers record the download dates.
- **MPS float32.** Embeddings computed on MPS can differ from CPU embeddings at about
  1e-5. This does not change any reported digit.
