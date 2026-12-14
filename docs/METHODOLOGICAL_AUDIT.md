# Methodological audit before implementing the UrbanVision model

This audit covers the published study's manuscript (`fnal paper.pdf`), its `expanded_data/` CSVs and the external data sources, and was carried out before any model code was written. Quantities marked [R] are computed by the pipeline and can be reproduced with:

```bash
python -m src.data_collection.import_legacy_panel
python -m src.data_collection.download_boundaries
python -m src.data_collection.validate_collection   # -> data/metadata/dataset_validation_report.md
```

The framework diagram was supplied after the audit was written. It is saved as `docs/figures/framework.png` and mapped to modules in `docs/ARCHITECTURE.md`.

---

## A. Data defects in the legacy panel (`nta_panel_final.csv`)

| # | Finding | Evidence | Consequence | Action taken / planned |
|---|---|---|---|---|
| A1 | **Eviction features are zero in every row.** The eviction file is keyed by NTA *name*, the panel by NTA *code*, so the join matched nothing. | [R] `all_zero_columns = [eviction_count, eviction_rate]`; 0 eviction keys match panel codes | The published eviction feature and its SHAP/ablation results carry no information | Re-collected 126,636 executed residential evictions with coordinates (`download_evictions`); spatial join to 2020 NTAs in Phase 3 |
| A2 | **`zillow_rent_index` is citywide**: one value per year shared by all NTAs, missing before 2015. | [R] constant within every year | It acts as a year dummy, not a neighbourhood rent signal | Collected ZIP-level ZORI (155 NYC ZIPs). ZIP→NTA mapping is in Phase 3. Coverage is biased toward high-rent ZIPs (21 Bronx ZIPs) |
| A3 | **58 of 239 panel NTAs are not residential neighbourhoods**: 34 parks, 14 cemeteries, 7 special-use, 2 airports, Rikers Island. | [R] 2020 NTA `ntatype` | They produce 433 zero-renter rows whose target is recorded as 0 (it is undefined). They also cause the degenerate 0/1 targets (487 zeros, 3 ones) and the extreme year-to-year jumps | Default study population: **181 residential NTAs** (`patches.keep_nta_types: ["0"]`). In that set there are no 0/1 targets and no zero-renter rows |
| A4 | **Duplicate NTA-years.** BX0802 Kingsbridge–Marble Hill appears twice per year (once as Bronx, once as Manhattan), because Marble Hill is in New York County and aggregation grouped by (NTA, borough). | [R] 11 duplicate NTA-years | Two conflicting targets for one unit; the split boosts the apparent sample size | Aggregate by NTA code only (Phase 3) |
| A5 | **2010-vintage tracts were joined to 2020 NTAs by GEOID.** Every tract whose GEOID changed in 2020 was dropped. | [R] 94.3% matched for 2012–2019 vs 100% for 2020+ | NTA totals for 2012–2019 are undercounted, and there is an artificial break in 2020 (224 → 240 rows) | Census 2020↔2010 tract relationship file, area-weighted: 99.9% matched (`spatial_alignment.py`). Area weights assume uniform housing within a tract (limitation) |
| A6 | Target denominator: legacy `renter_hh_total` equals renter-occupied units (B25070_001), **which includes "not computed" households** (no cash rent or zero/negative income). | `renter_hh_total == renter_occupied` in the legacy data | A definitional choice that differs from the usual HUD-style share, which excludes not-computed households | B25070_011 (not computed) is now downloaded. Phase 3 will report both definitions; the published definition stays primary for comparability |
| A7 | Staten Island was excluded "due to limited ACS coverage". | ACS 5-year tables are published for every census tract; the boundary file has 23 SI NTAs | Only 4 boroughs, so leave-one-borough-out has 4 folds | Configurable: `study_area.include_staten_island`. The default stays excluded for comparability with the published study; including it is recommended for spatial evaluation |
| A8 | Internal inconsistencies in the published study (Applied Spatial Analysis and Policy 19:178, 2026). | Table 2 gives borough counts 59/76/55/49; Table 12 gives 50/69/38/82, which matches the data. Split sizes 1,912 + 239 + 478 = 2,629 > 2,512 rows. The text reports an eviction-rate SHAP value (0.0121, rank 9), but `eviction_rate` is zero in every row of the released panel (A1), and Table 9 lists a different feature at rank 9. Pre-publication drafts gave R² 0.9258 and 0.9214; the published value is 0.9302 | The published eviction attribution cannot come from the released panel | The published values (R² 0.9302, RMSE 0.03372, MAE 0.0185) are stored in `legacy.reported_results` and never mixed with new results. The author should decide whether the eviction point needs a correction notice |
| A9 | **The crowding feature measures owners, not renters.** Legacy `severe_crowding_renter` equals ACS B25014_007 (*owner*-occupied, >2.00 occupants per room), not B25014_013 (renter). Its denominator `renter_hh_crowding_total` is B25014_001 (all occupied units). | [R] Re-downloaded from the Census API: legacy column = B25014_007 in 8,372/8,372 tract-years tested (2012, 2016, 2019, 2022); agreement with B25014_013 is 57.5%. Legacy `severe_crowding_rate` is 0 in 54.2% of NTA-years (mean 0.00093) | The published "severe crowding" feature is owner crowding over all households, so it is near-zero and mislabelled | `download_acs` now pulls B25014_008/012/013. Phase 3 defines renter severe crowding as (B25014_012 + B25014_013) / B25014_008 (>1.5 occupants per room). The legacy column is kept only to reproduce the published model |

## B. Leakage and validity of the forecasting design

**B1. The previous study is same-year estimation, not forecasting, and its top feature encodes the target.** Every household in the 50%+ group is also counted in `rent_burden_30plus_pct`. [R] The 30%+ share reconstructs exactly from B25070_007…010 / B25070_001. It is used as a same-year feature (r = 0.91 with the target), alongside other same-year ACS variables. The manuscript calls this "construct proximity" rather than leakage. For any claim of *forecasting* it is target leakage. **In UrbanVision, every ACS input is lagged and must have been published before the forecast cutoff (B3).**

**B2. Persistence is a very strong baseline. R² on levels is therefore not informative.**
- [R] Predicting y(t+1) = y(t) gives R² = 0.910 on residential NTAs (1,784 pairs, BX0802 duplicates removed; 0.85–0.95 per transition). The validation report's 0.903 includes the duplicated BX0802 rows, which pair that NTA's Bronx and Manhattan rows across years. Two-year persistence, y(t+1) = y(t−1), gives 0.812 (0.70–0.85 per transition); this is the relevant baseline when the latest admissible ACS vintage is t−1.
- On the published test set (2021–2022, n = 478 after merging BX0802) it gives R² 0.979, RMSE 0.0183 and MAE 0.0122. The published LightGBM gave 0.9302, 0.0337 and 0.0185, so persistence wins on all three metrics, even though LightGBM used same-year inputs. Per year: 0.977 (2021) and 0.981 (2022).

The cause is structural: consecutive ACS 5-year vintages share 4 of their 5 survey years, so y(t+1) ≈ 0.8·y(t) + 0.2·(new survey year) plus sampling noise. Consequences:
- Report a **skill score relative to persistence** (1 − MSE_model/MSE_persistence) and **R² on the change** Δy = y(t+1) − y(t) as primary metrics. Report level R² only as a secondary metric.
- Every model, baseline included, gets y(t) or the latest published y as an input. The question is whether anything adds information *beyond* persistence.
- ACS margins of error are of the same order as typical year-to-year changes in small NTAs. Phase 3 will quantify this from the downloaded MOEs. Gains smaller than the noise floor must not be over-interpreted.

- [R] **Phase 3, corrected panel** (`build_panel`, `forecast_samples`): under the primary protocol, persistence (latest admissible vintage carried forward) gives pooled R² 0.820 for t = 2014–2023 (1,810 NTA-years; 0.67–0.88 per transition, lowest at t = 2021 where the input is 3 years old) and 0.778 for t = 2018–2023 (1,086). Release-date protocol: 0.917 and 0.898.
- [R] **Noise floor.** With NTA MOEs aggregated from tracts (root sum of squares) and the Census overlapping-period formula SE(Δ) = √(1−C)·√(SE₁²+SE₂²), sampling noise is ≈65% of var(Δy) (primary, t = 2014–2023; 64% for 2018–2023; 68–70% release protocol). R² on Δy is therefore capped near 0.30–0.36. Approximation: tract errors treated as independent and apportioned MOEs scaled by area weight.

**B3. Publication lag defines what "available at year t" means.** An ACS 5-year vintage t is released around December of t+1 (2020 was delayed to March 2022). A forecast issued at the end of calendar year t therefore has ACS ≤ t−1 and imagery ≤ t. Two protocols will be implemented in Phase 3:
- **Primary (strict calendar cutoff, 31 Dec of year t):** ACS(t−1) + imagery(t) → ACS(t+1).
- **Sensitivity (release-date cutoff):** ACS(t) at its release date, plus imagery acquired up to that date → ACS(t+1).

The gap between ACS release and current conditions is where timely imagery could genuinely add value. That framing makes for a defensible contribution, rather than claiming imagery beats socioeconomic data in general. Release dates are in `configs/acs_release_dates.yaml`. **They were entered from recollection and are marked unverified; check them against the Census release announcements before Phase 3.**

**B4. Other look-ahead sources.**
- Zillow revises and re-smooths ZORI history, so today's file is not the real-time vintage (documented and unavoidable).
- Present-day OSM would leak future mapping, so OSM is queried with dated attic snapshots.
- Executed evictions are dated by execution date. Aggregation must use only events up to the cutoff.

**B5. Spatial leakage.**
- (i) For pre-2020 vintages, 91 2010-tracts are split across two or more 2020 NTAs, so neighbouring NTAs share source data. Spatial folds need buffers, or must be evaluated on 2020+ vintages.
- (ii) In the GAT, held-out nodes must be excluded from message passing (inductive masking), or their features used only from before the cutoff.
- (iii) Patch footprints come from one citywide grid with one NTA per cell, so no image area appears in two NTAs. [R] 0 overlapping NAIP footprints.

**B6. Preprocessing leakage.** Scalers, imputers and feature selection are fit on training folds only. Image normalisation uses fixed pretrained-backbone statistics, so no data-dependent fitting is needed.

**B7. NAIP radiometry differs between years.** [R] Mean digital numbers over the same 3,591 patches: NIR 128 (2019, Aug–Sep), 103 (2021, Oct–Nov flights), 169 (2022, Jul–Sep, first 1,064 chips); RGB 122, 123, 152. Image change between years therefore mixes neighbourhood change with season, sun angle and processing. A spectral water index on these uint8 values was unusable (on all-land patches it flagged 26% of 2019 and 64% of 2021 pixels as water), so chip quality uses the geometric land share instead (`image_manifest.py`). Consequences: (i) embeddings must be normalised per NAIP year (or the year included as a covariate) before differencing; (ii) a "season/year only" control, i.e. the model with image embeddings replaced by per-year means, is needed to show that any image gain is not a year effect.

## C. Dataset compatibility and sample size

| Item | Value | Implication |
|---|---|---|
| Label years (legacy) | 2012–2022 | ACS 2023 and 2024 vintages need `CENSUS_API_KEY` (the Census API now rejects keyless requests) |
| Imagery years | proposed 2018–2024; **not yet verified** | `download_satellite --probe-only` reports real Sentinel-2 L2A coverage over NYC. Coverage may start later than 2018 |
| One-year-ahead transitions with imagery | [R] 4 (t = 2018–2021) with legacy labels; up to 6 if ACS 2023–2024 are added | About 724–1,086 supervised NTA-years in total. A temporal test set of 1–2 years is roughly 181–362 observations |
| Sentinel-2 patches (640 m footprint) | [R] 1,176 total; median **6** per NTA (1–18) | 20 distinct 10 m patches per NTA is impossible without overlap, because the median NTA covers 2.3 km². The "33,460 patches" target would mean duplicated imagery |
| NAIP patches (224 m footprint, 1 m GSD) | [R] 3,591 total; 20 per NTA for 174 of 181 NTAs | NAIP is not annual (the probe determines the years). It needs a "most recent NAIP ≤ cutoff" rule and an age-of-imagery feature |
| Storage | about 0.2 MB per NAIP chip, so about 0.7 GB per NAIP year; Sentinel-2 RGB about 0.9 GB for 7 summers | This machine had about 3.5 GB free. Use Colab with Google Drive for imagery |

## D. Model-design implications (recommendations for Phases 4–7)

1. **Start small.** With about 700–1,100 labelled NTA-years, use frozen DINOv2 ViT-S/14 embeddings (384-d) cached once, small heads (≤ 100k trainable parameters), strong weight decay, and early stopping on a temporally later validation year. End-to-end fine-tuning is not justified at this sample size and stays an optional experiment.
2. **Every module has to beat persistence + LightGBM on Δy.** The GAT, GRU, reliability gating and MC dropout each enter the paper only if their ablation shows a gain larger than the across-seed standard deviation. A null result for a module is reported as such.
3. **The temporal encoder has limited headroom.** ACS targets are 5-year moving windows, and NAIP adds only 2–3 image dates in the window. Begin with lagged features; justify the GRU by ablation.
4. **Domain shift for DINOv2.** It is pretrained on natural images, and 10 m Sentinel-2 upsampled about 3.5× to 224 px is far from that domain. NAIP at 1 m is closer. Comparing the two imagery sources is itself an informative experiment.
5. **Plausibility of the visual signal.** Severe rent burden is a ratio of rent to renter income, which is not directly visible from above. Imagery mainly captures built form, density and greenery. "Imagery compensates for missing socioeconomic data" is a hypothesis to test with the robustness suite, not an expected outcome.
6. **Uncertainty.** Split-conformal guarantees need exchangeability, which temporal shift violates (the 2020 COVID break, eviction moratoria). Report empirical coverage per year and per borough, and make no guarantee claims under shift.
7. **Spatial diagnostics.** Moran's I of residuals must use NTA-level contiguity weights. The previous study's borough-level version (n = 4) is not meaningful.

## E. Computational limitations

- Earth Engine `getDownloadURL` is size-limited, so composites are exported as 1,024 px tiles (about 8 MB each) or as Drive export tasks.
- The public Overpass server is slow: one NTA-year took 2–3 minutes with retries. Full OSM collection (181 × 7 queries) takes hours and is optional.
- DINOv2 ViT-S/14 inference on about 3.6k chips × a few years is minutes on a GPU or Apple MPS. Training heads on cached embeddings is CPU-feasible.
