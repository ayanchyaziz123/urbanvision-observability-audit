# Tract-level observability audit: results summary (2026-12-14)

All numbers are from `results/tract_audit/` (code: `src/experiments/tract_*.py`,
`src/experiments/lag_decomposition.py`). Real ACS/NAIP data; no synthetic data.
Units: 2020 census tracts (4 boroughs) with >= 1 NAIP chip: 1,813 tracts; primary years
ACS 2021-22 with NAIP 2021-22 (native tracts). Encoders frozen: DINOv2-small, CLIP
ViT-B/16, ResNet50 (ImageNet), SatlasPretrain aerial Swin-v2-B (trained on NAIP).
Target classes were fixed before any tract result was computed.

## 1. Spatial holdouts, geographic baselines, Census (cluster = 10 spatial blocks)

| Target (class) | Reliability | Image R2 tracts held out | Image R2 clusters held out | Coord GP R2 clusters | Image increment over coords (clusters) | Image increment over Census (clusters) |
|---|---|---|---|---|---|---|
| Housing density (physical) | 0.99 | 0.48–0.59 | 0.42–0.57 | -0.01 | +0.21 to +0.25 | +0.10 to +0.14 |
| Population density (phys.-demogr.) | 0.98 | 0.42–0.52 | 0.37–0.49 | -0.05 | +0.32 to +0.40 | +0.15 to +0.19 |
| Bachelor's+ (socioeconomic) | 0.94 | 0.31–0.43 | 0.03–0.17 | 0.33 | -0.04 to +0.07 | ~0 |
| Median income (socioeconomic) | 0.85 | 0.21–0.29 | -0.01–0.05 | 0.29 | +0.02 to +0.05 | 0 |
| Poverty (socioeconomic) | 0.80 | 0.14–0.18 | 0.02–0.06 | 0.20 | 0.00 to +0.04 | ~0 |
| Rent burden (socioeconomic) | 0.44 | 0.05–0.06 | -0.01–0.00 | 0.02 | -0.01 to +0.02 | 0 |

Ranges are across the four encoders; CLIP is best or tied-best on most targets; the
NAIP-trained Satlas encoder is never clearly better than CLIP. 95% tract-block bootstrap
CIs in `metrics.csv` (figure: `results/figures/tract_observability.pdf`).
Shortcut loss (share of tract-holdout image R2 lost under cluster holdout): 4–11%
physical vs 59–120% socioeconomic.

## 2. Temporal + spatial transfer (train NAIP/ACS 2017+2019, test 2021+2022, held-out clusters)

| Target | Image (CLIP) | Image range (4 enc.) | Census t-1 | Coord GP |
|---|---|---|---|---|
| Housing density | 0.54 | 0.37–0.54 | 0.37 | -0.19 |
| Population density | 0.47 | 0.32–0.47 | 0.25 | -0.11 |
| Bachelor's+ | 0.14 | -0.06–0.14 | 0.70 | 0.38 |
| Median income | -0.18 | -0.22 to -0.13 | 0.75 | 0.15 |
| Poverty | 0.01 | -0.03–0.01 | 0.51 | 0.23 |
| Rent burden | -0.02 | -0.03 to -0.02 | 0.12 | 0.02 |

## 3. Census-covariate lag decomposition (no images; tract level)
See `lag_decomposition.csv`, figure `tract_lag_gradient.pdf`. Gap R2(lag 0) - R2(lag 5)
with non-circular covariates: density/education <= 0.005 (none); income 0.080 (overlap
term 0.052 + real drift ~0.006/yr; R2 keeps falling after k = 5); poverty 0.062 (almost
all overlap term; self-covariance drop at k = 5 equals the MOE-implied shared-error
excess); rent burden 0.025. Crosswalk penalty < 0.017. All gaps are below the
shared-error bound (noise share). The overlap term cannot separate shared sampling
error from same-period real information; we report it as an upper bound on (a).
Unexplained: population-density covariate R2 rises with lag (0.29 -> 0.35).
NTA-level correction: the earlier 0.17 gap (full covariates, rent burden) is mainly
definitional (contemporaneous rent and income define rent burden); with non-circular
covariates the NTA gap is 0.028.

## 4. Fay-Herriot gains validated by data fission (a = 1, 8 reps; SE ~ 0.01–0.06)

| Target | Intercept | Coord GP | Image (CLIP) | Census lag5 | Census lag5 + image | Model-based (census lag5) |
|---|---|---|---|---|---|---|
| Housing density | -0.06 | -0.08 | -0.12 | -0.17 | -0.17 | +0.11 |
| Population density | -0.06 | -0.06 | -0.05 | -0.08 | -0.05 | +0.11 |
| Bachelor's+ | 0.17 | 0.29 | 0.22 | 0.45 | 0.46 | 0.44 |
| Median income | 0.35 | 0.45 | 0.37 | 0.80 | 0.80 | 0.72 |
| Poverty | 0.14 | 0.23 | 0.17 | 0.47 | 0.47 | 0.70 |
| Rent burden | 0.72 | 0.72 | 0.72 | 0.78 | 0.78 | 0.77 |

Images add ~0 to FH once lagged Census covariates are present; alone they are weaker
than coordinates for every socioeconomic target. For the nearly noise-free density
targets FH shrinkage does not help (empirical gains <= 0), while the model-based MSE
claims +0.11: model-based and validated gains disagree there and for poverty (0.70 vs
0.47). Both estimators rely on the MOE-derived psi; the disagreement signals
misspecification (psi or FH assumptions) but does not by itself say which.

## 5. Chip coverage (`coverage_strata.csv`, `coverage_dose.csv`; fig. `tract_coverage_dose.pdf`)

Chips cover a median 30% / 44% / 60% of tract area in tracts with 1 / 2 / >=3 chips
(`data/processed/tract_chip_coverage.csv`). Within-tract dose-response on the same 418-421
tracts with >= 3 chips (CLIP, block holdout, image-only R2; 1 and 2 chips = mean of 3 draws):

| Target | 1 chip | 2 chips | all (mean 3.9) |
|---|---|---|---|
| Housing density | 0.51 | 0.61 | 0.68 |
| Population density | 0.45 | 0.55 | 0.63 |
| Bachelor's+ | -0.07 | -0.01 | 0.12 |
| Median income | -0.08 | 0.03 | 0.24 |
| Poverty | -0.02 | 0.03 | 0.06 |
| Rent burden | -0.04 | -0.03 | 0.00 |

**Coverage is a meaningful limitation** for the socioeconomic targets (and raises density too);
class ordering is unchanged. Residual increments are not comparable across subsets (the GP
refitted on this subset differs: housing density GP 0.44, GP+image 0.45, image alone 0.68), so
the dose-response is read from image-only R2. A coverage top-up was planned
(`src/preprocessing/topup_patches.py`: 3,117 chips over 1,457 tracts, 2021+2022 ~ 1.06 GB,
~1.7 h) but the background download was **not run** (blocked by the session permission
classifier; awaiting the user's decision). 3 smoke-test chips `TU*` exist in
`data/raw/aerial/naip/2021/` and `ledger_patches_naip_topup.jsonl`; no analysis reads them.

## 6. Fay-Herriot sampling-variance sensitivity (`fh_sensitivity.csv`; fig. `tract_fh_sensitivity.pdf`)

psi -> c*psi in FH fit and fission, c in {0.5, 1, 2, 4}, 6 reps, lagged Census covariates:
- Socioeconomic: validated and model-based gains cross for c in [0.5, 2] (poverty agrees near
  c ~ 2: 0.87 vs 0.81). Validated MSE < 0 (c*psi too large for the data) for income and rent
  burden at c >= 2 and poverty at c = 4. Poverty discrepancy consistent with MOE-derived psi
  understating poverty sampling variance by up to ~2x; not distinguishable from other FH
  misspecification.
- Density: model-based > validated at every c (by 0.12-0.50); std. residual variance 1.01-1.02
  (psi tiny vs s2v) -> not a variance-scale problem; FH shrinkage is not useful for these
  nearly noise-free targets.
- Image increment over intercept-only FH at c = 1: 0.05 / 0.02 / 0.03 / 0.01 (education /
  income / poverty / rent burden); small at every c.

## 7. Ablations (`ablation.csv`, B = 500, CLIP, block holdout)

GBT head = ridge for density, worse by 0.03-0.04 for income/poverty/rent; 16 PCs -0.04 to -0.06
(not rent); 128 PCs <= +0.015; DINOv2 CLS+mean best or tied for most targets; direct Census+image
fusion beats residual fusion by 0.06-0.07 for density (residual increments are conservative),
within 0.015 for socioeconomic; block count: density increments +0.11 to +0.40 at 5/10/20
blocks; socioeconomic <= 0.03 at 20 blocks and negative (-0.05 to -0.16) at 5 blocks (residual
fusion over-corrects with very large blocks).

## 8. Caveats
- Coverage (Section 5) - socioeconomic image results are lower bounds.
- Crosswalked vintages (<= 2019) carry interpolation error (2019 vs 2020 correlation
  0.77-0.97 vs 0.83-0.998 between native years); used only in Sections 2-3.
- Bootstrap CIs condition on fitted models and resample tracts independently; likely narrow.
- One city, frozen encoders with linear heads.
- Manuscript: `paper_c/main.tex` (tables generated by `scripts/make_tables_c.py`).
