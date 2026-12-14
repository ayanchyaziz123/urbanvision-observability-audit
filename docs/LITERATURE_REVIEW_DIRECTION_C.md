# Literature review for Direction C (geographic shortcuts and observability limits)

Status: working draft, 2026-12-14. Every source below was located in a web search this
session; "verified" means title/venue/identifier were seen in the search result, not that
the full text was read. Items marked **[to verify]** must be checked before citation.
Claims about what a paper reports are limited to what the search snippets showed.

## 1. What is already established (we cannot claim these)

| Claim | Sources (verified identifiers) |
|---|---|
| Random/non-spatial CV inflates accuracy under spatial autocorrelation; spatial validation can reveal near-null skill | Ploton et al. 2020, *Nature Communications* ("Spatial validation reveals poor predictive performance of large-scale ecological mapping models"), PMC7486894 |
| Spatial CV is itself debated (can be pessimistic; "no theoretical underpinning" argument) | Wadoux et al. 2021 **[to verify venue/title]**, as quoted in the search snippet |
| k-fold CV over-estimates satellite wealth-map performance; spatially stratified CV used instead | Chi et al., "Micro-Estimates of Wealth for all Low- and Middle-Income Countries", arXiv 2104.07761 |
| Evaluation challenges for geospatial ML (spatial splits, distribution shift) | "Evaluation challenges for geospatial ML", ICLR 2023 ML4RS workshop, arXiv 2303.18087 |
| Spatial splits alone cannot rule out representation-stage leakage; use frozen, independently pretrained encoders | "Decision-Centered Evaluation of Machine Learning Poverty Maps Using Mobile Phone and Satellite Data", arXiv 2609.23805 |
| NAIP + ACS at block-group level, 94 US cities: density R2 up to 0.81; income/education about half the variance | Brewer et al., "Granularity at Scale", IEEE JSTARS 2024, arXiv 2309.16808 |
| Predictability differs across development indicators; some indicators are brittle | Head, Manguin, Tran, Blumenstock 2017, ICTD ("Can Human Development be Measured with Satellite Imagery?") |
| Generalisation to held-out countries for village wealth | Yeh et al. 2020, *Nature Communications*, s41467-020-16185-w |
| Task-agnostic frozen image features + linear heads across many tasks | Rolf et al. 2021 (MOSAIKS), *Nature Communications* 12:4392 |
| Coordinate-only baselines (IDW) are strong competitors on socioeconomic interpolation/extrapolation; GeoCLIP/SatCLIP comparisons | PDFM, arXiv 2411.07207; SatCLIP (AAAI) arXiv 2311.17179 |
| Concern that location embeddings succeed through proxies; benchmark success does not explain why | "What's in an Earth Embedding?", arXiv 2606.24997; SLED, arXiv 2608.06612 (survey-based targets predicted poorly) |
| Fay-Herriot / unit-level SAE with geospatial covariates gives efficiency gains depending on covariate strength | Edochie, Newhouse, Tzavidis, Schmid et al. 2025, *J. Official Statistics*; Masaki, Newhouse et al., *Statistical Journal of the IAOS* (sji210902) |
| Data fission (Gaussian P1 fission: y + a·eps, y − eps/a independent) | Leiner, Duan, Wasserman, Ramdas, *JASA* 120(549):135–146, 2025, doi 10.1080/01621459.2023.2270748 |
| Unbiased risk estimation by auxiliary noise (coupled bootstrap) for an inflated-noise problem | Oliveira, Lei, Tibshirani 2024, *Electronic Journal of Statistics* 18, arXiv 2111.09447 |
| ACS tract MOEs are large and spatially patterned | Spielman, Folch, Nagle 2014, *Applied Geography* 46; Folch et al. 2016, *Demography* |
| Overlapping 5-year ACS estimates should not be compared; sampling errors of multi-year estimates are correlated | U.S. Census Bureau, ACS General Handbook (2018/2020, ch. 4); Census "Random Samplings" blog on period estimates (2022) |
| Daytime imagery + night lights explain up to 75% of village wealth variation (5 African countries) | Jean, Burke, Xie, Davis, Lobell, Ermon 2016, *Science* 353(6301):790–794, doi 10.1126/science.aaf7894 |
| Block-level deprivation strata (102,368 blocks, Lima) from Sentinel-2, Sentinel-1, VIIRS and OSM POIs with a 20-variable random forest; spatial CV (500 partitions, 50 districts), r = 0.786 | Chia, L. 2026, *Scientific Reports* 16, doi 10.1038/s41598-026-70011-9 (**abstract/metadata only**: full text behind a login redirect for automated access; a "45.6% over a geography-only baseline" figure seen in one search summary could NOT be verified and is not cited) |
| Interpretable SES inference from aerial imagery; models reported to ignore urban-class/SES spatial correlation | *Nature Machine Intelligence* 2020, s42256-020-00243-5 |
| Coordinate encodings can duplicate image information and overfit; geographic priors | KidSat extension, arXiv 2607.08281 |
| Visual similarity / embeddings vs. neighbourhood SES; poverty "look" across cities | Urban2Vec, arXiv 2001.11101; "Do poverty and wealth look the same the world over?", *EPJ Data Science* 2023 |
| Imagery-based gentrification / urban change | "Gentrification from the Sky", Springer 2025 chapter; CityPulse arXiv 2401.01107 |

Implication: "spatial CV lowers scores", "density is easier than income", "SAE with
satellite covariates" and "data fission" are each known. A paper resting on any one of
them alone is not novel.

## 1b. Full-text check of the closest precedent: Brewer et al. 2024 (read 2026-12-14)

Read in full (arXiv 2309.16808v3, HTML). NAIP 2019-21 (60 cm), 94 US cities, 43,497 block
groups; targets population density, median household income, % bachelor's+ (ACS 5-yr).
Supervised ResNet50 (ImageNet) with FC head; test R2 density 0.73-0.81, income 0.41-0.48,
education 0.50-0.51; semi-supervised clustering: density 0.55-0.61, income/education
~0.02-0.04. Train/validation/test = 70/15/15, **split method not stated** (random vs
spatial unknown). **Not done:** coordinate/geographic baselines, Census-covariate
baselines, any test of image signal beyond location, temporal transfer, ACS MOE / survey
noise, small-area estimation, per-city results, confidence intervals. Density-vs-income
difference is explained qualitatively (clusters separate built vs natural; SHAP).
Consequence for us: the target-dependent ordering (density > education/income) is
established; our contribution must be the *audit* - geographic and Census baselines,
holdout scales, temporal transfer, noise ceilings, uncertainty - not the ordering itself.

## 2. Candidate contributions (no direct precedent found yet; still to be confirmed)

1. **Location-independent visual increment as an observability measure.** Matched
   coordinate baselines (GP/kNN) under four holdout scales, plus a residual test
   (image -> residual of the coordinate model, nested, zero-correction allowed), reported
   per target and per encoder, with noise ceilings from ACS MOEs. Precedents compare to
   coordinate baselines (PDFM) or report target-dependent accuracy (Brewer et al.; Head
   et al.), but we found no study separating image signal into location and
   location-independent parts across targets and holdout scales.
2. **Survey-design leakage in covariate benchmarks.** Contemporaneous ACS covariates share
   survey years with ACS targets. We bound the possible contribution of shared sampling
   error (noise share), separate overlap, real drift and crosswalk effects with a lag
   gradient, and test the self-covariance kink against MOE-implied values. Census guidance
   warns against comparing overlapping estimates, but we found no ML-benchmark study
   quantifying this for covariate baselines. The NTA analysis shows a large share of the
   apparent advantage of "full" covariates is definitional (rent and income define rent
   burden), which is a distinct, also under-reported, leakage.
3. **Validated (not model-based) SAE gains from imagery** via data fission / coupled
   bootstrap. The estimator is known; its use to audit imagery-covariate SAE claims
   appears new in this literature (to confirm).
4. **Encoder generality incl. an in-domain encoder.** A NAIP-trained encoder (SatlasPretrain
   aerial) does not close the socioeconomic gap; generic encoders (CLIP) match or exceed it.

## 1c. Full-text check: PDFM (Agarwal et al., arXiv 2411.07207 v6, read 2026-12-14)

27 spatial tasks (21 CDC PLACES health, income, home value, night lights, population density,
tree cover, elevation) at ZIP/county level, contiguous US. Baselines: inverse distance
weighting (coordinate-only), SatCLIP, GeoCLIP; RBF and GP "not presented". Splits: 20% of
counties held out (interpolation), 20% of states (extrapolation), super-resolution. Mean R2
interpolation / extrapolation: IDW 0.60 / 0.11, SatCLIP 0.62 / 0.27, PDFM 0.83 / 0.70. Adding
SatCLIP helps interpolation but "reduces performance for extrapolation". **Not done:** residual
or incremental R2 of image features beyond location; ACS MOE / sampling noise; small-area
estimation (only noted that CDC PLACES targets are themselves SAE outputs); confidence
intervals. Consequence: our per-target residual increment over a coordinate GP across holdout
scales has no precedent here.

## 1d. Citation verification for the manuscript (2026-12-14)
All entries of `paper_c/references.bib` were checked in web searches (title, venue, volume,
DOI). Not fully verified: Prasad & Rao (1990) DOI (title/journal/pages cited without DOI);
Wadoux et al. (2021) DOI (cited by journal, volume and article number 109692). Lima study
(Chia 2026): exact title from the Nature listing; content cited from abstract only.

## 3. Remaining gaps
- Lima (Chia 2026) full text: inaccessible to automated fetching (login redirect). The user
  may supply the PDF; until then cite only the abstract-level facts.
- Optional: SatlasPretrain / Prithvi / AlphaEarth socioeconomic evaluations; NYC-specific
  aerial-imagery studies.
