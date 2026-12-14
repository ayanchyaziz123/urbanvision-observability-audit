# Research limitations (living document)

Updated in each phase. The evidence for each item is in [METHODOLOGICAL_AUDIT.md](METHODOLOGICAL_AUDIT.md).

## Data
- ACS 5-year estimates are overlapping moving windows. One-year-ahead changes are small, autocorrelated by construction, and of the same order as sampling error in small NTAs.
- ACS release dates in `configs/acs_release_dates.yaml` are not yet verified. Leakage control depends on them.
- The 2010→2020 tract crosswalk uses land-area weights, which assume housing units are spread uniformly within each tract.
- Medians and Gini coefficients cannot be aggregated exactly from tracts to NTAs. Any NTA-level median is an approximation.
- Zillow ZORI is a revised (not real-time) series. It covers only ZIPs with enough listings, so its missingness is related to income.
- OSM counts mix real-world change with volunteer mapping activity. NYC building tags are mostly generic.
- Executed evictions have a structural break during the 2020–2022 moratoria.
- Mapillary historical coverage is uneven. Street-level imagery is optional and will often be missing.

## Imagery
- Sentinel-2 L2A availability over NYC for each proposed year is unverified until the probe runs.
- At 10 m, a median NTA (2.3 km²) holds about 6 non-overlapping 640 m patches, not 20.
- NAIP is not annual. Imagery age relative to the forecast cutoff varies by year.
- DINOv2 is pretrained on natural images, so overhead imagery (especially upsampled 10 m data) is a domain shift.

## Design
- Severe rent burden is not directly observable from overhead imagery. Visual features are proxies for built environment and density.
- About 700–1,100 labelled NTA-years limit model capacity. Results for complex modules may be statistically indistinguishable from simpler baselines.
- Conformal intervals assume exchangeability. Their coverage under temporal or geographic shift is reported empirically and is not guaranteed.
- SHAP values and attention weights describe model behaviour, not causal effects.
