# UrbanVision architecture (implementation plan)

![UrbanVision framework](figures/framework.png)

The diagram above is the reference design. This page maps each block to the code that will implement it, the data it needs, and where it differs from the original written brief. **Status: none of the model blocks are implemented yet** (they belong to Phases 4–7). Everything below is a plan.

## Block-by-block

| Diagram block | Planned implementation | Inputs already collected (Phase 2) | Still needed |
|---|---|---|---|
| **Aerial / satellite**: dated image patches, frozen vision encoder | `src/models/image_encoder.py`: a frozen DINOv2 backbone; embeddings precomputed once and cached (`scripts/extract_embeddings.py`), then pooled to one vector per NTA-year | NAIP patch footprints (3,591, no overlap); per-chip DOQQ acquisition date (`download_naip.chip_dates`); Sentinel-2 composites with a `valid_obs` band | Imagery downloads (need an EE project); patch cropping and quality checks (Phase 3) |
| **Street imagery**: optional dated views, attention pooling | `src/models/street_encoder.py`: the same frozen encoder plus an attention-pooling layer over a variable number of views | Mapillary downloader (`download_mapillary.py`, disabled by default) | Mapillary token. Coverage is expected to be sparse and uneven in time, so this branch must work when no views are present |
| **Socioeconomic**: release-aware variables, tabular encoder | `src/models/tabular_encoder.py`: an MLP over lagged ACS, evictions and ZORI features | ACS downloader with `release_date` per vintage; eviction records; ZIP-level ZORI | Census API key; verified release dates (`configs/acs_release_dates.yaml`); the panel builder that admits only features published before the forecast cutoff (Phase 3) |
| **Reliability-aware multimodal fusion**: availability masks, image quality, observation age, learned gates | `src/models/fusion.py`: each modality embedding is gated by a learned function of reliability descriptors `r_m = [available, quality, age_years]`. A missing modality gets a gate of 0 and a learned placeholder embedding | Acquisition dates (NAIP) and season windows (Sentinel-2) for **observation age**; `valid_obs` and cloud fraction for **quality** | Manifest columns `has_<modality>`, `quality_<modality>`, `age_<modality>_years` (Phase 3) |
| **Spatial graph attention**: neighbourhood adjacency, inductive message passing | `src/models/spatial_gat.py`: PyTorch Geometric `GATv2Conv` over a queen-contiguity graph of residential NTAs (built with libpysal) | NTA boundaries; residential filter | Graph builder (Phase 3). For spatial and leave-one-borough-out splits, held-out NTAs keep their **features** in the graph but their **targets** are never used in training (inductive setting) |
| **Temporal forecasting**: historical representations → one-year-ahead risk | `src/models/temporal.py`: a GRU over the NTA's fused representations up to year *t* | n/a | With only about 4 label/imagery transitions, sequences are 1–4 steps long. A GRU is compared against a simple last-state MLP, and the GRU is kept only if it beats it on validation |
| **Severe rent burden forecast**: bounded regression and calibrated prediction interval | `src/models/head.py`: sigmoid-bounded output in [0, 1] for `rent_burden_50plus_pct` (stored as a fraction despite the `_pct` name) at *t+1*; `src/uncertainty/conformal.py`: split conformal intervals calibrated on a held-out year | n/a | MC dropout from the brief is kept as an optional second uncertainty estimate. Conformal intervals give the coverage guarantee |
| **Interpretation and evaluation**: visual perturbation, modality ablation, spatial residuals | `src/explainability/`: occlusion and perturbation maps on image patches (Captum `Occlusion`); leave-one-modality-out ablation using the fusion masks; residual maps and Moran's I (esda) | n/a | SHAP is used for the tabular encoder and the LightGBM baselines |

## Differences from the written brief (resolved in favour of the diagram)

1. **The vision encoder is frozen.** This also follows from the sample-size finding in the audit (about 724–1,086 usable observations).
2. **"Observation age" is an explicit reliability input.** NAIP is not annual over NYC, so a forecast for year *t* may rely on imagery from *t−1* or *t−2*. The model is told how stale each image is instead of having that hidden.
3. **"Release-aware" socioeconomic variables.** This matches the cutoff protocol in the audit (B1–B3): ACS vintage *v* is usable only after its release date.
4. **Explainability puts perturbation, ablation and spatial residuals first.** Attention weights are not presented as explanations.
5. **The output is bounded.** The target is a share, stored as a fraction, so predictions are constrained to [0, 1].

## Evaluation anchors (from the audit, unchanged)

- **Persistence is the required baseline.** Every model is reported as skill relative to last year's value, not only as R².
- **The 0.9258 / 0.9214 / 0.9302 R² values are reported values from the earlier paper.** They are never mixed with newly evaluated forecasting results.
