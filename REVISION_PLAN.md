# Revision plan: aerial-imagery observability and geographic-shortcut audit

Status: **proposed, awaiting approval** (written 2026-12-24). No experiment in this plan has been run.
The submission version is preserved as git tag `v1-asap-submission` (manuscript in `paper_asap/`,
results in `results/tract_audit/`). Revision work goes to new locations only:
`results/revision/`, `src/revision/`, `paper_rev/`. Existing files are not modified.

---

## 0. Phase 0 audit (done)

### 0.1 Resources (measured)

| Resource | Value | Consequence |
|---|---|---|
| Machine | Apple M2, 8 GB RAM, MPS GPU | Frozen-encoder pipeline is cheap; fine-tuning ~4 h per run |
| Free disk | **4.4 GB** | Binding constraint for new imagery (see §3) |
| NAIP chip size | ~170 KB (224×224, 4 bands) | 1,000 chips ≈ 0.17 GB |
| Embedding cost | ~0.17 s per chip for all four encoders together (from §7 of REPRODUCIBILITY_C.md) | 10,000 chips ≈ 30 min |
| Earth Engine download | ~1 s per chip (earlier estimate, top-up test) | 10,000 chips ≈ 3 h |
| Cached weights | DINOv2-small, ResNet50 (V2), Satlas aerial Swin-B | CLIP must be re-downloaded (~0.6 GB) |
| Main audit run | ~12 min per 3 targets × 4 encoders × 4 schemes | Most new analyses cost minutes to a few hours |

### 0.2 Reported numbers re-verified against saved outputs

All headline numbers in the abstract were recomputed from `results/tract_audit/indicators.csv`
and match: block-holdout image R² 0.424–0.566 (housing) and 0.372–0.489 (population); increment
over coordinates 0.211–0.251 (housing), 0.323–0.397 (population), ≤ 0.069 (socioeconomic);
shortcut loss 4.2–11.3% (density) and 58.9–120% (socioeconomic); increment over lagged Census
≤ 0.009 (socioeconomic). Median tract coverage 36.6%; 76% of tracts have 1–2 chips; 9.8% of
tracts are ≥ 90% covered. FH fission uses 8 replicates. A full automated check of every number
is part of E12.

### 0.3 Reviewer concerns: status before revision

| Concern | Status | Evidence in current version |
|---|---|---|
| Incomplete coverage | **Partly addressed**: limitation acknowledged, within-tract dose-response on ≥3-chip tracts | `coverage_dose.csv`; top-up planned, 3 test chips only |
| Single city | **Not addressed** | — |
| Spatial independence of block holdout | **Partly**: 4 nested schemes, Moran's I of residuals | `map_residual_moran.csv` (income I = 0.55) |
| Relative shortcut loss unstable | **Not addressed**: rent burden loss = 1.20 with denominator 0.05 | `indicators.csv` |
| Location information in embeddings | **Not addressed** | — |
| Bootstrap ignores spatial dependence | **Acknowledged** in limitations only | tract-level resampling |
| Geographic baseline strength | **Partly**: squared-exponential GP + coordinate KNN | `metrics.csv` |
| Physical morphology baselines | **Not addressed** | — |
| Fusion may understate increment | **Partly**: direct fusion ablation (+0.06–0.07 density) | `ablation.csv` |
| Overlapping ACS windows in temporal test | **Partly**: 2017→2022 non-overlapping pair exists inside pooled test | `temporal.csv` |
| FH/fission validity | **Partly**: ψ-scale sensitivity, 8 replicates | `fh_sensitivity.csv` |
| Frozen encoders only | **Script ready, not run** | `src/experiments/tract_finetune.py` |

---

## 1. Confirmatory hypotheses (declared before any revision experiment)

Primary encoder for confirmatory tests: **CLIP ViT-B/16** (the encoder of the main tables).
Other encoders are reported as robustness (exploratory). Primary holdout: spatial blocks.
Practical-significance threshold: **ΔR² = 0.05**, a convention declared here (smaller increments
are reported but described as practically small). Multiple-comparison control: Holm–Bonferroni
over the confirmatory family below (α = 0.05), using the spatial block bootstrap of E4.

| ID | Hypothesis | Test |
|---|---|---|
| H1 | With expanded coverage, imagery adds > 0 R² beyond the strongest geographic baseline for housing and population density | one-sided, 2 tests |
| H2 | With expanded coverage, the increment beyond the strongest geographic baseline for income, education and poverty stays below 0.05 | equivalence-type (upper CI < 0.05), 3 tests |
| H3 | Expanded coverage raises socioeconomic block-holdout image R² more than density R² (identical tracts) | paired difference of gains, 1 test |
| H4 | Density image R² stays > 0 at a 2 km train–test buffer | 2 tests |
| H5 | In the external city, density is predicted better than income from imagery alone (block holdout) | paired, 1 test per city |

All other analyses are exploratory and labelled as such. Results that contradict H1–H5 will be
reported as they are, and the conclusions changed accordingly.

---

## 2. Experiments

Each entry: motivation · hypothesis · method · compute · storage · priority · contribution.
Priority A = needed for a defensible revision; B = strongly recommended; C = optional.

### E1 · Near-complete NYC coverage (Phase 1) — Priority A
- **Motivation.** 36.6% median coverage; dose-response shows socioeconomic R² rises with chips
  (income −0.08 → 0.24 on ≥3-chip tracts). Conclusions may partly reflect under-sampling.
- **Hypotheses.** H1, H2, H3.
- **Method.**
  1. Replace the capped top-up (max 4 chips, ≥30% new area) with a near-complete lattice: 224 m
     footprints on a 224 m grid clipped to tract land area; keep a footprint if ≥ 25% of it lies
     in study tracts. Expected ~9,300 footprints in total (466.6 km² of tract land), i.e.
     ~5,500–6,500 new per year after removing those that overlap existing chips.
  2. Measure unique covered land area per tract (union of footprints ∩ tract), not chip counts.
  3. Download **2022 and 2021** (the primary vintages). Embed with all four encoders.
  4. Compare original vs expanded on identical tracts and tract-years; rerun the full audit
     (6 targets × 4 encoders × 4 schemes) plus E3–E6 analyses on the expanded data.
  5. Controlled dose-response: for each tract, random subsets reaching 10/25/50/75/100% coverage
     (5 draws), same tracts at every level, both target classes; mixed-effects summary.
- **Compute.** Download ~12,000 chips ≈ 3.5 h (Earth Engine, unattended, resumable ledger);
  embedding ≈ 35 min; analyses ≈ 1.5 h.
- **Storage.** ~2.0 GB raw, or ~0.1 GB with streaming (see §3).
- **Contribution.** C3 (coverage-dependent observability), and a stronger basis for C1/C4.

### E2 · External city validation (Phase 2) — Priority A for one city, B for a second
- **Motivation.** NYC's density and sharp socioeconomic boundaries may be unusual.
- **Hypothesis.** H5; exploratory: transfer and pooled training.
- **Method.** Chicago (city tracts, Cook County) first; Houston second if approved.
  - NAIP vintage nearest to ACS 2021/2022 per state (NAIP flies states on different cycles;
    availability will be checked in Earth Engine before any download, as was done for NY).
  - Same footprint lattice and coverage rule as E1, same encoders, same ACS variables via the
    Census API, TIGER 2020 tracts, same filters and audit code.
  - Evaluations: within-city block holdout; NYC→city and city→NYC zero-shot (no target-city
    labels); pooled training with leave-city-out test; target-city retraining. With two external
    cities, leave-one-city-out over three cities.
  - Houston city area (~1,700 km²) is too large for full tiling: chips capped per tract; the
    resulting coverage is reported, and analyses are also run at matched coverage.
- **Compute.** Chicago ≈ 11,000–12,000 chips ≈ 3.5 h download + 35 min embedding; Houston with
  cap ≈ 6,000–8,000 chips ≈ 2.5 h. ACS/TIGER downloads are minutes.
- **Storage.** ~2 GB per city raw, or ~0.1 GB with streaming (§3).
- **Contribution.** C6.

### E3 · Buffered spatial CV and location probes (Phase 3) — Priority A
- **Motivation.** Block holdout leaves test tracts adjacent to training tracts at block edges.
- **Hypothesis.** H4; exploratory: how much location is decodable from embeddings.
- **Method.**
  - Buffered leave-block-out: drop training tracts within d ∈ {0, 0.5, 1, 2, 5} km of any test
    tract (centroid-to-boundary distance). Report remaining training size; control for it by
    re-running each buffer with the training set subsampled to the size at the largest buffer.
  - Report absolute R² change next to relative shortcut loss; add a stabilised loss
    (R²_tract − R²_block) and show where the ratio is undefined or unstable (denominator < 0.1).
  - Probes from embeddings (frozen, ridge/logistic, spatially cross-validated where meaningful):
    latitude/longitude R²; borough and block classification accuracy vs majority-class chance;
    retrieval (distance to nearest visual neighbour vs random pairs); Mantel-type correlation of
    embedding similarity with geographic distance (permutation p-values); compare with probes on
    coordinates and on simple colour statistics.
- **Compute.** ~1–2 h. **Storage.** negligible.
- **Contribution.** C2. Wording: degradation is evidence about reliance on location, not an
  exact decomposition.

### E4 · Spatially dependent uncertainty (Phase 4) — Priority A
- **Motivation.** Tract resampling treats neighbouring tracts as independent.
- **Method.**
  - Spatial block bootstrap: k-means blocks of tracts at 3 sizes (~25, 50, 100 blocks),
    resampled with replacement; paired CIs for all model differences.
  - Repeated spatial partitioning: 20 random block partitions (different k-means seeds) for the
    outer CV, refitting all models → refitting variability.
  - Residual autocorrelation sensitivity: Moran's I of OOF residuals per model; effective sample
    size adjustment as a check.
  - Holm correction for H1–H5; report statistical and practical significance separately.
  - Side-by-side: old tract-bootstrap CIs vs new spatial CIs.
- **Compute.** ~2–3 h (refits). **Storage.** negligible.
- **Contribution.** Methodological validity for all contributions.

### E5 · Stronger geographic and physical baselines (Phase 5) — Priority A (geographic), B (morphology)
- **Geographic.** Matérn GP (ν = 0.5, 1.5, 2.5, length-scale by marginal likelihood), thin-plate
  spline, coordinate KNN (existing), random Fourier coordinate features at several scales +
  ridge, gradient boosting on rotated coordinates. The **strongest** (by inner CV, per fold)
  becomes the reference for increments. ~1 h compute.
- **Morphology** (availability and acquisition dates to be verified before use; nothing
  assumed):
  - vegetation: NDVI and NDVI > threshold share from the NAIP NIR band of the same chips (no
    temporal leakage);
  - impervious / built-up share: NLCD 2021 via Earth Engine, reduced per tract (no download);
  - building count, footprint coverage: Microsoft US Building Footprints if available in Earth
    Engine community catalogue; otherwise NYC Open Data footprints (NYC only) filtered by
    construction year ≤ vintage;
  - building height: GHSL built-up height (2018) via Earth Engine, or NYC footprint heights;
  - road density: OpenStreetMap snapshots at the vintage date via the ohsome API (already used for
    NTA-level OSM counts).
- **Model families on identical splits:** coordinates; morphology; imagery; Census; and each
  pairwise/combined fusion. Same nested inner CV.
- **Compute.** ~2 h including per-tract Earth Engine reductions. **Storage.** < 50 MB.
- **Contribution.** C4 (does imagery add beyond conventional urban indicators?).

### E6 · Fusion methodology (Phase 6) — Priority A
- Cross-fitted residual fusion (existing), direct concatenation with block-specific penalties,
  regularised stacking (non-negative linear meta-learner on inner-CV predictions), joint
  gradient boosting. All preprocessing, PCA, tuning inside folds; nested spatial CV.
- Diagnose negative socioeconomic increments: inner-fold base-model instability, alpha choice,
  and distribution shift between training and held-out blocks.
- The current text calls residual fusion "conservative"; it will not be described as a lower
  bound (no proof).
- **Compute.** ~1 h. **Contribution.** C4.

### E7 · Independent temporal validation (Phase 7) — Priority B
- Strict non-overlapping ACS windows: train ACS 2017 (2013–17) with NAIP 2017; test ACS 2022
  (2018–22) with NAIP 2022, in held-out blocks (joint) and on the same tracts (temporal only).
- Separate: imagery-year transfer (same labels, different flight), survey-period transfer,
  spatial, joint. Persistence baseline (2017 value → 2022) and change prediction
  (Δy vs Δembedding). R², MAE, RMSE, spatial CIs.
- Crosswalk uncertainty: repeat on tracts with unchanged 2010→2020 boundaries only.
- **Compute.** ~30 min. **Storage.** none (all data present).
- **Contribution.** part of C6.

### E8 · Fay–Herriot simulation and fission audit (Phase 8) — Priority B
- Simulation with known truth on the real tract geometry: independent, spatially correlated
  (SAR, ρ ∈ {0, 0.4, 0.8}), heteroskedastic and t-distributed sampling errors; ψ misspecified by
  c ∈ {0.5, 1, 2}; auxiliary signal strength R² ∈ {0, 0.1, 0.3, 0.6}; covariate errors
  correlated with target errors (ρ_e ∈ {0, 0.3}).
- Estimators: direct; FH intercept-only; coordinate-, image-, Census-, Census+image-assisted;
  spatial FH (SAR random effect) if it fits reliably.
- Compare true MSE with model-based (Prasad–Rao) MSE and fission-estimated MSE; 500 simulation
  replicates per cell; Monte Carlo SEs.
- Real data: increase fission replicates from 8 to 100; report Monte Carlo SE.
- Investigate negative fission MSE estimates in simulation (how often they occur when ψ is
  correct), instead of treating them as proof of misspecification.
- **Compute.** ~3–4 h CPU (simulation is the largest part). **Contribution.** C5.

### E9 · End-to-end fine-tuning (reviewer-anticipated) — Priority B
- Script ready (`src/experiments/tract_finetune.py`): ResNet50 fine-tuned on chips, 6-output head,
  same 10 blocks, fixed settings. Optionally repeated on expanded coverage if chips are kept.
- **Compute.** ~4 h (overnight). **Contribution.** robustness of C1/C4.

### E10 · Literature and novelty verification (Phase 10) — Priority A
- Primary-source review of the listed topics; comparison table (method, data, validation,
  limitation, difference); every DOI, title and author list checked; no "first" claims without
  support. Lima study full text still needed from the authors.
- **Compute.** none (reading time).

### E11 · Manuscript revision (Phase 11) — after experiments
- New folder `paper_rev/`; title decided only after results; hypotheses, gap, contributions
  restricted to what the evidence supports (target 3–4 contributions).

### E12 · Reproducibility and reviewer audit (Phase 12) — Priority A
- Manifests, split assignments, seeds, configurations, raw predictions, logs, runtime and memory.
- `scripts/verify_numbers.py`: recomputes every number in the manuscript from saved outputs and
  fails on any mismatch.
- Point-by-point response document; final skeptical internal review.

---

## 3. Storage strategy (decision needed)

New imagery for E1 + Chicago + Houston ≈ 30,000 chips ≈ 5 GB raw; free disk is 4.4 GB.

| Option | What it means | Trade-off |
|---|---|---|
| **A. External drive** (recommended if available) | Keep all raw chips on an external disk | Everything re-usable (fine-tuning, new encoders) |
| **B. Streaming** | Download a batch → compute 4 embeddings + NDVI/colour statistics → delete raw; keep a 5% random sample of raw chips for figures and audits | ~0.3 GB total; raw chips must be re-downloaded (deterministic footprints) for fine-tuning or new encoders |
| C. Free space | You delete other files (not done by me) | Depends on what you remove |

Without a decision, E1 and E2 cannot start. Everything else (E3–E9 on existing data) needs no
new disk space.

---

## 4. Proposed order and approval checkpoints

| Batch | Experiments | Downloads | Time (machine) | Needs approval |
|---|---|---|---|---|
| 1 | E3, E4, E5-geographic, E6, E7, E8 (+E9 overnight) on existing data | none | ~10–12 h total, unattended | **yes (this plan)** |
| 2 | E1 NYC near-complete coverage | ~12,000 chips + CLIP weights (0.6 GB) | ~4.5 h download/embedding + analyses | yes, plus storage choice |
| 3 | E5-morphology covariates | Earth Engine reductions, OSM API (small) | ~2 h | yes |
| 4 | E2 Chicago (then Houston) | ~12,000 (+~7,000) chips + ACS/TIGER | ~4–7 h | yes |
| 5 | Re-run audit on final data; E10, E11, E12 | none | ~1 day of writing/checking | — |

Batch 1 results will be reported before Batch 2 starts; the plan may change with them.

---

## 5. What will not be done

- No claims that imagery cannot predict socioeconomic characteristics, that holdout removes all
  geographic information, that the audit is a causal decomposition, or that it is universal.
- No result will be omitted because it is negative or contradicts the current paper.
- No new title until the main findings are established.
