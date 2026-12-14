"""Additional figures for the Direction C paper.

Fig. E  results/figures/tract_holdout_scale.{pdf,png}
  Image-only (CLIP, blue, 95% CI) and coordinate-GP (orange, 95% CI) OOF R2 at the four holdout
  scales (tract, NTA, block, borough), one panel per target; other encoders as thin grey lines.
Fig. F  results/figures/tract_temporal.{pdf,png}
  Train 2017+2019, test 2021+2022 in held-out blocks: image (CLIP; range of 4 encoders as bar),
  lagged Census (t-1) and coordinate GP. Point estimates (results/tract_audit/temporal.csv).
Fig. G  results/figures/example_chips.{pdf,png}
  Real NAIP 2022 chips (RGB). Row 1: two tracts from the lowest and two from the highest decile
  of housing density. Row 2: tracts from the middle housing-density tercile, two from the lowest
  and two from the highest decile of median income within that tercile. Tracts drawn at random
  (seed 0); one chip per tract (the first by patch id).
    python scripts/make_fig_tract_more.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "tract_audit"
OUT = ROOT / "results" / "figures"
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, GREY = "#191919", "#666666", "#e6e6e6", "#b0b4ba"
ORDER = ["log_housing_density", "log_pop_density", "bachelors_plus", "log_median_income", "poverty_rate",
         "rent_burden_50plus"]
LABEL = {"log_housing_density": "Housing density", "log_pop_density": "Population density",
         "bachelors_plus": "Bachelor's degree+", "log_median_income": "Median income",
         "poverty_rate": "Poverty rate", "rent_burden_50plus": "Rent burden ≥50%"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", OUT / f"{name}.pdf")


def fig_scale():
    M = pd.read_csv(RES / "metrics.csv"); M = M[M.metric == "r2"]
    S = ["unit5", "group5", "cluster", "borough"]; x = np.arange(4)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True, gridspec_kw={"hspace": 0.45, "wspace": 0.3})
    for ax, t in zip(axes.flat, ORDER):
        g = lambda w: M[(M.target == t) & (M.what == w)].set_index("scheme").reindex(S)  # noqa: E731
        for e in ["dinov2-small", "resnet50", "satlas"]:
            ax.plot(x, g(f"image|{e}").est, color=GREY, lw=0.8)
        for w, col, lab in [("image|clip", BLUE, "image (CLIP)"), ("coord_gp", ORANGE, "coordinate GP")]:
            r = g(w)
            ax.fill_between(x, r.lo, r.hi, color=col, alpha=0.15, lw=0)
            ax.plot(x, r.est, "-o", color=col, lw=1.6, ms=4.5, mec="white", mew=0.8, label=lab)
        ax.plot([], [], color=GREY, lw=0.8, label="other encoders")
        ax.axhline(0, color=INK2, lw=0.6); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.tick_params(length=0); ax.set_xticks(x, ["tract", "NTA", "block", "borough"], fontsize=7.5)
        ax.set_title(LABEL[t], fontsize=8.5, color=INK, loc="left")
    for ax in axes[:, 0]:
        ax.set_ylabel("OOF R²")
    for ax in axes[1]:
        ax.set_xlabel("holdout scale (larger →)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.01, -0.04, "ACS 2021–22, 1,760–1,775 tracts. Bands: 95% tract-block bootstrap CI (B = 1000). "
             "Panels have independent y-axes.", fontsize=7, color=INK2)
    save(fig, "tract_holdout_scale")


def fig_temporal():
    T = pd.read_csv(RES / "temporal.csv"); T = T[T.test == "pooled"]
    y = np.arange(len(ORDER))[::-1]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    for yi, t in zip(y, ORDER):
        g = T[T.target == t]
        img = g[g.model == "image"].set_index("encoder").r2
        ax.hlines(yi + 0.18, img.min(), img.max(), color=BLUE, lw=1.2, alpha=0.5)
        ax.plot(img["clip"], yi + 0.18, "o", color=BLUE, ms=6, mec="white", mew=0.8)
        ax.plot(g[g.model == "census_t-1"].r2.iloc[0], yi, "s", color=ORANGE, ms=5.5, mec="white", mew=0.8)
        ax.plot(g[g.model == "coord_gp"].r2.iloc[0], yi - 0.18, "D", color=INK2, ms=4.5, mec="white", mew=0.8)
    ax.plot([], [], "o", color=BLUE, ms=6, label="image (CLIP; bar = 4-encoder range)")
    ax.plot([], [], "s", color=ORANGE, ms=5.5, label="Census covariates (t − 1)")
    ax.plot([], [], "D", color=INK2, ms=4.5, label="coordinate GP")
    ax.set_yticks(y, [LABEL[t] for t in ORDER]); ax.tick_params(length=0)
    ax.axvline(0, color=INK2, lw=0.6); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("R² on 2021–22 in held-out blocks (trained on 2017 + 2019)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.2), ncol=2, frameon=False, fontsize=7.5)
    save(fig, "tract_temporal")


def rgb(path):
    with rasterio.open(path) as r:
        a = r.read([1, 2, 3]).astype(float)
    a = np.transpose(a, (1, 2, 0))
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    return np.clip((a - lo) / (hi - lo), 0, 1)


def fig_chips():
    p = pd.read_csv(ROOT / "data" / "processed" / "tract_panel.csv", dtype={"geoid": str})
    p = p[p.year == 2022]
    pt = pd.read_csv(ROOT / "data" / "processed" / "patch_tract.csv", dtype=str).dropna()
    chip = pt.sort_values("patch_id").groupby("geoid").patch_id.first()
    p = p[p.geoid.isin(chip.index)].dropna(subset=["log_housing_density", "log_median_income"])
    rng = np.random.default_rng(0)
    pick = lambda d, k=2: d.iloc[rng.choice(len(d), k, replace=False)]  # noqa: E731
    hd = p.log_housing_density
    row1 = pd.concat([pick(p[hd <= hd.quantile(0.1)]), pick(p[hd >= hd.quantile(0.9)])])
    mid = p[(hd > hd.quantile(1 / 3)) & (hd < hd.quantile(2 / 3))]
    inc = mid.log_median_income
    row2 = pd.concat([pick(mid[inc <= inc.quantile(0.1)]), pick(mid[inc >= inc.quantile(0.9)])])
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.3), gridspec_kw={"hspace": 0.32, "wspace": 0.06})
    for k, (_, r) in enumerate(row1.iterrows()):
        a = axes[0, k]; a.imshow(rgb(ROOT / "data/raw/aerial/naip/2022" / f"{chip[r.geoid]}.tif"))
        a.set_title(f"{np.exp(r.log_housing_density):,.0f} units/km²", fontsize=7.5,
                    color=BLUE if k < 2 else ORANGE)
    for k, (_, r) in enumerate(row2.iterrows()):
        a = axes[1, k]; a.imshow(rgb(ROOT / "data/raw/aerial/naip/2022" / f"{chip[r.geoid]}.tif"))
        a.set_title(f"${np.exp(r.log_median_income):,.0f}  ·  {np.exp(r.log_housing_density):,.0f} u/km²",
                    fontsize=7.0, color=BLUE if k < 2 else ORANGE)
    for a in axes.flat:
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    fig.text(0.5, 0.955, "Housing density: lowest decile (left) vs highest decile (right)", ha="center",
             fontsize=8.5, color=INK)
    fig.text(0.5, 0.49, "Median household income at similar density: lowest vs highest decile",
             ha="center", fontsize=8.5, color=INK)
    fig.text(0.01, 0.03, "NAIP 2022, RGB, 224 m × 224 m chips (1 m). Tracts drawn at random (seed 0) "
             "within each group; one chip per tract.", fontsize=6.8, color=INK2)
    save(fig, "example_chips")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_scale(); fig_temporal(); fig_chips()
