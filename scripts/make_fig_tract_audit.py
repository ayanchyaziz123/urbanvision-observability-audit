"""Publication figures for the tract-level observability audit (direction C).

Fig. A  results/figures/tract_observability.{pdf,png}
  Three aligned panels, targets ordered by their a-priori class (physical -> socioeconomic):
  (a) image-only R2 when tracts are held out vs when whole spatial clusters are held out
      (the drop = geographic shortcut), with the coordinate-GP R2 under cluster holdout;
  (b) location-independent visual increment: R2(coord GP + image residual) - R2(coord GP),
      cluster holdout, 95% tract-block bootstrap CI;
  (c) increment over non-circular Census covariates, cluster holdout, 95% CI.
  Marks: CLIP (best mean encoder) as the filled point with CI; the other three encoders
  as small grey ticks so encoder spread is visible.
Fig. B  results/figures/tract_lag_gradient.{pdf,png}
  R2 of non-circular Census covariates vs lag k (mean over target years 2022-24), one panel
  per target; dashed line at k = 5 where survey-year overlap ends.
    python scripts/make_fig_tract_audit.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "tract_audit"
OUT = ROOT / "results" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE = "#257de0", "#f47230"          # validated categorical slots 1-2 (light)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ORDER = ["log_housing_density", "log_pop_density", "bachelors_plus", "log_median_income", "poverty_rate",
         "rent_burden_50plus"]
LABEL = {"log_housing_density": "Housing density", "log_pop_density": "Population density",
         "bachelors_plus": "Bachelor's degree+", "log_median_income": "Median income",
         "poverty_rate": "Poverty rate", "rent_burden_50plus": "Rent burden ≥50%"}
CLASS = {"log_housing_density": "physical", "log_pop_density": "physical–demographic"}
ENCS = ["clip", "dinov2-small", "satlas", "resnet50"]
MAIN = "clip"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})


def style(ax):
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.tick_params(length=0)


def fig_observability():
    M = pd.read_csv(RES / "metrics.csv")
    g = lambda t, s, w: M[(M.target == t) & (M.scheme == s) & (M.what == w)].iloc[0]  # noqa: E731
    y = np.arange(len(ORDER))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1), sharey=True, gridspec_kw={"wspace": 0.12})
    a, b, c = axes
    for yi, t in zip(y, ORDER):
        u, cl = g(t, "unit5", f"image|{MAIN}"), g(t, "cluster", f"image|{MAIN}")
        a.plot([cl.est, u.est], [yi, yi], color=BLUE, lw=1.2, alpha=0.5)
        a.plot(u.est, yi, "o", mfc="white", mec=BLUE, mew=1.4, ms=6)
        a.plot(cl.est, yi, "o", color=BLUE, ms=6, mec="white", mew=1)
        k = g(t, "cluster", "coord_gp")
        a.plot(k.est, yi, "D", color=ORANGE, ms=5, mec="white", mew=0.8)
        for col, ax, w in [(None, b, f"coord_gp+image_resid|{{}} - coord_gp"), (None, c, f"census+image_resid|{{}} - census")]:
            for e in ENCS:
                if e == MAIN:
                    continue
                r = g(t, "cluster", w.format(e)); ax.plot(r.est, yi, "|", color="#9c9c9c", ms=7, mew=1)
            r = g(t, "cluster", w.format(MAIN))
            ax.plot([r.lo, r.hi], [yi, yi], color=BLUE, lw=1.4, solid_capstyle="round")
            ax.plot(r.est, yi, "o", color=BLUE, ms=6, mec="white", mew=1)
    for ax in axes:
        style(ax)
    a.set_yticks(y); a.set_yticklabels([LABEL[t] for t in ORDER], color=INK)
    a.axhline(3.5, color=GRID, lw=0.8, ls="--"); b.axhline(3.5, color=GRID, lw=0.8, ls="--"); c.axhline(3.5, color=GRID, lw=0.8, ls="--")
    c.text(0.98, 3.62, "physical", transform=c.get_yaxis_transform(), ha="right", va="bottom", color=INK2, fontsize=7)
    c.text(0.98, 3.38, "socioeconomic", transform=c.get_yaxis_transform(), ha="right", va="top", color=INK2, fontsize=7)
    a.set_xlabel("Out-of-sample R²"); a.set_title("(a) Images vs. location", loc="left", fontsize=8.5, color=INK)
    b.set_xlabel("ΔR² beyond coordinates"); b.set_title("(b) Beyond location", loc="left", fontsize=8.5, color=INK)
    c.set_xlabel("ΔR² beyond Census"); c.set_title("(c) Beyond Census", loc="left", fontsize=8.5, color=INK)
    from matplotlib.lines import Line2D  # noqa: PLC0415
    h = [Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, mew=1.4, ms=6, label="Images, tracts held out"),
         Line2D([], [], marker="o", ls="", color=BLUE, ms=6, label="Images, spatial clusters held out"),
         Line2D([], [], marker="D", ls="", color=ORANGE, ms=5, label="Coordinates only, clusters held out"),
         Line2D([], [], marker="|", ls="", color="#9c9c9c", ms=7, mew=1, label="Other encoders (b, c)")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.12, 1.08), ncol=4, frameon=False, fontsize=7,
               handletextpad=0.3, columnspacing=1.2)
    a.set_xlim(-0.12, 0.72); a.set_ylim(-0.6, len(ORDER) - 0.4)
    fig.text(0.12, -0.08, "Point/bar in (b, c): CLIP with 95% tract-block bootstrap CI. NYC 2020 census tracts with ≥1 NAIP chip; "
             "ACS 2021–22; frozen encoders; ridge on 64 PCs;\nnested spatial CV; clusters = 10 spatial blocks. "
             "Targets ordered by a-priori class.", fontsize=6.5, color=INK2, va="top")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"tract_observability.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_lag():
    G = pd.read_csv(RES / "lag_gradient.csv")
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.8), sharex=True)
    for ax, t in zip(axes.ravel(), ORDER):
        s = G[G.target == t].groupby("k").r2.agg(["mean", "min", "max"])
        ax.fill_between(s.index, s["min"], s["max"], color=BLUE, alpha=0.15, lw=0)
        ax.plot(s.index, s["mean"], color=BLUE, lw=2)
        ax.axvline(5, color=INK2, lw=0.7, ls="--")
        ax.set_title(LABEL[t], loc="left", fontsize=8.5, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.tick_params(length=0)
        lo, hi = s["min"].min(), s["max"].max(); pad = max(0.02, (hi - lo) * 0.25)
        ax.set_ylim(lo - pad, hi + pad)
    for ax in axes[1]:
        ax.set_xlabel("Covariate lag k (years)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Spatial OOF R²")
    axes[0, 0].text(5.15, axes[0, 0].get_ylim()[1], "overlap ends", fontsize=6.8, color=INK2, va="top")
    fig.text(0.01, -0.01, "Line: mean over target vintages 2022–24; band: range. Non-circular covariates; leave-one-cluster-out ridge.",
             fontsize=6.5, color=INK2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"tract_lag_gradient.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_observability(); fig_lag()
    print("wrote", sorted(p.name for p in OUT.glob("tract_*")))
