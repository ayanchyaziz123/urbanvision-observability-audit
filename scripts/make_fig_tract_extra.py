"""Supplementary publication figures for the tract audit (Direction C).

Fig. C  results/figures/tract_coverage_dose.{pdf,png}
  Within-tract chip dose-response (tracts with >= 3 chips, CLIP): image-only R2 when the tract
  embedding uses 1 random chip (mean of 3 draws, range as bar), 2 chips, or all chips;
  spatial-block holdout (blue, filled) vs tract holdout (orange, open). One panel per target.
Fig. D  results/figures/tract_fh_sensitivity.{pdf,png}
  Fay-Herriot gain over direct estimates vs the sampling-variance scale c (psi -> c psi),
  lagged Census covariates: validated by data fission (blue, +-2 SE) vs model-based Prasad-Rao
  (orange). Hollow blue = validated MSE estimate < 0, i.e. c psi exceeds what the data allow.
    python scripts/make_fig_tract_extra.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "tract_audit"
OUT = ROOT / "results" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ORDER = ["log_housing_density", "log_pop_density", "bachelors_plus", "log_median_income", "poverty_rate",
         "rent_burden_50plus"]
LABEL = {"log_housing_density": "Housing density", "log_pop_density": "Population density",
         "bachelors_plus": "Bachelor's degree+", "log_median_income": "Median income",
         "poverty_rate": "Poverty rate", "rent_burden_50plus": "Rent burden ≥50%"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.axhline(0, color=INK2, lw=0.6); ax.tick_params(length=0)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", OUT / f"{name}.pdf")


def fig_coverage():
    D = pd.read_csv(RES / "coverage_dose.csv")
    lv = ["1 chip", "2 chips", "all chips"]; x = np.arange(3)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True, gridspec_kw={"hspace": 0.45, "wspace": 0.32})
    for ax, t in zip(axes.flat, ORDER):
        for sch, col, filled, lab in [("cluster", BLUE, True, "spatial blocks held out"),
                                      ("unit5", ORANGE, False, "tracts held out")]:
            g = D[(D.target == t) & (D.scheme == sch)].groupby("chips").r2_image
            m, lo, hi = g.mean().reindex(lv), g.min().reindex(lv), g.max().reindex(lv)
            ax.vlines(x, lo, hi, color=col, lw=1.2)
            ax.plot(x, m, "-", color=col, lw=1.4)
            ax.plot(x, m, "o", ms=6, color=col if filled else "white", mec=col, mew=1.4, label=lab)
        style(ax); ax.set_title(LABEL[t], fontsize=8.5, color=INK, loc="left")
        ax.set_xticks(x, ["1", "2", "all"])
    for ax in axes[:, 0]:
        ax.set_ylabel("image-only R²")
    for ax in axes[1]:
        ax.set_xlabel("chips per tract embedding")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.01, -0.04, "Same 418–421 tracts in every condition (tracts with ≥3 chips; \"all\" = 3.9 chips on average), CLIP, ACS 2021–22. "
             "1 and 2 chips: mean of 3 random draws, bar = range.", fontsize=7, color=INK2)
    save(fig, "tract_coverage_dose")


def fig_fh():
    S = pd.read_csv(RES / "fh_sensitivity.csv")
    S = S[S.covariate == "census_lag5"]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True, gridspec_kw={"hspace": 0.45, "wspace": 0.32})
    for ax, t in zip(axes.flat, ORDER):
        g = S[S.target == t].sort_values("c")
        lx = np.log2(g.c.to_numpy())
        ax.plot(lx, g.gain_model, "-", color=ORANGE, lw=1.4)
        ax.plot(lx, g.gain_model, "s", color=ORANGE, ms=5, label="model-based (Prasad–Rao)")
        ax.vlines(lx, g.gain_emp - 2 * g.gain_emp_se, g.gain_emp + 2 * g.gain_emp_se, color=BLUE, lw=1.2)
        ax.plot(lx, g.gain_emp, "-", color=BLUE, lw=1.4)
        ok = g.mse_emp.to_numpy() >= 0
        ax.plot(lx[ok], g.gain_emp[ok], "o", color=BLUE, ms=6, mec="white", mew=1, label="validated (data fission)")
        ax.plot(lx[~ok], g.gain_emp[~ok], "o", color="white", ms=6, mec=BLUE, mew=1.4,
                label="validated, MSE estimate < 0")
        ax.axvline(0, color=GRID, lw=1.0, zorder=0)
        style(ax); ax.set_title(LABEL[t], fontsize=8.5, color=INK, loc="left")
        ax.set_xticks([-1, 0, 1, 2], ["0.5", "1", "2", "4"])
    for ax in axes[:, 0]:
        ax.set_ylabel("gain = 1 − MSE / MSE(direct)")
    for ax in axes[1]:
        ax.set_xlabel("variance scale c  (ψ → cψ)")
    h, l = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.text(0.01, -0.04, "Fay–Herriot with lagged (t−5) Census covariates, ACS 2021–22 tracts; "
             "data fission a = 1, 6 replicates, bars = ±2 SE. c = 1 is the MOE-implied variance.",
             fontsize=7, color=INK2)
    save(fig, "tract_fh_sensitivity")


if __name__ == "__main__":
    fig_coverage(); fig_fh()
