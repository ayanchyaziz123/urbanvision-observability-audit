"""Research-framework diagram for the Direction C paper (redesign).

Left: inputs. Centre: the audit, three axes (holdout scale, incremental information, noise and
small-area estimation) plus robustness checks. Right: the resulting observability profile, drawn
from real results (CLIP image-only R2, tract vs block holdout, results/tract_audit/metrics.csv).
Writes results/figures/framework_c.{pdf,png}.
    python scripts/make_fig_framework_c.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, LINE, PANEL = "#191919", "#5f6368", "#9aa0a6", "#f6f7f9"
plt.rcParams.update({"font.family": "DejaVu Sans"})

TARGETS = [("log_housing_density", "Housing density", "P"), ("log_pop_density", "Population density", "P"),
           ("bachelors_plus", "Bachelor's+", "S"), ("log_median_income", "Median income", "S"),
           ("poverty_rate", "Poverty rate", "S"), ("rent_burden_50plus", "Rent burden", "S")]


def rbox(ax, x, y, w, h, fc, ec, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                fc=fc, ec=ec, lw=lw, transform=ax.transAxes))


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, lw=1.1, color=LINE,
                                 transform=ax.transAxes))


def txt(ax, x, y, s, size=7, color=INK2, weight="normal", **kw):
    ax.text(x, y, s, fontsize=size, color=color, weight=weight, transform=ax.transAxes, va="top", **kw)


def inputs(ax):
    txt(ax, 0.012, 0.975, "Inputs", 9.5, INK, "bold")
    items = [("NAIP aerial imagery", ["2017, 2019, 2021, 2022", "224 m chips, 1 m GSD", "1,813 census tracts"]),
             ("Four frozen encoders", ["DINOv2-S · CLIP · ResNet50", "Satlas (trained on NAIP)", "mean over chips → 64 PCs"]),
             ("ACS 5-year targets", ["6 targets + margins of error ψ", "classes fixed a priori:", "physical / socioeconomic"]),
             ("Matched baselines", ["coordinates → Gaussian proc.", "non-circular Census", "same vintage and t − 5"])]
    y = 0.905
    for title, lines in items:
        rbox(ax, 0.012, y - 0.2, 0.205, 0.2, "white", BLUE)
        txt(ax, 0.024, y - 0.018, title, 7.6, INK, "bold")
        txt(ax, 0.024, y - 0.062, "\n".join(lines), 6.6, linespacing=1.45)
        y -= 0.225
    return [(0.217, 0.805), (0.217, 0.58), (0.217, 0.355), (0.217, 0.13)]


def scale_glyph(ax, x0, y0):
    """Nested holdout regions: tract < NTA < block < borough."""
    sizes = [(0.115, 0.13, "borough"), (0.082, 0.095, "block"), (0.052, 0.062, "NTA"), (0.024, 0.03, "tract")]
    for w, h, lab in sizes:
        ax.add_patch(Rectangle((x0, y0), w, h, fill=lab == "tract", fc=ORANGE if lab == "tract" else "none",
                               ec=ORANGE, lw=0.9, transform=ax.transAxes))
        if lab != "tract":
            ax.text(x0 + w - 0.003, y0 + h - 0.006, lab, fontsize=5.8, color=INK2, ha="right", va="top",
                    transform=ax.transAxes)
    ax.text(x0 + 0.012, y0 - 0.008, "tract", fontsize=5.8, color=INK2, ha="center", va="top",
            transform=ax.transAxes)


def audit(ax):
    x0, w = 0.262, 0.445
    txt(ax, x0, 0.975, "Audit (per target × encoder)", 9.5, INK, "bold")
    rbox(ax, x0, 0.03, w, 0.875, PANEL, ORANGE, 1.2)
    rows = [
        ("1  Holdout scale", ["skill as nearby training data", "are removed", "",
                              "shortcut loss =", "1 − R²(block) / R²(tract)"]),
        ("2  Incremental information", ["image added to the strongest", "non-image baseline (held out):",
                                        "Δgeo = R²(GP + img) − R²(GP)", "Δcen = R²(Census + img) − R²(Census)"]),
        ("3  Noise and small-area estimation", ["noise ceiling ρ = 1 − ψ̄ / Var(y)",
                                                "Census lag decomposition (E1–E3)",
                                                "Fay–Herriot gains validated by data",
                                                "fission; sensitivity to ψ → cψ"]),
    ]
    ys = [0.885, 0.64, 0.395]
    for (title, lines), y in zip(rows, ys):
        txt(ax, x0 + 0.014, y - 0.012, title, 7.8, INK, "bold")
        txt(ax, x0 + 0.014, y - 0.055, "\n".join(lines), 6.6, linespacing=1.45)
        if y != ys[-1]:
            ax.plot([x0 + 0.012, x0 + w - 0.012], [y - 0.235, y - 0.235], color="#dadce0", lw=0.8,
                    transform=ax.transAxes)
    scale_glyph(ax, x0 + 0.305, 0.695)
    bx, by = x0 + 0.33, 0.47                       # increment glyph: base bar + image increment
    for i, (lab, base, inc) in enumerate([("GP", 0.05, 0.06), ("Census", 0.075, 0.03)]):
        xx = bx + i * 0.05
        ax.add_patch(Rectangle((xx, by), 0.03, base, fc="#c4c7cc", ec="none", transform=ax.transAxes))
        ax.add_patch(Rectangle((xx, by + base), 0.03, inc, fc=ORANGE, ec="none", transform=ax.transAxes))
        ax.text(xx + 0.015, by - 0.008, lab, fontsize=5.8, color=INK2, ha="center", va="top", transform=ax.transAxes)
    ax.text(bx + 0.085, by + 0.11, "Δ", fontsize=8, color=ORANGE, weight="bold", transform=ax.transAxes)
    ax.plot([x0 + 0.012, x0 + w - 0.012], [0.165, 0.165], color="#dadce0", lw=0.8, transform=ax.transAxes)
    txt(ax, x0 + 0.014, 0.145, "Robustness", 7.8, INK, "bold")
    txt(ax, x0 + 0.014, 0.105, "temporal transfer 2017/19 → 2021/22 · coverage dose–response\n"
        "ablations · tract-block bootstrap 95% CIs", 6.6, INK2, linespacing=1.45)
    return x0, w


def profile(fig, ax):
    x0 = 0.75
    txt(ax, x0, 0.975, "Observability profile", 9.5, INK, "bold")
    txt(ax, x0, 0.925, "CLIP image-only R², tract → block holdout", 6.6)
    M = pd.read_csv(ROOT / "results" / "tract_audit" / "metrics.csv")
    g = lambda t, s: M[(M.target == t) & (M.scheme == s) & (M.what == "image|clip") & (M.metric == "r2")].est.iloc[0]  # noqa: E731
    ia = fig.add_axes([0.875, 0.36, 0.115, 0.50])
    for k, (t, lab, cls) in enumerate(TARGETS):
        y = len(TARGETS) - 1 - k
        col = BLUE if cls == "P" else ORANGE
        u, b = g(t, "unit5"), g(t, "cluster")
        ia.plot([b, u], [y, y], color=col, lw=1.3, alpha=0.6)
        ia.plot(u, y, "o", ms=5, mfc="white", mec=col, mew=1.2)
        ia.plot(b, y, "o", ms=5, color=col, mec="white", mew=0.8)
        ia.text(-0.03, y, lab, fontsize=6.4, color=INK, ha="right", va="center")
    ia.set_xlim(-0.02, 0.65); ia.set_ylim(-0.6, len(TARGETS) - 0.4)
    ia.set_yticks([]); ia.set_xticks([0, 0.3, 0.6]); ia.tick_params(labelsize=6, length=2, colors=INK2)
    for s in ("top", "right", "left"):
        ia.spines[s].set_visible(False)
    ia.spines["bottom"].set_color(LINE)
    ia.axvline(0, color="#dadce0", lw=0.6, zorder=0)
    ax.plot([x0 + 0.005], [0.265], "o", ms=5, mfc="white", mec=INK2, mew=1.1, transform=ax.transAxes)
    txt(ax, x0 + 0.017, 0.278, "tracts held out", 6.3)
    ax.plot([x0 + 0.115], [0.265], "o", ms=5, color=INK2, transform=ax.transAxes)
    txt(ax, x0 + 0.127, 0.278, "blocks held out", 6.3)
    rbox(ax, x0, 0.03, 0.112, 0.17, "white", BLUE)
    txt(ax, x0 + 0.008, 0.188, "Physically\nobservable", 6.6, BLUE, "bold", linespacing=1.3)
    txt(ax, x0 + 0.008, 0.115, "survives\nholdout, Δ > 0", 6.0, linespacing=1.3)
    rbox(ax, x0 + 0.124, 0.03, 0.118, 0.17, "white", ORANGE)
    txt(ax, x0 + 0.132, 0.188, "Geographic\nshortcut", 6.6, ORANGE, "bold", linespacing=1.3)
    txt(ax, x0 + 0.132, 0.115, "collapses,\nΔ ≈ 0", 6.0, linespacing=1.3)
    return x0


def main():
    fig = plt.figure(figsize=(7.4, 4.1))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    ends = inputs(ax)
    x0, w = audit(ax)
    for (ex, ey) in ends:
        arrow(ax, (ex + 0.003, ey), (x0 - 0.004, ey))
    px = profile(fig, ax)
    arrow(ax, (x0 + w + 0.004, 0.52), (px - 0.006, 0.52))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"framework_c.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", OUT / "framework_c.pdf")


if __name__ == "__main__":
    main()
