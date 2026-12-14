"""Figure 1 of the manuscript: UrbanVision framework (vector schematic).

Notation follows the Method section of paper/main.tex. No data are plotted.

    python scripts/make_fig_framework.py [--out paper/figures/framework.pdf]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]

# muted, print-safe palette (one hue per modality; outputs neutral)
C = {
    "img": "#2f5f98", "str": "#2a8073", "tab": "#6b4c9a",
    "core": "#3d4a5c", "out": "#b5651d", "eval": "#555555",
}
TINT = {k: v + "14" for k, v in C.items()}  # ~8% alpha fill


def box(ax, x, y, w, h, title, body, color, *, fill=None, dashed=False, frozen=False, title_size=7.6,
        body_size=6.4, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=fill if fill else "white", ec=color, lw=1.0,
                                ls=(0, (3, 2)) if dashed else "-", zorder=2))
    if frozen:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc="none", ec=color, lw=0, hatch="////", alpha=0.18, zorder=2))
    ty = y + h - 2.1
    ax.text(x + w / 2, ty, title, ha="center", va="top", fontsize=title_size,
            fontweight="bold" if bold else "normal", color=color, zorder=3)
    if body:
        ax.text(x + w / 2, ty - 3.2, body, ha="center", va="top", fontsize=body_size, color="#222222",
                linespacing=1.35, zorder=3)


def arrow(ax, x0, y0, x1, y1, color="#4a4a4a", label=None, lx=0.8, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=8, lw=0.9,
                                 color=color, ls=ls, zorder=1, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x0 + x1) / 2 + lx, (y0 + y1) / 2, label, fontsize=6.2, va="center", ha="left", color=color)


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "paper/figures/framework.pdf"))
    a = ap.parse_args(argv)

    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig, ax = plt.subplots(figsize=(7.2, 7.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 105); ax.axis("off")

    # ---------------- inputs ----------------
    cols = [(1, "img"), (34.5, "str"), (68, "tab")]
    W = 31
    data = {
        "img": ("Aerial / satellite imagery",
                "NAIP 1 m: up to 20 patches per NTA\nSentinel-2 10 m: summer composites\n"
                "with acquisition date and quality"),
        "str": ("Street-level imagery",
                "optional; Mapillary views in the NTA\nwith capture date\nfrequently unavailable"),
        "tab": ("Socioeconomic indicators",
                "ACS vintages released before $\\tau_t$\nevictions up to $\\tau_t$\n"
                "ZIP-level rent index"),
    }
    enc = {
        "img": ("Frozen DINOv2 ViT-S/14", "patch embeddings $z_k\\in\\mathbb{R}^{384}$\ntrained attention pooling $\\rightarrow h^{\\mathrm{img}}_{i,t}$"),
        "str": ("Frozen DINOv2 ViT-S/14", "view embeddings\ntrained attention pooling $\\rightarrow h^{\\mathrm{str}}_{i,t}$"),
        "tab": ("Tabular encoder (MLP)", "standardised admissible features\nincl. latest released $y$  $\\rightarrow h^{\\mathrm{tab}}_{i,t}$"),
    }
    for x, k in cols:
        box(ax, x, 90, W, 13, *data[k], C[k], fill=TINT[k], dashed=(k == "str"))
        box(ax, x, 72, W, 12.5, *enc[k], C[k], frozen=(k != "tab"), dashed=(k == "str"))
        arrow(ax, x + W / 2, 90, x + W / 2, 84.5, C[k])
        arrow(ax, x + W / 2, 72, x + W / 2, 66.5, C[k])
        ax.text(x + W / 2 + 1.0, 69.3, "$h^m_{i,t}$,  $r^m_{i,t}=[a,\\,q,\\,\\delta]$", fontsize=6.2,
                color=C[k], va="center", ha="left")

    # ---------------- fusion ----------------
    box(ax, 1, 54, 98, 12.5, "Reliability-aware multimodal fusion",
        "gate per modality from availability $a$, image quality $q$ and observation age $\\delta$:   "
        "$g^m=a^m\\,\\sigma\\!\\left(u_m^{\\top}[h^m;\\,r^m]+b_m\\right)$\n"
        "fused state  $h_{i,t}=\\sum_m g^m h^m+(1-g^m)\\,e_m$     ($e_m$: learned placeholder for a missing or unreliable modality)",
        C["core"], fill=TINT["core"])
    arrow(ax, 50, 54, 50, 49.5, C["core"])

    # ---------------- spatial ----------------
    box(ax, 18, 38, 64, 11.5, "Spatial graph attention (GATv2)",
        "queen-contiguity graph of residential NTAs; inductive:\n"
        "held-out NTAs keep admissible features, their targets never enter the loss",
        C["core"])
    arrow(ax, 50, 38, 50, 33.5, C["core"])

    # ---------------- temporal ----------------
    box(ax, 18, 22, 64, 11.5, "Temporal module (GRU)",
        "summarises $\\{h_{i,s}\\}_{s\\leq t}$ over a few annual steps; retained only if it\n"
        "outperforms a last-state MLP in ablation",
        C["core"])
    arrow(ax, 50, 22, 50, 17.5, C["out"])

    # ---------------- output ----------------
    box(ax, 18, 4, 64, 13.5, "Severe rent burden forecast",
        "$\\hat{y}_{i,t+1}=\\mathrm{logistic}\\!\\left(\\mathrm{logit}(y_{i,\\mathrm{latest}})+\\widehat{\\Delta}_{i}\\right)\\in[0,1]$\n"
        "split-conformal 90% interval, coverage reported per year and per borough",
        C["out"], fill=TINT["out"])

    # ---------------- evaluation side boxes ----------------
    box(ax, 1, 4, 15, 45.5, "Evaluation", "skill vs.\npersistence\n\n$R^2$ of change\n\ntemporal,\nspatial-block,\nleave-one-\nborough-out\nsplits",
        C["eval"], title_size=6.8, body_size=6.2)
    box(ax, 84, 4, 15, 45.5, "Interpretation", "occlusion maps\non image\npatches\n\nmodality\nablation\n\nresidual\nMoran's $I$\n\nSHAP for\nbaselines",
        C["eval"], title_size=6.8, body_size=6.2)
    arrow(ax, 18, 10.5, 16, 10.5, C["eval"])
    arrow(ax, 82, 10.5, 84, 10.5, C["eval"])

    # cutoff bracket on the input row
    ax.text(50, 103.8, "information available at forecast cutoff $\\tau_t$ (31 Dec of year $t$)",
            ha="center", va="bottom", fontsize=6.6, style="italic", color="#444444")

    # legend
    from matplotlib.patches import Patch
    hs = [Patch(fc="white", ec="#555555", hatch="////", label="frozen backbone"),
          Patch(fc="white", ec="#555555", label="trained"),
          Patch(fc="white", ec="#555555", ls=(0, (3, 2)), label="optional modality")]
    ax.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, -0.045), ncol=3, frameon=False, fontsize=6.6,
              handlelength=2.2)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight")
    print("wrote", out)
    return out


if __name__ == "__main__":
    main()
