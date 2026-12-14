"""Map figure for the Direction C paper.

results/figures/map_c.{pdf,png}, four panels on the 1,813 study tracts (2020 tracts with >= 1 chip):
  (a) the 10 spatial holdout blocks (k-means on NTA centroids), outlined and numbered;
  (b) share of tract land area covered by NAIP chips (data/processed/tract_chip_coverage.csv);
  (c, d) block-holdout OOF error of the CLIP image-only model, (y - prediction) / SD(y), mean over
      2021-22, for housing density and median income. Moran's I (Queen contiguity, 999
      permutations) of each error map is written to results/tract_audit/map_residual_moran.csv
      and printed in the panel title.
    python scripts/make_fig_map_c.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from src.experiments.tract_framework import _panel  # noqa: E402
from src.utils.config import get_path, load_config  # noqa: E402

OUT = ROOT / "results" / "figures"
RES = ROOT / "results" / "tract_audit"
INK, INK2, LINE = "#191919", "#666666", "#8c959f"
SEQ = LinearSegmentedColormap.from_list("seq", ["#eaf2fc", "#9cc3f0", "#257de0", "#0f4c97"])
DIV = LinearSegmentedColormap.from_list("div", ["#257de0", "#a9c9ef", "#ececec", "#f6b693", "#f47230"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})


def moran(values, gdf):
    from esda.moran import Moran  # noqa: PLC0415
    from libpysal.weights import Queen  # noqa: PLC0415
    w = Queen.from_dataframe(gdf, use_index=False, silence_warnings=True)
    w.transform = "r"
    m = Moran(values, w, permutations=999)
    return float(m.I), float(m.p_sim)


def residuals(target):
    o = pd.read_csv(RES / f"oof_{target}.csv", dtype={"unit": str})
    o = o[o.scheme == "cluster"]
    e = (o.y - o["image|clip"]) / o.y.std()
    return e.groupby(o.unit).mean().rename("err")


def main():
    cfg = load_config(None)
    crs = cfg["study_area"]["metric_crs"]
    T = gpd.read_file(get_path(cfg, "boundaries") / "tracts2020.geojson").to_crs(crs)
    T["geoid"] = T.geoid.astype(str)
    cov = pd.read_csv(ROOT / "data" / "processed" / "tract_chip_coverage.csv", dtype={"geoid": str})
    S = T.merge(cov, on="geoid")                                     # 1,813 study tracts
    boro = gpd.read_file(get_path(cfg, "boundaries") / "boroughs.geojson").to_crs(crs)
    boro = boro.clip(S.total_bounds.tolist() and S.union_all().envelope.buffer(2000))
    _, _, ncl = _panel(cfg)
    S["block"] = S.nta2020.map(ncl)
    blocks = S.dropna(subset=["block"]).dissolve("block").reset_index()

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 8.0), gridspec_kw={"hspace": 0.28, "wspace": 0.02})
    for ax in axes.flat:
        boro.plot(ax=ax, color="#f4f4f4", edgecolor="none", rasterized=True)
        ax.set_axis_off(); ax.set_aspect("equal")
        xmin, ymin, xmax, ymax = S.total_bounds
        ax.set_xlim(xmin - 500, xmax + 500); ax.set_ylim(ymin - 500, ymax + 500)

    a, b, c, d = axes.flat
    S.plot(ax=a, color="#dfe7f1", edgecolor="white", linewidth=0.1, rasterized=True)
    blocks.boundary.plot(ax=a, color=INK, linewidth=0.9)
    for r in blocks.itertuples():
        p = r.geometry.representative_point()
        a.text(p.x, p.y, str(int(r.block) + 1), ha="center", va="center", fontsize=8, weight="bold",
               color=INK, bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec=INK, lw=0.6))
    a.set_title("(a) 10 spatial holdout blocks", loc="left", fontsize=9, color=INK)

    S.plot(ax=b, column="cov", cmap=SEQ, vmin=0, vmax=1, edgecolor="white", linewidth=0.1, rasterized=True)
    sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=b, fraction=0.035, pad=0.01, shrink=0.6)
    cb.set_label("share of tract area with imagery", fontsize=7.5); cb.ax.tick_params(labelsize=7)
    b.set_title(f"(b) Image coverage (median {S['cov'].median():.0%})", loc="left", fontsize=9, color=INK)

    rows = []
    norm = TwoSlopeNorm(vmin=-1.5, vcenter=0, vmax=1.5)
    for ax, t, lab in [(c, "log_housing_density", "Housing density"), (d, "log_median_income", "Median income")]:
        G = S.merge(residuals(t).reset_index().rename(columns={"unit": "geoid"}), on="geoid").reset_index(drop=True)
        I, p = moran(G.err.to_numpy(), G)
        rows.append({"target": t, "n_tracts": len(G), "morans_I": I, "p_sim": p})
        G.plot(ax=ax, column="err", cmap=DIV, norm=norm, edgecolor="white", linewidth=0.1, rasterized=True)
        ptxt = "p ≤ 0.001" if p <= 0.001 else f"p = {p:.3f}"
        ax.set_title(f"({'c' if ax is c else 'd'}) {lab}: image-only error\nMoran's I = {I:.2f} ({ptxt})",
                     loc="left", fontsize=9, color=INK)
    sm = plt.cm.ScalarMappable(cmap=DIV, norm=norm)
    cb = fig.colorbar(sm, ax=[c, d], orientation="horizontal", fraction=0.04, pad=0.02, shrink=0.5)
    cb.set_label("observed − predicted (SD of target); orange = under-predicted", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    fig.text(0.01, 0.005, "1,813 census tracts (2020) in the Bronx, Brooklyn, Manhattan and Queens.\n(c, d): CLIP "
             "ridge, blocks held out, mean of 2021–22; errors beyond ±1.5 SD shown at the end colour.",
             fontsize=6.8, color=INK2)
    pd.DataFrame(rows).to_csv(RES / "map_residual_moran.csv", index=False)
    print(pd.DataFrame(rows))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"map_c.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", OUT / "map_c.pdf")


if __name__ == "__main__":
    main()
