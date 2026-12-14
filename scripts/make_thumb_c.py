"""Website thumbnail for the Direction C paper (no text, no author information).

Two NYC tract maps of the block-holdout CLIP image-only error, (y - prediction) / SD(y), averaged over
2021-22: housing density (left, small and unstructured error) and median income (right, large
spatially clustered error), the paper's headline contrast. Same data and colours as fig. 1c-d.
    python scripts/make_thumb_c.py  ->  results/figures/thumb_c.png
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

from scripts.make_fig_map_c import DIV, residuals  # noqa: E402
from src.utils.config import get_path, load_config  # noqa: E402


def main():
    cfg = load_config(None)
    crs = cfg["study_area"]["metric_crs"]
    T = gpd.read_file(get_path(cfg, "boundaries") / "tracts2020.geojson").to_crs(crs)
    T["geoid"] = T.geoid.astype(str)
    cov = pd.read_csv(ROOT / "data" / "processed" / "tract_chip_coverage.csv", dtype={"geoid": str})
    S = T.merge(cov[["geoid"]], on="geoid")
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 5.0), dpi=120)
    norm = TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2)
    for ax, tgt in zip(axes, ["log_housing_density", "log_median_income"]):
        g = S.merge(residuals(tgt), left_on="geoid", right_index=True, how="left")
        g.plot(ax=ax, color="#e6e6e6", linewidth=0)
        g.dropna(subset=["err"]).plot(ax=ax, column="err", cmap=DIV, norm=norm, linewidth=0.05,
                                      edgecolor="white", rasterized=True)
        ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.02)
    out = ROOT / "results" / "figures" / "thumb_c.png"
    fig.savefig(out, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
