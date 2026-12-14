"""Figure 4 of the manuscript: persistence of the ACS-based outcome.

Uses the legacy NTA panel restricted to residential 2020 NTAs (type 0), with
duplicated NTA-years (BX0802) dropped, the same rule as the validation report.

    python scripts/make_fig_persistence.py [--out paper/figures/persistence.pdf]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils.config import load_config, get_path  # noqa: E402

BLUE, GREY, ORANGE = "#2f5f98", "#7a7a7a", "#b5651d"


def r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def pairs(f: pd.Series, k: int) -> pd.DataFrame:
    fut = f.copy()
    fut.index = pd.MultiIndex.from_tuples([(c, y - k) for c, y in f.index], names=f.index.names)
    return pd.concat([f.rename("now"), fut.rename("fut")], axis=1).dropna().reset_index()


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=str(ROOT / "paper/figures/persistence.pdf"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    L = cfg["legacy"]
    target = L["target_column"]

    panel = pd.read_csv(get_path(cfg, "socioeconomic") / "legacy" / "nta_panel_final.csv")
    nta = gpd.read_file(get_path(cfg, "boundaries") / "nta2020.geojson")
    keep = [str(t) for t in cfg["patches"]["keep_nta_types"]]
    res = set(nta.loc[nta["ntatype"].astype(str).isin(keep), "nta2020"])
    d = panel[panel["nta_code"].isin(res)].drop_duplicates(["nta_code", "year"], keep=False)
    f = d.set_index(["nta_code", "year"])[target].astype(float)

    p1 = pairs(f, 1)
    stats = {}
    for k in (1, 2, 3):
        pk = pairs(f, k)
        per = pk.groupby("year").apply(lambda g: r2(g["fut"], g["now"]), include_groups=False)
        stats[k] = {"pooled": float(r2(pk["fut"], pk["now"])), "min": float(per.min()), "max": float(per.max()),
                    "n": int(len(pk))}

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5})
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1, 0.8]})

    # (a) level persistence
    lo, hi = 0.05, 0.50
    ax[0].scatter(p1["now"], p1["fut"], s=4, alpha=0.35, color=BLUE, lw=0)
    ax[0].plot([lo, hi], [lo, hi], color="black", lw=0.8)
    ax[0].set_xlim(lo, hi); ax[0].set_ylim(lo, hi); ax[0].set_aspect("equal")
    ax[0].set_xlabel("Severe rent burden share, year $t$")
    ax[0].set_ylabel("Share, year $t+1$")
    ax[0].text(0.04, 0.96, f"$R^2$ = {stats[1]['pooled']:.3f}\n$n$ = {stats[1]['n']:,}", transform=ax[0].transAxes,
               va="top", fontsize=7)
    ax[0].set_title("(a) Level: next year vs. this year", loc="left", fontsize=8, fontweight="bold")

    # (b) distribution of one-year changes vs. spread of levels
    dy = (p1["fut"] - p1["now"]).to_numpy()
    sd_level = float(f.std())
    bins = np.linspace(-0.15, 0.15, 61)
    ax[1].hist(dy, bins=bins, color=BLUE, alpha=0.8)
    ax[1].axvline(0, color="black", lw=0.8)
    for s_ in (-sd_level, sd_level):
        ax[1].axvline(s_, color=ORANGE, lw=0.9, ls="--")
    ax[1].text(0.97, 0.96, f"SD of change = {dy.std():.3f}\nSD of level = {sd_level:.3f}\n(dashed: $\\pm$1 SD of level)",
               transform=ax[1].transAxes, ha="right", va="top", fontsize=6.6,
               bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)
    ax[1].set_xlabel("One-year change $\\Delta y = y_{t+1}-y_t$")
    ax[1].set_ylabel("NTA-years")
    ax[1].set_title("(b) Change: what is left to forecast", loc="left", fontsize=8, fontweight="bold")
    for sp in ("top", "right"):
        ax[1].spines[sp].set_visible(False)

    # (c) persistence R2 by input age
    ks = [1, 2, 3]
    pooled = [stats[k]["pooled"] for k in ks]
    err = [[stats[k]["pooled"] - stats[k]["min"] for k in ks], [stats[k]["max"] - stats[k]["pooled"] for k in ks]]
    ax[2].errorbar(ks, pooled, yerr=err, fmt="o-", color=BLUE, ecolor=GREY, capsize=3, ms=4, lw=1)
    for k, v in zip(ks, pooled):
        ax[2].text(k + 0.12, v, f"{v:.3f}", va="center", fontsize=6.8)
    ax[2].set_xticks(ks); ax[2].set_xlim(0.6, 3.6); ax[2].set_ylim(0.6, 1.0)
    ax[2].set_xlabel("Age of input (years)")
    ax[2].set_ylabel("Persistence $R^2$")
    ax[2].set_title("(c) Baseline vs. input age", loc="left", fontsize=8, fontweight="bold")
    for sp in ("top", "right"):
        ax[2].spines[sp].set_visible(False)
    ax[0].spines[["top", "right"]].set_visible(False)

    fig.tight_layout(w_pad=1.6)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight")
    stats_out = {"sd_change": float(dy.std()), "sd_level": sd_level, "by_lag": stats}
    out.with_suffix(".json").write_text(json.dumps(stats_out, indent=2))
    print("wrote", out, json.dumps(stats_out))
    return out


if __name__ == "__main__":
    main()
